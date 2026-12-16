#!/usr/bin/env python3
"""Local simulator + parameter sweep for the Solana hourly-bars bot.

Approximates the bars-replay/v1 harness: orders decided on bar k fill at
bar k+1 open, buy price = open*(1+slip), sell price = open*(1-slip),
fee 10 bps on notional/gross, impact ignored (pool depth is millions of
USDC against a $10k book). Strategy logic mirrors main.py's scoring.
"""
import gzip, json, math, statistics, itertools, sys

SYMS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]
FEE = 0.0010
SLIP = 0.0005

def load():
    data = {}
    for s in SYMS:
        rows = [json.loads(l) for l in gzip.open(f"kit/dataset/bars/{s}.ndjson.gz", "rt")]
        data[s] = {
            "o": [int(r["o"]) for r in rows], "h": [int(r["h"]) for r in rows],
            "l": [int(r["l"]) for r in rows], "c": [int(r["c"]) for r in rows],
        }
    return data

DATA = load()
N = len(DATA["SOL"]["c"])

def ema(vals, span):
    k = 2.0 / (span + 1)
    out = []
    e = vals[0]
    for v in vals:
        e = v if not out else e + k * (v - e)
        out.append(e)
    return out

def ranks(xs):
    """Cross-sectional rank mapped to [-1, 1]."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    n = len(xs)
    for r, i in enumerate(order):
        out[i] = (2.0 * r / (n - 1) - 1.0) if n > 1 else 0.0
    return out

def rsi(closes, period=14):
    if len(closes) < 3:
        return 50.0
    gains = losses = 0.0
    rets = [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes))][-period:]
    for r in rets:
        if r > 0: gains += r
        else: losses -= r
    if losses == 0:
        return 100.0 if gains > 0 else 50.0
    rs = (gains / len(rets)) / (losses / len(rets))
    return 100.0 - 100.0 / (1.0 + rs)

DEFAULT = dict(
    warm=5,          # bars of history before first full rotation
    toehold=0.7,    # exposure of the early toehold allocation
    rebalance=16,     # bars between rotations
    topk=4,
    temp=0.7,       # softmax temperature over scores
    expo_min=0.4, expo_max=1.0,
    trail=0.05,     # trailing stop from peak close since entry
    hard_stop=0.07,
    drift_band=0.035,  # min |target-current| weight to trade
    w_mom6=1.0, w_mom24=0.8, w_rel=0.9, w_trend=0.7, w_range=0.35,
    w_rsi=0.45, w_vol=0.5, w_dd=0.4,
    score_floor=-0.15,  # only hold assets scoring above this
)

def scores(hist, p):
    """hist: {sym: [closes...]} up to current bar. Returns {sym: score}, regime 0..1."""
    syms = [s for s in SYMS if len(hist[s]) >= 2]
    feats = {s: {} for s in syms}
    idx_rets = []
    for s in syms:
        c = hist[s]
        def ret(k):
            k = min(k, len(c) - 1)
            return c[-1] / c[-1 - k] - 1.0
        feats[s]["mom6"] = ret(6)
        feats[s]["mom24"] = ret(24)
        e8 = ema(c[-30:], 8)[-1]; e21 = ema(c[-40:], 21)[-1]
        feats[s]["trend"] = e8 / e21 - 1.0
        window = c[-24:]
        hi, lo = max(window), min(window)
        feats[s]["range"] = (c[-1] - lo) / (hi - lo) if hi > lo else 0.5
        r = rsi(c)
        # RSI sweet spot: rising through 45-65 scores best, extremes penalised
        feats[s]["rsi"] = -abs(r - 57.0) / 43.0
        rets = [math.log(c[i] / c[i - 1]) for i in range(max(1, len(c) - 24), len(c))]
        feats[s]["vol"] = statistics.pstdev(rets) if len(rets) > 2 else 0.01
        peak = max(c[-48:])
        feats[s]["dd"] = c[-1] / peak - 1.0  # <=0, closer to 0 is stronger
    # equal-weight index momentum for relative strength + regime
    idx_mom6 = statistics.mean(feats[s]["mom6"] for s in syms)
    idx_mom24 = statistics.mean(feats[s]["mom24"] for s in syms)
    for s in syms:
        feats[s]["rel"] = feats[s]["mom6"] - idx_mom6
    breadth0 = sum(1 for s in syms if feats[s]["mom6"] > 0) / len(syms)
    trend0 = 1.0 / (1.0 + math.exp(-idx_mom24 / 0.02)) if len(hist["SOL"]) > 12 else 0.5
    regime0 = 0.45 * breadth0 + 0.55 * trend0
    # beta tilt: high-vol names when regime is strong, defensive when weak
    vol_w = (regime0 - 0.5) * 2.0 * p.get("w_beta", 0.6) - p["w_vol"] * 0.4
    weights = {"mom6": p["w_mom6"], "mom24": p["w_mom24"], "rel": p["w_rel"],
               "trend": p["w_trend"], "range": p["w_range"], "rsi": p["w_rsi"],
               "vol": vol_w, "dd": p["w_dd"]}
    sc = {s: 0.0 for s in syms}
    for f, w in weights.items():
        rk = ranks([feats[s][f] for s in syms])
        for s, v in zip(syms, rk):
            sc[s] += w * v
    # regime: index trend + breadth
    breadth = sum(1 for s in syms if feats[s]["mom6"] > 0) / len(syms)
    trend_reg = 1.0 / (1.0 + math.exp(-idx_mom24 / 0.02)) if len(hist["SOL"]) > 12 else 0.5
    regime = 0.45 * breadth + 0.55 * trend_reg
    return sc, regime

def target_weights(hist, p, exposure_scale=1.0):
    sc, regime = scores(hist, p)
    shaped = min(1.0, max(0.0, (regime - p.get("expo_lo", 0.30)) / max(0.05, p.get("expo_hi", 0.75) - p.get("expo_lo", 0.30))))
    expo = (p["expo_min"] + (p["expo_max"] - p["expo_min"]) * shaped) * exposure_scale
    ranked = sorted(sc.items(), key=lambda kv: -kv[1])
    picks = [(s, v) for s, v in ranked[:p["topk"]] if v > p["score_floor"]]
    if not picks:
        return {}, expo, sc
    exps = {s: math.exp(v / p["temp"]) for s, v in picks}
    # water-filling: redistribute what the 25% cap cuts so total = expo
    w = {}
    remaining = expo
    pool = dict(exps)
    while pool and remaining > 1e-9:
        tot = sum(pool.values())
        capped = [s for s in pool if remaining * pool[s] / tot >= 0.25]
        if not capped:
            for s in pool:
                w[s] = remaining * pool[s] / tot
            break
        for s in capped:
            w[s] = 0.25
            remaining -= 0.25
            del pool[s]
    return w, expo, sc

def simulate(start, length, p):
    cash = 10000.0
    pos = {}
    entry_peak = {}
    trades = 0
    equity_curve = []
    pending = []
    last_rebalance = p["warm"] - p["rebalance"]
    buy_next = False
    for t in range(start, start + length):
        for side, s, amt in pending:
            o = DATA[s]["o"][t]
            if side == "buy":
                spend = min(amt, cash)
                if spend < 1: continue
                qty = spend * (1 - FEE) / (o * (1 + SLIP))
                pos[s] = pos.get(s, 0.0) + qty
                cash -= spend
                entry_peak[s] = max(entry_peak.get(s, 0.0), DATA[s]["c"][t - 1])
                trades += 1
            else:
                qty = pos.get(s, 0.0) * amt
                if qty <= 0: continue
                gross = qty * o * (1 - SLIP)
                cash += gross * (1 - FEE)
                pos[s] -= qty
                if pos[s] <= 1e-12:
                    del pos[s]; entry_peak.pop(s, None)
                trades += 1
        pending = []
        closes = {s: DATA[s]["c"][t] for s in SYMS}
        equity = cash + sum(q * closes[s] for s, q in pos.items())
        equity_curve.append(equity)
        rel = t - start
        if rel >= length - 1:
            break
        hist = {s: DATA[s]["c"][start:t + 1] for s in SYMS}
        # trailing stop, gated on negative 6h momentum (let noisy winners run)
        stopped = False
        for s in list(pos):
            entry_peak[s] = max(entry_peak.get(s, closes[s]), closes[s])
            c = hist[s]
            mom6 = c[-1] / c[-7] - 1 if len(c) > 6 else 0.0
            if closes[s] < entry_peak[s] * (1 - p["trail"]) and mom6 < p.get("trail_mom", 0.0):
                pending.append(("sell", s, 1.0)); stopped = True
        if stopped:
            buy_next = True
            continue
        if rel == 1 and not pos and p.get("toehold", 0) > 0:
            # early toehold: equal weight across universe, scaled
            for s in SYMS:
                pending.append(("buy", s, p["toehold"] * equity / len(SYMS)))
            continue
        due = rel >= p["warm"] and (rel - last_rebalance >= p["rebalance"])
        if due or buy_next:
            w, expo, sc = target_weights(hist, p)
            cur = {s: (pos.get(s, 0.0) * closes[s] / equity if equity else 0) for s in SYMS}
            sells = []
            for s in list(pos):
                if s not in w and sc.get(s, -9) < p.get("exit_floor", -0.5):
                    sells.append((s, 1.0))
                elif cur[s] > 0.32:
                    sells.append((s, (cur[s] - 0.25) / cur[s]))
            # regime crash: cut weakest half if exposure target far below current
            invested = sum(cur.values())
            if expo < invested - 0.35 and pos:
                weakest = sorted(pos, key=lambda s: sc.get(s, -9))
                for s in weakest[:max(1, len(weakest) // 2)]:
                    if s not in [x for x, _ in sells]:
                        sells.append((s, 1.0))
            if sells and not buy_next:
                pending.extend(("sell", s, f) for s, f in sells)
                buy_next = True
                last_rebalance = rel
                continue
            buys = []
            for s, tgt in w.items():
                if tgt - cur[s] > p["drift_band"]:
                    buys.append((s, (tgt - cur[s]) * equity))
            tot = sum(a for _, a in buys)
            if tot > cash and tot > 0:
                buys = [(s, a * cash / tot) for s, a in buys]
            for s, a in buys:
                if a >= 1:
                    pending.append(("buy", s, a))
            buy_next = False
            last_rebalance = rel
    t = start + length - 1
    for s, q in list(pos.items()):
        gross = q * DATA[s]["c"][t] * (1 - SLIP)
        cash += gross * (1 - FEE)
        trades += 1
    peak = 10000.0; maxdd = 0.0
    for e in equity_curve:
        peak = max(peak, e); maxdd = min(maxdd, e / peak - 1)
    return cash - 10000.0, trades, maxdd

def buy_hold(start, length):
    cash = 10000.0; pos = {}
    t0 = start + 1  # decided bar0, fills bar1 open
    slice_ = cash / 7
    for s in SYMS:
        o = DATA[s]["o"][t0]
        pos[s] = slice_ * (1 - FEE) / (o * (1 + SLIP))
    cash = 0.0
    t = start + length - 1
    for s, q in pos.items():
        cash += q * DATA[s]["c"][t] * (1 - SLIP) * (1 - FEE)
    return cash - 10000.0

def evaluate(p, starts=range(0, 65, 4), length=72, verbose=False):
    pnls, excess, trs, dds = [], [], [], []
    for st in starts:
        pnl, tr, dd = simulate(st, length, p)
        bh = buy_hold(st, length)
        pnls.append(pnl); excess.append(pnl - bh); trs.append(tr); dds.append(dd)
        if verbose:
            print(f" start {st:3d} pnl {pnl:8.1f} bh {bh:8.1f} excess {pnl-bh:8.1f} trades {tr} dd {dd*100:.1f}%")
    return dict(median_pnl=statistics.median(pnls), mean_pnl=statistics.mean(pnls),
                median_excess=statistics.median(excess), mean_excess=statistics.mean(excess),
                worst=min(pnls), win_vs_bh=sum(1 for e in excess if e > 0), n=len(pnls),
                min_trades=min(trs), worst_dd=min(dds))

if __name__ == "__main__":
    p = dict(DEFAULT)
    print("DEFAULT 72h windows:")
    r = evaluate(p, verbose=True)
    print(r)
    print("full 136:", simulate(0, 136, p), "bh", buy_hold(0, 136))
