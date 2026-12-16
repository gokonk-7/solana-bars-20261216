#!/usr/bin/env python3
"""Seven Lanterns — Solana hourly-bars rotation bot (bars-replay/v1).

Idea: the seven assets are one correlated tide with different lanterns on
it. Rank every asset cross-sectionally on eight signals (6h/24h momentum,
relative strength vs the equal-weight tide, EMA trend, range position,
RSI sweet spot, drawdown from the 48h high, and a volatility/beta tilt
whose sign flips with the regime), then hold the top four with
softmax weights under the 25% cap. Total exposure follows a regime
barometer (index 24h momentum + breadth): near-full when the tide is
rising, throttled toward cash when it is falling, which is how the bot
tries to finish ahead of the equal-weight buy-and-hold baseline in both
directions instead of only in a rally.

Mechanics that keep it from churning itself to death on hourly noise:
rotation only every 16 bars, winners are never trimmed back to target
(only a >32% weight is cut to 25%), a position is sold only when its
score collapses below the exit floor or a 5% trailing stop trips while
its own 6h momentum is already negative, and sells settle one bar
before the buys they fund. An equal-weight toehold goes on at the second
scored bar so the bot is never flat while it is still gathering history.

Deterministic: no clock, no network, no randomness. Parameters were
swept in tune.py across overlapping 72h windows of the dev dataset, the
same windows with every return sign-flipped, and block-bootstrap paths,
and picked from a stable neighbourhood rather than a single best point.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- parameters (see tune.py) -------------------------------------------------
WARM = 5            # scored bars of history before the first rotation
TOEHOLD = 0.7       # equal-weight exposure put on at scored bar 1
REBALANCE = 16      # bars between rotations
TOPK = 4
TEMP = 0.7          # softmax temperature over composite scores
EXPO_MIN = 0.4
EXPO_MAX = 1.0
EXPO_LO = 0.30      # regime at/below which exposure sits at EXPO_MIN
EXPO_HI = 0.75      # regime at/above which exposure is EXPO_MAX
TRAIL = 0.05        # trailing stop from peak close since entry
DRIFT_BAND = 0.035  # min underweight (of equity) worth a buy
EXIT_FLOOR = -0.8   # sell a non-pick only when its score falls below this
SCORE_FLOOR = -0.15
MAX_SLIPPAGE_BPS = 500

W_MOM6, W_MOM24, W_REL, W_TREND = 1.0, 0.8, 0.9, 0.7
W_RANGE, W_RSI, W_VOL, W_DD, W_BETA = 0.35, 0.45, 0.5, 0.4, 0.6


def ema_last(vals, span):
    k = 2.0 / (span + 1)
    e = vals[0]
    for v in vals[1:]:
        e += k * (v - e)
    return e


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
        if r > 0:
            gains += r
        else:
            losses -= r
    if losses == 0:
        return 100.0 if gains > 0 else 50.0
    rs = (gains / len(rets)) / (losses / len(rets))
    return 100.0 - 100.0 / (1.0 + rs)


def scores(hist, syms):
    """Composite cross-sectional score per symbol + regime in [0, 1]."""
    feats = {}
    for s in syms:
        c = hist[s]

        def ret(k, c=c):
            k = min(k, len(c) - 1)
            return c[-1] / c[-1 - k] - 1.0

        f = {}
        f["mom6"] = ret(6)
        f["mom24"] = ret(24)
        f["trend"] = ema_last(c[-30:], 8) / ema_last(c[-40:], 21) - 1.0
        window = c[-24:]
        hi, lo = max(window), min(window)
        f["range"] = (c[-1] - lo) / (hi - lo) if hi > lo else 0.5
        f["rsi"] = -abs(rsi(c) - 57.0) / 43.0
        rets = [math.log(c[i] / c[i - 1]) for i in range(max(1, len(c) - 24), len(c))]
        f["vol"] = statistics.pstdev(rets) if len(rets) > 2 else 0.01
        f["dd"] = c[-1] / max(c[-48:]) - 1.0
        feats[s] = f
    idx_mom6 = statistics.mean(feats[s]["mom6"] for s in syms)
    idx_mom24 = statistics.mean(feats[s]["mom24"] for s in syms)
    for s in syms:
        feats[s]["rel"] = feats[s]["mom6"] - idx_mom6
    breadth = sum(1 for s in syms if feats[s]["mom6"] > 0) / len(syms)
    trend_reg = 1.0 / (1.0 + math.exp(-idx_mom24 / 0.02)) if len(hist[syms[0]]) > 12 else 0.5
    regime = 0.45 * breadth + 0.55 * trend_reg
    # Beta tilt: reward high-volatility names when the tide rises (they
    # outrun buy-and-hold), penalise them when it falls.
    vol_w = (regime - 0.5) * 2.0 * W_BETA - W_VOL * 0.4
    weights = {"mom6": W_MOM6, "mom24": W_MOM24, "rel": W_REL, "trend": W_TREND,
               "range": W_RANGE, "rsi": W_RSI, "vol": vol_w, "dd": W_DD}
    sc = {s: 0.0 for s in syms}
    for feat, w in weights.items():
        rk = ranks([feats[s][feat] for s in syms])
        for s, v in zip(syms, rk):
            sc[s] += w * v
    return sc, regime


def target_weights(hist, syms):
    sc, regime = scores(hist, syms)
    shaped = min(1.0, max(0.0, (regime - EXPO_LO) / (EXPO_HI - EXPO_LO)))
    expo = EXPO_MIN + (EXPO_MAX - EXPO_MIN) * shaped
    ranked = sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))
    picks = [(s, v) for s, v in ranked[:TOPK] if v > SCORE_FLOOR]
    if not picks:
        return {}, sc
    pool = {s: math.exp(v / TEMP) for s, v in picks}
    w = {}
    remaining = expo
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
    return w, sc


class Bot:
    def __init__(self):
        self.hist = {}          # symbol -> [closes as floats]
        self.peaks = {}         # symbol -> peak close since entry
        self.last_rebalance = WARM - REBALANCE
        self.buy_next = False   # sells went out last bar; buys go now
        self.toehold_done = False

    def on_batch(self, state, batch):
        for bar in batch["bars"]:
            self.hist.setdefault(bar["symbol"], []).append(float(bar["c"]))
        if state.warming_up:
            return []
        rel = state.seq - state.warmup_bars
        syms = sorted(s for s in self.hist if len(self.hist[s]) >= 2)
        if not syms or state.equity <= 0:
            return []
        closes = {s: self.hist[s][-1] for s in syms}
        held = {s: h for s, h in state.positions.items() if h.qty > 0}
        for s in held:
            if s in closes:
                self.peaks[s] = max(self.peaks.get(s, closes[s]), closes[s])
        for s in list(self.peaks):
            if s not in held:
                del self.peaks[s]
        min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        orders = []

        def sell(s, frac):
            qty = int(held[s].qty * frac)
            if qty > 0:
                orders.append({"side": "sell", "symbol": s, "qty": qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})

        # Trailing stops, gated on the asset's own momentum already rolling
        # over, so ordinary hourly noise does not shake out a winner.
        stopped = False
        for s in sorted(held):
            c = self.hist.get(s, [])
            if len(c) < 2 or s not in self.peaks:
                continue
            mom6 = c[-1] / c[-7] - 1 if len(c) > 6 else 0.0
            if closes[s] < self.peaks[s] * (1 - TRAIL) and mom6 < 0.0:
                sell(s, 1.0)
                stopped = True
        if stopped:
            self.buy_next = True
            return orders

        # Toehold: never sit flat while history is still thin.
        if rel == 1 and not held and not self.toehold_done and state.warmup_bars == 0:
            self.toehold_done = True
            each = int(TOEHOLD * state.equity / len(syms))
            for s in syms:
                amt = min(each, state.weight_room(s))
                if amt >= min_notional:
                    orders.append({"side": "buy", "symbol": s,
                                   "notional_quote_units": amt,
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    self.peaks[s] = closes[s]
            return orders

        due = rel >= WARM and (rel - self.last_rebalance >= REBALANCE)
        if not (due or self.buy_next):
            return []
        w, sc = target_weights(self.hist, syms)
        cur = {}
        for s in syms:
            h = held.get(s)
            cur[s] = (state.value(s, h.qty) / state.equity) if h else 0.0
        sells = []
        for s in sorted(held):
            if s not in w and sc.get(s, -9.0) < EXIT_FLOOR:
                sells.append((s, 1.0))
            elif cur.get(s, 0.0) > 0.32:
                sells.append((s, (cur[s] - 0.25) / cur[s]))
        # Regime crash: target exposure far below what is invested cuts the
        # weakest half of the book outright.
        expo = sum(w.values())
        invested = sum(cur.values())
        if expo < invested - 0.35 and held:
            weakest = sorted(held, key=lambda s: sc.get(s, -9.0))
            for s in weakest[:max(1, len(weakest) // 2)]:
                if s not in [x for x, _ in sells]:
                    sells.append((s, 1.0))
        if sells and not self.buy_next:
            for s, frac in sells:
                sell(s, frac)
            self.buy_next = True
            self.last_rebalance = rel
            return orders
        buys = []
        for s, tgt in sorted(w.items()):
            if tgt - cur.get(s, 0.0) > DRIFT_BAND:
                buys.append((s, (tgt - cur.get(s, 0.0)) * state.equity))
        tot = sum(a for _, a in buys)
        if tot > state.cash and tot > 0:
            buys = [(s, a * state.cash / tot) for s, a in buys]
        for s, amt_f in buys:
            amt = min(int(amt_f), state.weight_room(s), state.cash)
            if amt >= min_notional:
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": amt,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                self.peaks[s] = max(self.peaks.get(s, closes[s]), closes[s])
        self.buy_next = False
        self.last_rebalance = rel
        return orders


_bot = Bot()
makefun_bars.run(_bot.on_batch)
