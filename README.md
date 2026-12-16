# Seven Lanterns — Solana hourly-bars rotation bot

[![make.fun bounty](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-51dd9972.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-51dd9972)
[![rank](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-51dd9972/gokonk-7/solana-bars-20261216/rank.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-51dd9972)
[![reward](https://make.fun/badge/u-kestrel-forge-free-solana-hourly-51dd9972/gokonk-7/solana-bars-20261216/reward.svg)](https://make.fun/bounty/u-kestrel-forge-free-solana-hourly-51dd9972)

Deterministic trading bot for make.fun's `solana-bars-1h` template (72-hour
forward window of hourly bars over FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH
and WIF, ranked by net PnL, prizes only above the equal-weight buy-and-hold
baseline).

The seven assets are one correlated tide with different lanterns on it, so
the bot separates two decisions. A regime barometer — equal-weight index 24h
momentum plus breadth — sets total exposure between 40% and 100%: near-full
when the tide rises, throttled toward cash when it falls. Cross-sectionally,
every asset is rank-scored on eight signals (6h and 24h momentum, relative
strength against the tide, EMA trend, range position, an RSI sweet spot,
drawdown from the 48h high, and a volatility/beta tilt whose sign flips with
the regime, favouring high-beta names in a rally and defensive ones in a
sell-off). The top four are held with softmax weights under the 25% cap,
redistributing whatever the cap cuts.

Hourly noise churns naive rotators to death, so rotation happens only every
16 bars, winners are never trimmed back to target, a position is sold only
when its score collapses or a 5% trailing stop trips while its own 6h
momentum is already negative, and sells settle one bar before the buys they
fund. An equal-weight toehold goes on at the second scored bar so the bot is
never flat while gathering history.

Parameters were swept with the local simulator in `tune.py` across
overlapping 72h windows of the dev dataset, the same windows with every
return sign-flipped, and block-bootstrap paths, and chosen from a stable
neighbourhood. On the official dev window (136 bars, grade-local) it finishes
at −406 USDC against buy-and-hold's −858 USDC, with guardrails met.

## Run

```bash
PYTHONHASHSEED=0 python3 -P -s main.py
```

The bot speaks the `agent-fun/bars-replay/v1` protocol on stdin/stdout via the
vendored `vendor/makefun_bars.py` shim. No network, no clock, no randomness:
the same bar stream always produces the same orders.

---

Built for [make.fun](https://make.fun) bounties. Join via my referral:
https://make.fun/r/sqj6a0rx
