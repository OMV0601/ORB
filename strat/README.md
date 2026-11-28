# Video strategy: the YouTube "breakout + momentum candle" strategy, tested

A research project. **It places no orders.** It turns the video's strategy
into exact rules and checks whether it has a real edge.

## The video's rules → exact numbers (frozen before seeing data)

| Video says | Code does |
|---|---|
| "price consolidates" | last 20 bars fit in a box no taller than 4 × ATR |
| "breakout" | a bar **closes** outside the box |
| "big fat candle" | body ≥ 1 ATR and body ≥ 60% of the candle |
| "2–3 medium candles" | after a small breakout bar: 2 more same-colour bars, each body ≥ 0.5 ATR, within 3 bars |
| "false breakout" | an opposite-colour bar or a close back inside the box cancels it |
| "enter at the close" | enter at the **next** bar's open (you only know the close once it's happened) |
| "stop slightly below the level" | broken level − 0.1 ATR |
| "TP1 at 1:3" | close half at +3R, move the stop to entry |
| "TP2 on EMA cross" | close the rest when the 8 EMA crosses back over the 14 EMA |

ATR = average size of the previous 14 bars. It's measured *before* the
breakout bar, so a huge candle can't shrink its own "is it big?" test.

**Gap:** the video also draws sloping trendlines. This version only uses
horizontal boxes.

## What it's tested on
- 22 liquid ETFs (SPY, QQQ, sectors, gold, bonds…). ETFs rarely get delisted,
  so dead stocks can't flatter the results, and breakouts have the best
  evidence on indexes.
- 1-hour bars (aligned to the 9:30 open) and daily bars.
- 2016–2023 in sample, 2024+ out of sample.

## How we know it's tested properly
1. **Pessimistic fills.** Gaps through a stop fill at the worse open. If one
   bar touches both the stop and the target, we assume the stop came first.
   Every fill pays slippage.
2. **Random-entry baseline.** The same exits and stop distance, but with
   random entry bars. If real breakouts don't beat random entries, the
   "signal" is worthless.
3. **Sensitivity grid, reported, not picked from.** Box of 20 or 40 bars,
   width 3, 4 or 6 ATR. A real edge shouldn't need one lucky setting.
4. **Random-walk check.** On a fake market with no patterns, the engine must
   show no edge, and it doesn't (avg −0.13R with zero costs, p = 1 vs random
   entries).

**Pass bar:** out of sample with 5 bps slippage, Sharpe beats SPY's, and real
entries beat random ones (p < 0.05).

## Code
```
strat/breakout.py              rules, trade management, portfolio (mark-to-market)
orb/fetch.py                   read-only Alpaca data download (shared with ORB)
run_breakout.py                the whole test plan → results/breakout/summary.md
tests/test_breakout*.py        offline tests on hand-made bars
```
Run it from Actions → breakout study → Run workflow. It uses the same repo
secrets as the ORB study.
