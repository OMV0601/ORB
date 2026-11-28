# Video breakout strategy: what the backtest found

**Bottom line: FAIL. Don't trade this.** On 2024–26 data, no version beat
simply holding SPY, and the video's breakout entries did **no better than
random entries** with the same exits (p = 0.81 hourly, p = 0.58 daily; it
needed p < 0.05). The "momentum candle" signal adds nothing.

Tested on 22 liquid ETFs (SPY, QQQ, sectors, gold, bonds…), 2016 to Oct 2026,
with 1-hour and daily bars. 2016–2023 is "in sample"; 2024 onward is "out of
sample" (OOS). Slippage is 5 bps per side unless stated.

## The pass bar (set before any result was seen)
Out of sample at 5 bps: **Sharpe higher than SPY's AND real entries beat
random ones (p < 0.05).**

## Out of sample (2024 – Oct 2026), 5 bps

| Version | Sharpe | Avg per trade | Trades | vs SPY (Sharpe ~1.22) |
|---|---|---|---|---|
| Hourly, long + short | −0.61 | −0.28R | 758 | ❌ |
| Hourly, long-only | 0.05 | −0.04R | 387 | ❌ |
| Daily, long + short | 0.07 | −0.24R | 110 | ❌ |
| Daily, long-only | 0.76 | +0.34R | 51 | ❌ (closest) |

## Is the breakout signal better than random? (5 bps, long + short)

Same exits and stop distance, but entries at random bars, repeated 100 times.
p = the share of random runs that did as well as the real strategy.

| | Real entries | Random entries | p | Signal real? |
|---|---|---|---|---|
| Hourly, 2016–23 | −0.07R | −0.20R | 0.01 | yes, in sample |
| **Hourly, 2024–26** | −0.28R | −0.21R | **0.81** | ❌ gone |
| Daily, 2016–23 | −0.11R | −0.14R | 0.39 | ❌ |
| **Daily, 2024–26** | −0.24R | −0.20R | **0.58** | ❌ |

The hourly signal *did* beat random in 2016–23 (p = 0.01), but it vanished
out of sample. That's the same fade-after-the-fact pattern ORB showed.

## Other findings
- **Slippage ladder (hourly, long + short, OOS):** 0 bps −0.03R, 5 bps
  −0.28R, 10 bps −0.47R. It loses even with no costs.
- **Daily long-only was positive in both periods** (+0.20R and +0.34R), but
  that's only 51 trades out of sample, and long-only ETFs in a bull market
  profit from the market rising, not from the signal. The random-entry test
  above shows the entries add nothing. Not enough evidence to act on.
- **Sensitivity (box 20/40 bars × width 3/4/6 ATR):** no setting is
  consistently positive. The best-looking cells have 2–25 trades, which is
  noise.
- **3R targets are rarely reached.** Win rates are 17–33%.

## Caveats
- Only **horizontal** consolidation boxes. The video also draws sloping
  trendlines, which this test doesn't.
- Entry is at the **next bar's open**, because you can't trade at a close you
  only learn about after it's happened. The video enters "at the close".
- **ETFs only.** It wasn't tested on single stocks or on forex (the video
  used forex).
- Returns are simple (not compounded), with 1% of capital risked per trade,
  so the % returns look small. Sharpe is the fair comparison.

Code: `strat/breakout.py` (rules), `run_breakout.py` (test plan). Full table:
workflow artifact `breakout-results-full`.
