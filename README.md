# Strategy research: ORB + the video breakout

This repo tests two strategies. **Neither places orders.**

| Strategy | Where | Status |
|---|---|---|
| ORB, opening range breakout on stocks in play | `orb/`, `run_orb.py` | **Failed**, see [RESULTS.md](RESULTS.md) |
| Video breakout + momentum candle (YouTube) | `strat/`, `run_breakout.py` | **Failed**, see [strat/RESULTS.md](strat/RESULTS.md) |

---

# ORB — Opening Range Breakout on "Stocks in Play"

A research project. **It places no orders.** It tests whether a published
day-trading strategy still works once you add the costs the paper left out.

Source: Zarattini, Barbon & Aziz (2024), *A Profitable Day Trading Strategy
For The U.S. Equity Market*, SSRN 4729284.

## The strategy in plain words

1. **Filter.** Stocks over $5 that trade at least 1M shares a day and move at
   least $0.50 a day on average (ATR).
2. **Watch the first 5 minutes** (9:30–9:35 ET). That candle is the
   *opening range*.
3. **Find "stocks in play".** Relative volume = this morning's first-5-minute
   volume ÷ the average of the last 14 mornings. Keep the top 20 with
   relative volume ≥ 1 (busier than usual, usually because of news).
4. **Direction.** Green first candle → only buy. Red → only short.
5. **Entry.** Buy if price breaks the opening-range high (short if it breaks
   the low).
6. **Stop.** 10% of the stock's ATR away from the entry price.
7. **Exit.** At the stop, or at 4:00 PM. Never held overnight.
8. **Size.** Each trade risks 1% of the account. Total exposure ≤ 4×.

**Example.** NVDA's first candle is green and it traded 8× its normal volume.
The opening-range high is $150 and ATR is $5. Buy at $150.01, stop at $149.51
(risk $0.50 a share = "1R"). If it closes at $153, that trade made +6R.

## What the test checks (fixed before seeing any result)

| Step | Question |
|---|---|
| 1. Reproduce | Do we get close to the paper's +1,637% (2016–2023)? If not, our data or code differs and nothing else counts. |
| 2. Slippage | Does it survive 2 / 5 / 10 bps per side? The paper modeled none. |
| 3. Out of sample | Does it work in 2024 onward? The paper was published in Feb 2024, so it had never seen this data. |
| 4. Variants | 15-minute range, long-only, no leverage, $5k account. |
| 5. Rebounds | Do the shorts blow up when the market rebounds from a bottom? |

**Pass bar:** out of sample, with 5 bps slippage, the Sharpe beats SPY's and
alpha is positive.

## How the code works

```
orb/fetch.py     downloads bars from Alpaca (read-only), caches monthly files
orb/orb.py       the strategy: features, candidates, trade simulation, sizing
run_orb.py       runs the whole test plan and writes results/summary.md
tests/           offline tests on hand-made data (no keys needed)
```

The pipeline, in order:

1. **Daily bars** for every US stock, including delisted ones. Leaving out the
   dead companies would make any backtest look better than reality
   ("survivorship bias").
2. **Daily features.** ATR and average volume use only the *previous* 14
   days. Using today's numbers would leak information the strategy couldn't
   have had at 9:35. A test checks exactly this.
3. **Opening bars.** The first three 5-minute bars of the day, fetched only
   for stocks that pass the filter. This gives relative volume and the
   opening range.
4. **Candidates.** The top 20 by relative volume each day.
5. **1-minute bars** for those 20 names only. That's what makes 10 years of
   minute data affordable.
6. **Simulate each trade once**, then size it for each variant. Fills are
   deliberately pessimistic:
   - if price jumps past the entry level, you fill at the worse price;
   - if a single minute touches both entry and stop, we assume the stop hit;
   - every fill pays the slippage cost.
7. **Report.** Return, Sharpe, drawdown, alpha/beta vs SPY, win rate,
   average R.

## Running it

Add `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY` as repository secrets.
Paper-account keys are fine: the study only reads data. Then go to
**Actions → orb study → Run workflow**:

- `probe`: checks which data feeds your keys can read (about 10 seconds)
- `smoke`: 2 months, to check the pipeline end to end
- `full`: 2016 to the last complete month (a few hours; resumes if it times out)

Offline tests: `pip install -r requirements.txt && python -m pytest -q`
