# ORB results: what the backtest found

**Bottom line:** **FAIL. Don't trade this.** Measured with real tick data, the strategy had
a small edge before costs in 2016–23 (+0.16R per trade). In 2024–26, data the
paper never saw, that edge was **zero even with no costs at all** (−0.00R).
With a realistic 5 bps slippage, every version loses money in both periods,
roughly −40% to −90% out of sample, against SPY's +64%.

Tested on every US stock from 2016 to Oct 2026 (including delisted ones),
with 1-minute bars from Alpaca's full-market (SIP) feed. 2016–2023 is the
paper's own period ("in sample"). 2024 onward is data the paper never saw
("out of sample", OOS).

## The pass bar (set before any result was seen)
Out of sample, with 5 bps slippage per side: **Sharpe higher than SPY's AND
positive alpha.**

## The one problem that decides everything: the entry minute

A 1-minute bar shows the high and low of that minute, but not which came
first. Take a long trade. In the minute price breaks above the level, the
minute's low might have happened *before* the breakout, while we weren't in
the trade yet, or *after*, when it would stop us out. The stop is tiny (10% of
the stock's daily range), so this case comes up on about half of all trades.

| Fill rule | What it assumes |
|---|---|
| `[worst]` | the dip came after we got in, so we're stopped |
| `[close]` | stopped only if the minute *closes* past the stop (generous) |
| `[tick]` | **looked up in tick-by-tick trade data, so this is what really happened** |

A random sample of 300 per period, checked against ticks: **42% (2016–23)
and 67% (2024–26)** of the "worst-case" stop-outs really were stop-outs. So
neither shortcut is right, and only `[tick]` is trustworthy.

## Average result per trade (in R; 1R = the amount risked)

| | 2016–23, 0 bps | 2016–23, 5 bps | 2024–26 OOS, 0 bps | 2024–26 OOS, 5 bps |
|---|---|---|---|---|
| `[worst]` | −0.19 | −0.61 | −0.29 | −0.62 |
| `[close]` | +0.34 | −0.02 | +0.38 | +0.05 |
| **`[tick]`** | **+0.16** | **−0.23** | **−0.00** | **−0.34** |

## Portfolio results, out of sample (2024 – Oct 2026), 5 bps slippage

| Version | Return | Sharpe | Alpha / yr | vs SPY (Sharpe 1.22) |
|---|---|---|---|---|
| Long/short, 4× leverage | −88.4% | −2.26 | −72% | ❌ |
| Long-only, 4× | −90.9% | −1.98 | −83% | ❌ |
| Long/short, no leverage | −41.7% | −2.36 | −19% | ❌ |
| Long-only, no leverage | −44.6% | −1.93 | −22% | ❌ |
| Long/short 4×, $5k start | −85.0% | −2.05 | −63% | ❌ |

All rows use the `[tick]` fill rule. Even the generous `[close]` rule only
just clears the bar on the long/short no-leverage version (Sharpe 1.46), and
the tick data shows that rule is too optimistic.

## Other findings
- **Slippage is the killer.** Each 2–5 bps per side costs roughly
  0.1–0.3R per trade, because the stop is so tight. At 10 bps every version
  loses money.
- **5-minute beats 15-minute**, as the paper reported. But the gap partly
  comes from the 5-minute range being more exposed to the fill rule.
- **The shorts lose overall and do worse in rebounds**, as Byun & Jeon warned
  (`[tick]`, 5 bps): −0.25R overall, −0.26R in Mar–Aug 2020, and −0.31R in
  Oct 2022–Jul 2023.
- **The edge decayed after publication.** At zero cost it was +0.16R per trade
  in 2016–23 and 0.00R from 2024. That's a common pattern once a strategy is
  public.
- **Reproducing the paper:** our numbers sit between `[worst]` (−99.6%) and
  `[close]` (+141,000%) for 2016–23. The paper's +1,637% is inside that
  range, so the gap is about fill assumptions, not a broken engine. With exact ticks and no costs, 2016–23 comes out at +7,457% (no commission), so the paper's in-sample result is plausible **before costs**. The paper
  doesn't say how it handled the entry minute.

## Caveats (things this test does NOT include)
- **No short-borrow fees, and every candidate is assumed shortable.** In
  reality, many stocks in play are hard to borrow. This flatters the
  long/short versions.
- **Stop orders fill at the stop price** unless the next minute *opens*
  beyond it. Real stops in fast stocks slip more.
- **The 4× leverage versions need a margin account.**
- **Ticker reuse:** a few delisted tickers were later given to other
  companies. That's rare, and it isn't corrected for.

## Files
- `results/summary.md` in the workflow artifacts has every variant.
- The code: `orb/orb.py` (rules), `run_orb.py` (test plan), `orb/ticks.py`
  (tick lookup).
