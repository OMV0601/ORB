"""Run the video-breakout study.  python run_breakout.py  (SMOKE=1 for a quick run)

Places no orders. Reads Alpaca market data only.

TEST PLAN -- fixed before any real-data result was seen
-------------------------------------------------------
Universe  22 liquid ETFs (indexes, sectors, bonds, gold). ETFs rarely
          delist, so there is no survivorship bias, and the evidence for
          breakouts is strongest on indexes, not single stocks.
Timeframes  1-hour bars (session-aligned) and daily bars.
1. Main result: frozen rules, long+short, 5 bps slippage, 2016-2023
   (in sample) and 2024+ (out of sample).
2. Slippage ladder: 0 / 5 / 10 bps.  Long-only variant.
3. Random-entry baseline: same exits, same stop distance, random entry
   bars. If real entries don't beat random ones, the breakout signal adds
   nothing (p-value = share of 200 random runs with avg R >= the real one).
4. Sensitivity (REPORTED, NOT CHOSEN FROM): box 20 vs 40 bars, box width
   3 / 4 / 6 ATR. A real edge shouldn't depend on one lucky setting.
PASS bar: out of sample at 5 bps, Sharpe > SPY's AND random-entry p < 0.05.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from orb import fetch
from strat.breakout import (Config, add_indicators, signals, simulate,
                            trades_for_symbol, r_multiple, portfolio, stats)

ETFS = ["SPY", "QQQ", "IWM", "DIA", "XLF", "XLK", "XLE", "XLV", "XLI", "XLY",
        "XLP", "XLU", "XLB", "SMH", "XBI", "KRE", "GLD", "SLV", "TLT", "HYG",
        "EEM", "EFA"]
IS_START, IS_END, OOS_START = "2016-01-01", "2023-12-31", "2024-01-01"


def load(tf: str, start: str, end: str, cache: Path) -> dict:
    f = cache / f"bars_{tf}.parquet"
    if f.exists():
        raw = pd.read_parquet(f)
    else:
        raw = fetch.bars(ETFS, "1Day" if tf == "1D" else "30Min", start, end, adjustment="all")
        raw.to_parquet(f)
    out = {}
    for s, g in raw.groupby("symbol"):
        g = g.set_index("t").sort_index()[["open", "high", "low", "close", "volume"]]
        if tf == "1D":
            g.index = g.index.tz_localize(None).normalize()
        else:
            # regular session only, then 1-hour bins anchored at 9:30 ET:
            # 9:30, 10:30, ... 15:30 (the last one is 30 minutes long)
            m = g.index.hour * 60 + g.index.minute
            g = g[(m >= 570) & (m < 960)]
            g = g.resample("60min", offset="30min").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last",
                 "volume": "sum"}).dropna()
            g.index = g.index.tz_localize(None)
        out[s] = g
    return out


def run_variant(data, cfg, lo, hi):
    trades = {}
    for s, df in data.items():
        ts = trades_for_symbol(df, cfg, s)
        idx = df.index
        trades[s] = [t for t in ts if pd.Timestamp(lo) <= idx[t.entry_i] <= pd.Timestamp(hi) + pd.Timedelta(days=1)]
    daily = portfolio(data, trades, cfg)
    days = pd.bdate_range(lo, hi)
    days = days[days.isin(data["SPY"].index.normalize().unique())]
    out = stats(daily, days)
    allt = [t for v in trades.values() for t in v]
    rs = np.array([r_multiple(t) for t in allt]) if allt else np.array([])
    out.update(trades=len(allt), avg_r=float(rs.mean()) if len(rs) else np.nan,
               win_rate=float((rs > 0).mean()) if len(rs) else np.nan)
    return out, trades


def random_baseline(data, cfg, trades, lo, hi, n_runs=200, seed=0):
    """Same exits, same stop distance (in ATR), random entry bars."""
    rng = np.random.default_rng(seed)
    real = [r_multiple(t) for v in trades.values() for t in v]
    if not real:
        return {}
    ind = {s: add_indicators(df, cfg) for s, df in data.items()}
    dist = []
    for s, ts in trades.items():
        a = ind[s]["atr"].to_numpy()
        for t in ts:
            dist.append(abs(t.entry - t.stop0) / a[t.entry_i - 1])
    m = float(np.median(dist))
    means = []
    for _ in range(n_runs):
        rs = []
        for s, ts in trades.items():
            d = ind[s]
            idx = d.index
            ok = np.nonzero((idx >= pd.Timestamp(lo)) & (idx <= pd.Timestamp(hi))
                            & np.isfinite(d["atr"].to_numpy()))[0]
            if len(ok) < 2 or not ts:
                continue
            for t in ts:
                i = int(rng.choice(ok[:-1]))
                a = d["atr"].iloc[i]
                stop = d["close"].iloc[i] - t.direction * m * a
                rt = simulate(d, i + 1, t.direction, stop, cfg, s)
                if rt is not None:
                    rs.append(r_multiple(rt))
        if rs:
            means.append(np.mean(rs))
    means = np.array(means)
    real_mean = float(np.mean(real))
    return {"real_avg_r": real_mean, "random_avg_r": float(means.mean()),
            "p_value": float((means >= real_mean).mean())}


def main():
    smoke = os.environ.get("SMOKE") == "1"
    end = date.today().replace(day=1) - timedelta(days=1)
    start = "2023-06-01" if smoke else "2015-09-01"
    cache = Path("data/breakout") / ("smoke" if smoke else "full"); cache.mkdir(parents=True, exist_ok=True)
    out = Path("results/breakout"); out.mkdir(parents=True, exist_ok=True)
    windows = ([("SMOKE", "2023-09-01", end.isoformat())] if smoke
               else [("IS", IS_START, IS_END), ("OOS", OOS_START, end.isoformat())])
    base = Config()
    rows, rand = [], []
    for tf in ("1H", "1D"):
        data = load(tf, start, end.isoformat(), cache)
        print(f"{tf}: {len(data)} symbols, {sum(len(v) for v in data.values())} bars", flush=True)
        for tag, lo, hi in windows:
            spy = data["SPY"]["close"]
            spy_d = spy.groupby(spy.index.normalize()).last().pct_change()
            days = spy_d.loc[lo:hi].index
            rows.append({"variant": f"{tf} {tag} SPY buy & hold", **stats(spy_d.loc[lo:hi], days)})
            main_res, main_tr = None, None
            for s in (0, 5, 10):
                r, tr = run_variant(data, replace(base, slippage_bps=s), lo, hi)
                rows.append({"variant": f"{tf} {tag} L/S slip={s}bp", **r})
                if s == 5:
                    main_res, main_tr = r, tr
            r, _ = run_variant(data, replace(base, allow_short=False), lo, hi)
            rows.append({"variant": f"{tf} {tag} LONG-ONLY slip=5bp", **r})
            rb = random_baseline(data, base, main_tr, lo, hi, n_runs=20 if smoke else 200)
            rand.append({"test": f"{tf} {tag} random-entry baseline", **rb})
            for bb in (20, 40):
                for bw in (3.0, 4.0, 6.0):
                    if (bb, bw) == (20, 4.0):
                        continue
                    r, _ = run_variant(data, replace(base, box_bars=bb, box_max_atr=bw), lo, hi)
                    rows.append({"variant": f"{tf} {tag} sens box={bb} width={bw}ATR", **r})
            print(f"  {tf} {tag} done", flush=True)

    df = pd.DataFrame(rows)
    cols = ["variant", "ann_return", "sharpe", "max_drawdown", "trades", "win_rate", "avg_r"]
    df = df[[c for c in cols if c in df.columns]]
    show = df.copy()
    for c in ("ann_return", "max_drawdown", "win_rate"):
        show[c] = show[c].map(lambda x: f"{x:.1%}" if pd.notna(x) else "")
    for c in ("sharpe", "avg_r"):
        show[c] = show[c].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    md = ("# Video breakout study\n\nReturns are simple (no compounding), as a share of "
          "starting capital; 1% of capital risked per trade.\n\n" + show.to_markdown(index=False)
          + "\n\n## Random-entry baseline (5 bps)\n\n" + pd.DataFrame(rand).to_markdown(index=False) + "\n")
    (out / "summary.md").write_text(md)
    df.to_json(out / "summary.json", orient="records", indent=1)
    print(md, flush=True)


if __name__ == "__main__":
    main()
