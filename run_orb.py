"""Run the full ORB study: fetch data, simulate, report.

    python run_orb.py              # full study, 2016 -> last complete month
    ORB_SMOKE=1 python run_orb.py  # two months only, to check the pipeline

Places no orders. Reads market data from Alpaca only.

THE TEST PLAN -- fixed before any real-data result was seen
-----------------------------------------------------------
1. Reproduce the paper: 5-min ORB, long+short, 4x cap, $0.0035/share
   commission, no slippage, $25k, 2016-2023. Paper reports +1,637%, Sharpe 2.81.
   If we can't get close, our data or engine differs and nothing else counts.
2. Add slippage (Alpaca: $0 commission): 0 / 2 / 5 / 10 bps per side.
3. Out of sample: the same rules on 2024-01 onward (paper published Feb 2024).
4. Variants at 5 bps: 15-min range, long-only, no leverage (1x), both, $5k start.
5. Short side during market rebounds (Byun & Jeon warning).
PASS bar: out-of-sample, at 5 bps slippage, Sharpe > SPY's AND positive alpha.

Added after the smoke run (a fill-model fix, not a strategy change): the
entry minute is ambiguous on 1-minute bars, so every variant is reported
under two rules that bracket the truth -- [worst] stopped if the entry
minute touches the stop; [close] only if it closes past it -- and a tick
sample measures which bound reality sits nearer to.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from orb import fetch, ticks
from orb.orb import (Config, daily_features, opening_ranges, select_candidates,
                     simulate_candidates, portfolio, stats, trade_stats)

IS_START, IS_END = "2016-01-01", "2023-12-31"
OOS_START = "2024-01-01"
REBOUNDS = [("2020-03-23", "2020-08-31"), ("2022-10-13", "2023-07-31")]
SLIPS_5 = [0, 2, 5, 10]
SLIPS_15 = [0, 5]
RULES = ["worst", "close"]


def window():
    smoke = os.environ.get("ORB_SMOKE") == "1"
    if smoke:
        return date(2024, 2, 1), date(2024, 3, 31), True
    end = date.today().replace(day=1) - timedelta(days=1)      # last full month
    return date.fromisoformat(os.environ.get("ORB_START", IS_START)), end, False


def forward_pool(feat: pd.DataFrame, days, lookback: int) -> dict:
    """Symbols whose opening bars we need on each day: anyone eligible today
    or within the next `lookback` sessions (their relative volume will need
    today's opening volume as history)."""
    e = feat.pivot_table(index="date", columns="symbol", values="eligible",
                         aggfunc="first").reindex(days).fillna(False).astype(bool)
    fwd = e[::-1].rolling(lookback + 1, min_periods=1).max()[::-1].astype(bool)
    return {d: list(fwd.columns[fwd.loc[d].to_numpy()]) for d in fwd.index
            if fwd.loc[d].any()}


def main():
    start, end, smoke = window()
    cache = Path("data/orb") / ("smoke" if smoke else f"{start}_{end}")
    cache.mkdir(parents=True, exist_ok=True)
    out = Path("results"); out.mkdir(exist_ok=True)
    print(f"ORB study {start} -> {end}  feed={fetch.FEED}  smoke={smoke}", flush=True)

    # ---- 1. universe + daily bars (incl. delisted names)
    syms = fetch.universe(cache)
    print(f"universe: {len(syms)} symbols (active + delisted)", flush=True)
    d0 = (start - timedelta(days=60)).isoformat()
    daily = fetch.daily(syms, d0, end.isoformat(), cache)
    base = Config()
    feat = daily_features(daily, base)
    spy = fetch.bars(["SPY"], "1Day", d0, end.isoformat(), adjustment="all")
    spy = spy.assign(date=spy["t"].dt.tz_localize(None).dt.normalize()).set_index("date")["close"]
    bench = spy.pct_change().dropna()
    sessions = list(spy.index)

    # ---- 2. opening bars for the candidate pool
    pre = pd.Timestamp(start) - pd.Timedelta(days=35)       # history for rel. vol
    pool_days = [d for d in sessions if pre <= d <= pd.Timestamp(end)]
    pool = forward_pool(feat, pool_days, base.lookback)
    print(f"opening-bar pool: {len(pool)} days, avg {np.mean([len(v) for v in pool.values()]):.0f} names/day", flush=True)
    ob = fetch.opening_bars(pool, cache)

    # ---- 3. candidates for 5- and 15-minute ranges, then their 1-min bars
    cands = {}
    for m in (5, 15):
        cfg = replace(base, or_minutes=m)
        c = select_candidates(feat, opening_ranges(ob, cfg, feat[["symbol", "date", "vol_factor"]]), cfg)
        cands[m] = c[(c["date"] >= pd.Timestamp(start)) & (c["date"] <= pd.Timestamp(end))]
        print(f"{m}-min candidates: {len(cands[m])} over {cands[m]['date'].nunique()} days", flush=True)
    picks = {}
    for c in cands.values():
        for d, g in c.groupby("date"):
            picks.setdefault(d, set()).update(g["symbol"])
    fetch.session_bars({d: sorted(s) for d, s in picks.items()}, cache)

    # ---- 4. simulate every candidate once per (range, slippage)
    trades = {}
    months = sorted({pd.Timestamp(d).strftime("%Y-%m") for d in picks})
    for mo in months:
        mb = fetch.load_month(cache, mo)
        for m, slips in ((5, SLIPS_5), (15, SLIPS_15)):
            cm = cands[m][cands[m]["date"].dt.strftime("%Y-%m") == mo]
            for s in slips:
                for rule in RULES:
                    t = simulate_candidates(cm, mb, replace(base, or_minutes=m, slippage_bps=s,
                                                            entry_bar=rule))
                    trades.setdefault((m, s, rule), []).append(t)
    trades = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in trades.items()}

    # ---- 4b. exact entry minutes from ticks (ORB_TICKS=1; 5-minute range only)
    use_ticks = os.environ.get("ORB_TICKS") == "1"
    if use_ticks:
        info = ticks.resolve_all(trades[(5, max(SLIPS_5), "worst")], cache, "5m")
        print(f"tick-resolved entry minutes: {len(info)}", flush=True)
        for mo in months:
            mb = fetch.load_month(cache, mo)
            cm = cands[5][cands[5]["date"].dt.strftime("%Y-%m") == mo]
            for s in SLIPS_5:
                t = simulate_candidates(cm, mb, replace(base, or_minutes=5, slippage_bps=s,
                                                        entry_bar="tick"), info)
                trades.setdefault((5, s, "tick"), []).append(t)
        for s in SLIPS_5:
            v = trades[(5, s, "tick")]
            trades[(5, s, "tick")] = pd.concat(v, ignore_index=True) if v else pd.DataFrame()

    # ---- 5. variants
    def run(name, m, s, lo, hi, rule, **kw):
        cfg = replace(base, or_minutes=m, slippage_bps=s, entry_bar=rule,
                      **{k: v for k, v in kw.items() if k != "equity"})
        name = f"{name} [{rule}]"
        t = trades[(m, s, rule)]
        t = t[(t["date"] >= pd.Timestamp(lo)) & (t["date"] <= pd.Timestamp(hi))] if not t.empty else t
        days = [d for d in sessions if pd.Timestamp(lo) <= d <= pd.Timestamp(hi)]
        r = portfolio(t, days, cfg, kw.get("equity", 25_000.0))
        row = {"variant": name, "window": f"{lo}..{hi}"}
        row.update(stats(r.daily, bench)); row.update(trade_stats(r.trades))
        return row, r

    windows = [("IS", IS_START, IS_END), ("OOS", OOS_START, end.isoformat())]
    if smoke:
        windows = [("SMOKE", start.isoformat(), end.isoformat())]
    rows = []
    lo0, hi0 = windows[0][1], windows[0][2]
    rules5 = RULES + (["tick"] if use_ticks else [])
    for rule in rules5:
        rows.append(run("1_reproduce_paper (5m L/S 4x, IBKR comm, 0 slip)", 5, 0, lo0, hi0, rule,
                        commission_per_share=0.0035)[0])
    for tag, lo, hi in windows:
        for rule in rules5:
            for s in SLIPS_5:
                rows.append(run(f"{tag} 5m L/S 4x slip={s}bp", 5, s, lo, hi, rule)[0])
            if rule != "tick":
                for s in SLIPS_15:
                    rows.append(run(f"{tag} 15m L/S 4x slip={s}bp", 15, s, lo, hi, rule)[0])
            rows.append(run(f"{tag} 5m LONG-ONLY 4x slip=5bp", 5, 5, lo, hi, rule, allow_short=False)[0])
            rows.append(run(f"{tag} 5m L/S NO-LEVERAGE slip=5bp", 5, 5, lo, hi, rule, max_leverage=1.0)[0])
            rows.append(run(f"{tag} 5m LONG-ONLY NO-LEVERAGE slip=5bp", 5, 5, lo, hi, rule,
                            allow_short=False, max_leverage=1.0)[0])
            rows.append(run(f"{tag} 5m L/S 4x slip=5bp $5k start", 5, 5, lo, hi, rule, equity=5_000.0)[0])
        bs = stats(bench[(bench.index >= lo) & (bench.index <= hi)])
        rows.append({"variant": f"{tag} SPY buy & hold", "window": f"{lo}..{hi}", **bs})

    # ---- 5b. which bound is reality nearer? tick-check a sample
    calib = []
    tw = trades[(5, 0, "worst")]
    for tag, lo, hi in windows:
        part = tw[(tw["date"] >= pd.Timestamp(lo)) & (tw["date"] <= pd.Timestamp(hi))] if not tw.empty else tw
        if part.empty:
            continue
        n = 40 if smoke else int(os.environ.get("ORB_TICK_SAMPLE", "300"))
        c = ticks.calibrate(part, n)
        calib.append({"window": tag, **c})
        print(f"tick calibration {tag}: {c}", flush=True)

    # ---- 6. short side during rebounds
    rebound = []
    t5 = trades[(5, 5, "tick" if use_ticks else "close")]
    if not t5.empty:
        sh = t5[t5["direction"] < 0]
        r_mult = (sh["exit"] - sh["entry"]) * sh["direction"] / sh["risk_ps"]
        rebound.append({"period": "all shorts", "n": int(len(sh)), "avg_r": float(r_mult.mean()) if len(sh) else None})
        for lo, hi in REBOUNDS:
            k = (sh["date"] >= lo) & (sh["date"] <= hi)
            rebound.append({"period": f"rebound {lo}..{hi}", "n": int(k.sum()),
                            "avg_r": float(r_mult[k].mean()) if k.any() else None})

    # ---- 7. report
    df = pd.DataFrame(rows)
    cols = ["variant", "total_return", "cagr", "sharpe", "max_drawdown", "alpha_ann",
            "beta", "trades", "win_rate", "avg_r"]
    df = df[[c for c in cols if c in df.columns]]
    pct = ["total_return", "cagr", "max_drawdown", "alpha_ann", "win_rate"]
    show = df.copy()
    for c in pct:
        if c in show:
            show[c] = show[c].map(lambda x: f"{x:.1%}" if pd.notna(x) else "")
    for c in ("sharpe", "beta", "avg_r"):
        if c in show:
            show[c] = show[c].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    md = ("# ORB study results\n\n" + show.to_markdown(index=False)
          + "\n\n## Entry-minute ambiguity, checked against ticks (5m, 0bp)\n\n"
          + "truly_stopped_share = of the trades [worst] stops on the entry minute, the share "
          + "the ticks confirm really were stopped. Near 1 -> trust [worst]; near 0 -> trust [close].\n\n"
          + pd.DataFrame(calib).to_markdown(index=False)
          + f"\n\n## Shorts in rebounds (5bp, [{'tick' if use_ticks else 'close'}])\n\n"
          + pd.DataFrame(rebound).to_markdown(index=False) + "\n")
    (out / "summary.md").write_text(md)
    df.to_json(out / "summary.json", orient="records", indent=1)
    for k, v in trades.items():
        if not v.empty:
            v.to_parquet(out / f"trades_{k[0]}m_{k[1]}bp_{k[2]}.parquet")
    print(md, flush=True)


if __name__ == "__main__":
    main()
