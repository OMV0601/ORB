"""Resolve ambiguous entry minutes with tick-by-tick trades (read-only).

A 1-minute bar only says the minute's open/high/low/close, not the ORDER.
If a long's entry minute dipped below the stop, did the dip come before the
breakout (harmless) or after (stopped out)? The individual trades answer it.
"""
from __future__ import annotations

import urllib.parse
from datetime import datetime, time as dtime, timedelta

import pandas as pd

from orb import fetch

TRADES = "https://data.alpaca.markets/v2/stocks/trades"


def minute_trades(symbol: str, day, minute: int) -> list[float]:
    """Prices of every trade in that minute (minute = minutes after 9:30 ET), in order."""
    t0 = datetime.combine(pd.Timestamp(day).date(), dtime(9, 30), fetch.ET) + timedelta(minutes=minute)
    q = {"symbols": symbol, "start": t0.isoformat(),
         "end": (t0 + timedelta(seconds=59, microseconds=999999)).isoformat(),
         "limit": "10000", "feed": fetch.FEED}
    prices, page = [], None
    while True:
        if page:
            q["page_token"] = page
        js = fetch.get(TRADES + "?" + urllib.parse.urlencode(q))
        prices += [x["p"] for x in (js.get("trades") or {}).get(symbol, [])]
        page = js.get("next_page_token")
        if not page:
            return prices


def truly_stopped(prices: list[float], direction: int, level: float, stop: float):
    """True/False: did price reach the stop AFTER first trading through the
    level? None if the ticks never crossed the level (data mismatch)."""
    for k, p in enumerate(prices):
        if (direction > 0 and p >= level) or (direction < 0 and p <= level):
            after = prices[k:]
            return (min(after) <= stop) if direction > 0 else (max(after) >= stop)
    return None


def entry_info(prices, direction, level):
    """(first trade price through the level, most adverse price after it)."""
    for k, p in enumerate(prices):
        if (direction > 0 and p >= level) or (direction < 0 and p <= level):
            after = prices[k:]
            return p, (min(after) if direction > 0 else max(after))
    return None


def resolve_all(trades: pd.DataFrame, cache, tag: str) -> dict:
    """Tick-resolve every ambiguous entry minute. trades: simulate_candidates
    output under entry_bar='worst' at the HIGHEST slippage (its stops sit
    closest to the entry, so its ambiguous set contains every other one's).
    Saved per month under cache/ticks_<tag>/ so a timed-out job resumes.
    Returns {(symbol, date): (entry_minute, first_px, extreme_after)}."""
    from pathlib import Path
    d = Path(cache) / f"ticks_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    amb = trades[trades["ambiguous"]].copy()
    amb["mo"] = pd.to_datetime(amb["date"]).dt.strftime("%Y-%m")
    for mo, g in amb.groupby("mo"):
        f = d / f"{mo}.parquet"
        if f.exists():
            continue
        rows = []
        for r in g.itertuples(index=False):
            try:
                info = entry_info(minute_trades(r.symbol, r.date, int(r.entry_minute)),
                                  int(r.direction), float(r.level))
            except Exception as e:
                print(f"    ticks failed {r.symbol} {r.date}: {e}", flush=True)
                info = None
            if info:
                rows.append(dict(symbol=r.symbol, date=r.date, minute=int(r.entry_minute),
                                 first_px=info[0], extreme=info[1]))
        pd.DataFrame(rows, columns=["symbol", "date", "minute", "first_px", "extreme"]).to_parquet(f)
        print(f"  ticks {tag}: {mo} ({len(g)} minutes)", flush=True)
    parts = [pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))]
    allr = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return {(r.symbol, pd.Timestamp(r.date)): (int(r.minute), float(r.first_px), float(r.extreme))
            for r in allr.itertuples(index=False)}


def calibrate(trades: pd.DataFrame, n: int, seed: int = 0) -> dict:
    """trades: simulate_candidates output under entry_bar='worst'. Samples
    trades stopped ON their entry minute because the minute merely touched
    the stop, and checks each against the ticks."""
    amb = trades[(trades["reason"] == "stop") & trades["ambiguous"]
                 & (trades["exit_minute"] == trades["entry_minute"])]
    if amb.empty:
        return {"sampled": 0}
    smp = amb.sample(min(n, len(amb)), random_state=seed)
    res = []
    for r in smp.itertuples(index=False):
        try:
            px = minute_trades(r.symbol, r.date, int(r.entry_minute))
        except Exception as e:                       # keep going; count it
            print(f"    ticks failed {r.symbol} {r.date}: {e}", flush=True)
            continue
        res.append(truly_stopped(px, int(r.direction), float(r.level), float(r.stop)))
    known = [x for x in res if x is not None]
    return {"entry_minute_stops_total": int(len(amb)),
            "share_of_all_trades": float(len(amb) / len(trades)),
            "sampled": len(res), "resolved": len(known),
            "truly_stopped_share": (sum(known) / len(known)) if known else None}
