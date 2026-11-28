"""End-to-end run of run_orb.main() on a fake market, no network.

Checks the wiring (fetch -> features -> candidates -> simulate -> report),
not the strategy. The fake market: 6 symbols, ~4 months of sessions, one
symbol ("HOT") gets 5x opening volume and trends up on a few days.
"""
import numpy as np
import pandas as pd

import run_orb
from orb import fetch

SYMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "HOT"]
DAYS = pd.bdate_range("2023-12-01", "2024-03-29")
HOT_DAYS = set(DAYS[60::7])


def fake_daily(*a, **k):
    rows = []
    for s in SYMS:
        for d in DAYS:
            rows.append(dict(symbol=s, date=d, open=50.0, high=51.0, low=49.0,
                             close=50.0, volume=3_000_000))
    return pd.DataFrame(rows)


def fake_bars(symbols, timeframe, start, end, adjustment="raw"):
    # only used for SPY daily
    px = 400 * np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, len(DAYS)))
    t = DAYS.tz_localize(fetch.ET)
    return pd.DataFrame({"symbol": "SPY", "t": t, "open": px, "high": px,
                         "low": px, "close": px, "volume": 1})


def fake_opening(pool, cache):
    rows = []
    for d, syms in pool.items():
        for s in syms:
            hot = s == "HOT" and d in HOT_DAYS
            for k in range(3):
                rows.append(dict(symbol=s, date=d, k=k, open=50.0, high=50.5,
                                 low=49.8, close=50.3 if hot or s < "C" else 49.9,
                                 volume=50_000 if hot else 10_000))
    return pd.DataFrame(rows)


SESSION = {}


def fake_session(picks, cache, months=None):
    for d, syms in picks.items():
        for s in syms:
            m = np.arange(0, 390)
            px = 50.4 + 0.01 * m if s == "HOT" else 50.4 - 0.0005 * m
            SESSION[(s, d)] = pd.DataFrame({"open": px, "high": px + 0.05,
                                            "low": px - 0.05, "close": px, "minute": m})


def fake_load_month(cache, mo):
    return {k: v for k, v in SESSION.items() if pd.Timestamp(k[1]).strftime("%Y-%m") == mo}


def test_smoke_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ORB_SMOKE", "1")
    monkeypatch.setattr(fetch, "universe", lambda cache: SYMS)
    monkeypatch.setattr(fetch, "daily", fake_daily)
    monkeypatch.setattr(fetch, "bars", fake_bars)
    monkeypatch.setattr(fetch, "opening_bars", fake_opening)
    monkeypatch.setattr(fetch, "session_bars", fake_session)
    monkeypatch.setattr(fetch, "load_month", fake_load_month)
    from orb import ticks
    monkeypatch.setattr(ticks, "minute_trades", lambda sym, day, minute: [49.0, 51.0, 50.9])
    run_orb.main()
    md = (tmp_path / "results" / "summary.md").read_text()
    assert "1_reproduce_paper" in md and "SPY buy & hold" in md
    js = pd.read_json(tmp_path / "results" / "summary.json")
    rep = js[js["variant"].str.startswith("1_reproduce")].iloc[0]
    assert rep["trades"] > 0          # HOT days produced trades
