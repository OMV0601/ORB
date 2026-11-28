"""End-to-end run_breakout.main() on a fake random-walk market (no network)."""
import numpy as np
import pandas as pd

import run_breakout
from orb import fetch


def fake_bars(symbols, timeframe, start, end, adjustment="raw"):
    rng = np.random.default_rng(1)
    if timeframe == "1Day":
        t = pd.bdate_range(start, end).tz_localize(fetch.ET)
    else:
        days = pd.bdate_range(start, end)
        t = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 30 * k) for d in days for k in range(13)]).tz_localize(fetch.ET)
    rows = []
    for s in symbols:
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(t))))
        o = np.r_[px[0], px[:-1]]
        rows.append(pd.DataFrame({"symbol": s, "t": t, "open": o,
                                  "high": np.maximum(o, px) * 1.002,
                                  "low": np.minimum(o, px) * 0.998,
                                  "close": px, "volume": 1000}))
    return pd.concat(rows, ignore_index=True)


def test_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SMOKE", "1")
    monkeypatch.setattr(run_breakout, "ETFS", ["SPY", "QQQ", "IWM"])
    monkeypatch.setattr(fetch, "bars", fake_bars)
    run_breakout.main()
    md = (tmp_path / "results" / "breakout" / "summary.md").read_text()
    assert "random-entry baseline" in md and "SPY buy & hold" in md
    js = pd.read_json(tmp_path / "results" / "breakout" / "summary.json")
    assert js.loc[js["variant"].str.contains("L/S slip=5bp"), "trades"].max() > 0
