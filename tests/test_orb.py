"""Offline tests for research/orb/orb.py. Synthetic data, no network.

Each test builds a tiny market where the right answer is known by hand.
"""
import numpy as np
import pandas as pd
import pytest

from orb.orb import (Config, daily_features, opening_ranges, select_candidates,
                 simulate_trade, run_portfolio, stats)


def bars(rows, start_minute=5):
    """rows: list of (open, high, low, close)."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["minute"] = np.arange(start_minute, start_minute + len(df))
    return df


CFG = Config()


# ---- simulate_trade -------------------------------------------------------
def test_long_runs_to_close():
    b = bars([(99.5, 99.8, 99.4, 99.7), (99.8, 100.2, 99.9, 100.1), (100.1, 101, 100.0, 101)])
    t = simulate_trade(b, +1, level=100.0, atr=5.0, cfg=CFG)
    assert t.reason == "eod" and t.entry == 100.0 and t.exit == 101
    assert t.stop == pytest.approx(99.5)                     # 10% of $5 ATR
    assert (t.exit - t.entry) / t.risk_ps == pytest.approx(2.0)


def test_never_triggers():
    b = bars([(99, 99.9, 98, 99)] * 5)
    assert simulate_trade(b, +1, 100.0, 5.0, CFG).reason == "no_trigger"


def test_gap_through_entry_fills_at_open_not_level():
    b = bars([(101.0, 101.5, 100.9, 101.2)])
    t = simulate_trade(b, +1, 100.0, 5.0, CFG)
    assert t.entry == 101.0                                   # worse than level


def test_stop_hit_on_entry_bar_is_assumed():
    # range spans level AND stop in one minute -> assume the stop got hit
    b = bars([(99.9, 100.3, 99.3, 100.2)])
    t = simulate_trade(b, +1, 100.0, 5.0, CFG)
    assert t.reason == "stop" and t.exit == pytest.approx(99.5)


def test_stop_gap_fills_at_open():
    b = bars([(99.9, 100.2, 99.8, 100.1), (99.0, 99.2, 98.5, 98.8)])
    t = simulate_trade(b, +1, 100.0, 5.0, CFG)
    assert t.reason == "stop" and t.exit == 99.0              # gapped below 99.5


def test_short_mirror():
    b = bars([(100.1, 100.2, 99.9, 99.95), (99.9, 99.95, 98.0, 98.0)])
    t = simulate_trade(b, -1, 100.0, 5.0, CFG)
    assert t.reason == "eod" and t.entry == 100.0 and t.exit == 98.0
    assert t.stop == pytest.approx(100.5)


def test_slippage_hurts_both_sides():
    b = bars([(99.9, 100.2, 99.8, 100.1), (100.1, 101, 100, 101)])
    c = Config(slippage_bps=10)
    t = simulate_trade(b, +1, 100.0, 5.0, c)
    assert t.entry == pytest.approx(100.10) and t.exit == pytest.approx(101 * 0.999)


# ---- features: no lookahead ----------------------------------------------
def _daily(n=30, vol=2_000_000, price=50.0):
    d = pd.DataFrame({"symbol": "AAA", "date": pd.bdate_range("2020-01-01", periods=n)})
    d["open"] = price; d["high"] = price + 1; d["low"] = price - 1; d["close"] = price
    d["volume"] = vol
    return d


def test_features_use_prior_days_only():
    d = _daily()
    d.loc[d.index[-1], "volume"] = 10**12          # a huge volume TODAY
    d.loc[d.index[-1], "high"] = 10**6             # and a huge range TODAY
    f = daily_features(d, CFG)
    last = f.iloc[-1]
    assert last["avg_volume"] == 2_000_000         # today's volume not used
    assert last["atr"] == pytest.approx(2.0)       # today's range not used
    assert last["eligible"]


def test_eligibility_needs_full_lookback():
    f = daily_features(_daily(n=10), CFG)
    assert not f["eligible"].any()


def test_rel_vol_uses_prior_days_and_direction():
    rows = []
    days = pd.bdate_range("2020-01-01", periods=16)
    for i, day in enumerate(days):
        v = 1000 if i < 15 else 5000
        rows.append(dict(symbol="AAA", date=day, k=0, open=10, high=11, low=9.5,
                         close=10.5 if i == 15 else 9.8, volume=v))
    o = opening_ranges(pd.DataFrame(rows), CFG)
    last = o.iloc[-1]
    assert last["rel_vol"] == pytest.approx(5.0)
    assert last["direction"] == 1
    assert o.iloc[0]["rel_vol"] != o.iloc[0]["rel_vol"]       # NaN: no history


def test_top_n_and_long_only():
    day = pd.Timestamp("2020-02-03")
    ors = pd.DataFrame({"symbol": list("ABCD"), "date": day, "or_open": 10,
                        "or_high": 11, "or_low": 9, "or_close": [11, 9, 11, 11],
                        "or_volume": 1, "rel_vol": [5, 4, 3, 0.5],
                        "direction": [1, -1, 1, 1]})
    feat = pd.DataFrame({"symbol": list("ABCD"), "date": day, "open": 10,
                         "atr": 1.0, "avg_volume": 2e6, "eligible": True})
    c = select_candidates(feat, ors, Config(top_n=2))
    assert list(c["symbol"]) == ["A", "B"]                   # D fails rel. vol
    c = select_candidates(feat, ors, Config(top_n=2, allow_short=False))
    assert list(c["symbol"]) == ["A"]                        # B short dropped


# ---- portfolio -----------------------------------------------------------
def test_portfolio_sizing_and_return():
    day = pd.Timestamp("2020-02-03")
    cands = pd.DataFrame([dict(symbol="A", date=day, direction=1, or_high=100.0,
                               or_low=99.0, atr=5.0, rel_vol=3.0)])
    mb = {("A", day): bars([(99.9, 100.2, 99.8, 100.1), (100.1, 101, 100, 101)])}
    res = run_portfolio(cands, mb, [day], Config(sec_fee_rate=0, taf_per_share=0),
                        start_equity=25_000)
    t = res.trades.iloc[0]
    # 1% of 25k = $250 risk / $0.50 per share = 500 shares ($50k notional)
    # leverage cap 4 x 25k / 1 name = $100k -> not binding
    assert t["shares"] == 500
    assert res.daily.iloc[0] == pytest.approx(500 * 1.0 / 25_000)


def test_leverage_cap_binds():
    day = pd.Timestamp("2020-02-03")
    cands = pd.DataFrame([dict(symbol="A", date=day, direction=1, or_high=100.0,
                               or_low=99.0, atr=5.0, rel_vol=3.0)])
    mb = {("A", day): bars([(99.9, 100.2, 99.8, 100.1), (100.1, 101, 100, 101)])}
    res = run_portfolio(cands, mb, [day], Config(max_leverage=1.0), start_equity=25_000)
    assert res.trades.iloc[0]["shares"] == 250              # $25k / $100


def test_idle_days_count_as_zero():
    days = list(pd.bdate_range("2020-01-01", periods=5))
    res = run_portfolio(pd.DataFrame(columns=["date"]), {}, days, CFG)
    assert len(res.daily) == 5 and (res.daily == 0).all()


def test_stats_basic():
    s = stats(pd.Series([0.01, -0.005] * 126))
    assert s["days"] == 252 and s["max_drawdown"] > 0


def test_entry_bar_rule_close_vs_worst():
    # Minute dips to 99.3 (below the 99.5 stop) but closes at 100.2: under
    # "worst" that's a stop, under "close" the trade survives.
    b = bars([(99.9, 100.3, 99.3, 100.2), (100.2, 101, 100.1, 101)])
    w = simulate_trade(b, +1, 100.0, 5.0, Config(entry_bar="worst"))
    c = simulate_trade(b, +1, 100.0, 5.0, Config(entry_bar="close"))
    assert w.reason == "stop" and w.ambiguous
    assert c.reason == "eod" and c.ambiguous and c.exit == 101


def test_entry_bar_close_rule_still_stops_if_closed_past():
    b = bars([(99.9, 100.3, 99.3, 99.4)])
    c = simulate_trade(b, +1, 100.0, 5.0, Config(entry_bar="close"))
    assert c.reason == "stop"


def test_truly_stopped_ordering():
    from orb.ticks import truly_stopped
    # dip BEFORE the breakout: not stopped
    assert truly_stopped([99.4, 99.6, 100.0, 100.3], +1, 100.0, 99.5) is False
    # dip AFTER the breakout: stopped
    assert truly_stopped([99.9, 100.1, 99.4], +1, 100.0, 99.5) is True
    # short mirror
    assert truly_stopped([100.6, 100.0, 100.6], -1, 100.0, 100.5) is True
    assert truly_stopped([99.0, 99.2], +1, 100.0, 99.5) is None


def test_split_does_not_fake_volume_or_atr():
    # 2:1 split on day 20: raw price halves, raw volume doubles. Adjusted
    # series are flat. ATR and avg volume must come out in that day's units,
    # with no fake spike, and relative volume must stay ~1.
    days = pd.bdate_range("2020-01-01", periods=30)
    rows = []
    for i, d in enumerate(days):
        k = 2.0 if i >= 20 else 1.0           # shares multiply by 2 after split
        rows.append(dict(symbol="S", date=d, open=100 / k, high=101 / k, low=99 / k,
                         close=100 / k, volume=2e6 * k,
                         a_open=50, a_high=50.5, a_low=49.5, a_close=50, a_volume=4e6))
    f = daily_features(pd.DataFrame(rows), CFG)
    after = f[f["date"] == days[22]].iloc[0]
    before = f[f["date"] == days[18]].iloc[0]
    assert after["atr"] == pytest.approx(1.0)        # $1 range in post-split units
    assert before["atr"] == pytest.approx(2.0)       # $2 range in pre-split units
    assert after["avg_volume"] == pytest.approx(4e6) and before["avg_volume"] == pytest.approx(2e6)
    orb_rows = [dict(symbol="S", date=d, k=0, open=1, high=1, low=1, close=1,
                     volume=(20_000 if i >= 20 else 10_000)) for i, d in enumerate(days)]
    o = opening_ranges(pd.DataFrame(orb_rows), CFG, f[["symbol", "date", "vol_factor"]])
    assert o[o["date"] == days[21]]["rel_vol"].iloc[0] == pytest.approx(1.0)


def test_tick_rule_uses_tick_data_and_falls_back_to_worst():
    b = bars([(99.9, 100.3, 99.3, 100.2), (100.2, 101, 100.1, 101)])   # minute 5
    cfg = Config(entry_bar="tick")
    # ticks say the dip came BEFORE the breakout: extreme after cross 100.0 > stop 99.5
    ok = simulate_trade(b, +1, 100.0, 5.0, cfg, tick=(5, 100.0, 100.0))
    assert ok.reason == "eod"
    # ticks say it fell to 99.4 after the breakout: stopped
    st = simulate_trade(b, +1, 100.0, 5.0, cfg, tick=(5, 100.0, 99.4))
    assert st.reason == "stop"
    # no tick record: worst case
    assert simulate_trade(b, +1, 100.0, 5.0, cfg, tick=None).reason == "stop"


def test_entry_info():
    from orb.ticks import entry_info
    assert entry_info([99.0, 100.1, 99.8, 100.5], +1, 100.0) == (100.1, 99.8)
    assert entry_info([101, 99.9, 100.4], -1, 100.0) == (99.9, 100.4)
