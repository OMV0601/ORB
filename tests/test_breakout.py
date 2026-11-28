"""Offline tests on hand-made bars: each checks one rule from the video."""
import numpy as np
import pandas as pd
import pytest

from strat.breakout import (Config, add_indicators, signals, simulate,
                            trades_for_symbol, r_multiple, portfolio)

CFG = Config(slippage_bps=0)


def frame(rows):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df.index = pd.date_range("2024-01-02", periods=len(df), freq="D")
    return df


def flat_box(n=30, mid=100.0):
    # tight sideways range: highs 101, lows 99 -> TR 2, ATR 2, box 2 wide
    return [(mid, mid + 1, mid - 1, mid)] * n


def test_big_candle_breakout_signals_long():
    rows = flat_box() + [(100.5, 103.2, 100.4, 103.0)]       # body 2.5 >= 1 ATR
    s = signals(add_indicators(frame(rows), CFG), CFG)
    assert s == [(30, 1, 101.0)]


def test_box_too_wide_is_not_consolidation():
    # Steady uptrend: each bar moves ~1 (ATR ~1.5) but 20 bars span ~20 -> not a box.
    rows = [(80 + i, 81 + i, 79.5 + i, 80.8 + i) for i in range(30)]
    rows.append((110, 113, 109.9, 112.9))                       # big candle above the range
    d = add_indicators(frame(rows), CFG)
    assert d["box_hi"].iloc[-1] - d["box_lo"].iloc[-1] > 4 * d["atr"].iloc[-1]
    assert signals(d, CFG) == []


def test_small_breakout_then_two_medium_candles():
    rows = flat_box() + [(100.9, 101.4, 100.8, 101.3),         # small poke
                         (101.3, 102.6, 101.2, 102.5),         # medium green
                         (102.5, 103.8, 102.4, 103.7)]         # medium green
    s = signals(add_indicators(frame(rows), CFG), CFG)
    assert s == [(32, 1, 101.0)]


def test_small_breakout_then_red_candle_is_false_breakout():
    rows = flat_box() + [(100.9, 101.4, 100.8, 101.3),
                         (101.3, 101.4, 100.2, 100.4)]         # red, back inside
    assert signals(add_indicators(frame(rows), CFG), CFG) == []


def test_no_lookahead_in_box():
    # The breakout bar's own high must not raise the box it is breaking.
    d = add_indicators(frame(flat_box() + [(100.5, 103.2, 100.4, 103.0)]), CFG)
    assert d["box_hi"].iloc[-1] == 101.0


def _trade_frame(path):
    rows = flat_box() + [(100.5, 103.2, 100.4, 103.0)] + path
    return add_indicators(frame(rows), CFG)


def test_stop_loss_and_r():
    d = _trade_frame([(103.0, 103.1, 100.0, 100.2)])          # next bar dumps
    stop = 101.0 - 0.1 * d["atr"].iloc[30]
    t = simulate(d, 31, 1, stop, CFG)
    assert t.reason == "stop" and t.legs[-1][1] == pytest.approx(stop)
    assert r_multiple(t) == pytest.approx(-1.0)


def test_gap_through_stop_fills_at_open():
    d = _trade_frame([(103.0, 103.5, 102.8, 103.2), (99.0, 99.5, 98.5, 99.0)])
    stop = 101.0 - 0.1 * d["atr"].iloc[30]
    t = simulate(d, 31, 1, stop, CFG)
    assert t.legs[-1][1] == 99.0 and r_multiple(t) < -1.0


def test_tp1_then_breakeven():
    # entry 103, stop ~100.8 -> R ~2.2, TP1 ~109.6; then price returns to entry
    d = _trade_frame([(103.0, 103.5, 102.9, 103.4), (103.4, 110.5, 103.3, 110.0),
                      (110.0, 110.2, 102.5, 102.8)])
    stop = 101.0 - 0.1 * d["atr"].iloc[30]
    t = simulate(d, 31, 1, stop, CFG)
    assert t.reason == "breakeven"
    assert [round(f, 2) for _, _, f in t.legs] == [0.5, 0.5]
    assert t.legs[1][1] == pytest.approx(103.0)               # stop moved to entry
    assert r_multiple(t) == pytest.approx(1.5)                # half at 3R, half at 0


def test_same_bar_stop_and_tp_assumes_stop():
    d = _trade_frame([(103.0, 115.0, 99.0, 104.0)])
    stop = 101.0 - 0.1 * d["atr"].iloc[30]
    t = simulate(d, 31, 1, stop, CFG)
    assert t.reason == "stop"


def test_one_position_per_symbol_and_portfolio_cap():
    rows = flat_box() + [(100.5, 103.2, 100.4, 103.0)] + [(103, 103.5, 102.9, 103.2)] * 5
    df = frame(rows)
    ts = trades_for_symbol(df, CFG, "X")
    assert len(ts) == 1
    daily = portfolio({"X": df}, {"X": ts}, Config(slippage_bps=0, max_gross=0.5), capital=100_000)
    # risk $1,000 / R ~2.2 = ~455 sh x $103 = ~$47k < $50k cap: not scaled
    assert daily.sum() * 100_000 == pytest.approx(455 * 0.2, rel=0.05)
