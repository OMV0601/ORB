"""RESEARCH ONLY -- the "consolidation breakout + momentum candle" strategy
from the YouTube video, turned into exact rules so it can be tested.

The video's words are vague ("big fat candle", "consolidation"). Every vague
word below became a number, chosen BEFORE seeing any data and never tuned
afterwards. Where the video can't be coded exactly, the gap is written down.

  consolidation   the last N=20 bars span at most K=4 ATRs (high-low box)
                  [gap: the video also uses sloping trendlines; this only
                   uses the horizontal box]
  breakout        a bar CLOSES beyond the box (above top / below bottom)
  momentum, (a)   that bar's body >= 1.0 ATR and body >= 60% of its range
  momentum, (b)   or: after a small breakout bar, 2 more same-colour bars,
                  each with body >= 0.5 ATR, still closing beyond the box,
                  within 3 bars. An opposite-colour bar or a close back
                  inside the box cancels it (the video's "false breakout").
  entry           the NEXT bar's open (you can't trade at the close you
                  only learn about once it has happened)
  stop            the broken level minus 0.1 ATR ("slightly below")
  TP1             +3R: close half, move the stop to the entry price
  TP2             after TP1, close the rest when the 8 EMA crosses back
                  over the 14 EMA (exit at the next bar's open)
  ATR             previous 14 bars, simple average of true range
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Config:
    box_bars: int = 20
    box_max_atr: float = 4.0
    atr_len: int = 14
    big_body_atr: float = 1.0
    big_body_frac: float = 0.6
    med_body_atr: float = 0.5
    confirm_bars: int = 2
    max_wait: int = 3
    stop_buf_atr: float = 0.1
    tp1_r: float = 3.0
    tp1_frac: float = 0.5
    ema_fast: int = 8
    ema_slow: int = 14
    allow_short: bool = True
    slippage_bps: float = 5.0
    risk_per_trade: float = 0.01      # of starting capital (no compounding)
    max_gross: float = 1.0            # total exposure cap, x capital


def add_indicators(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """df: one symbol, time-ordered, columns open/high/low/close."""
    d = df.copy()
    pc = d["close"].shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(),
                    (d["low"] - pc).abs()], axis=1).max(axis=1)
    # ATR of the PREVIOUS bars: a huge breakout candle must not shrink its
    # own "is it big?" test by inflating the average it is compared with.
    d["atr"] = tr.shift(1).rolling(cfg.atr_len, min_periods=cfg.atr_len).mean()
    # Box from the PREVIOUS N bars: the breakout bar must not define its own box.
    d["box_hi"] = d["high"].shift(1).rolling(cfg.box_bars, min_periods=cfg.box_bars).max()
    d["box_lo"] = d["low"].shift(1).rolling(cfg.box_bars, min_periods=cfg.box_bars).min()
    d["ema_f"] = d["close"].ewm(span=cfg.ema_fast, adjust=False).mean()
    d["ema_s"] = d["close"].ewm(span=cfg.ema_slow, adjust=False).mean()
    return d


def signals(d: pd.DataFrame, cfg: Config) -> list[tuple[int, int, float]]:
    """Scan bar by bar. Returns (bar index of the confirming close,
    direction, broken level). Only uses data up to and including that bar."""
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr, hi, lo = d["atr"].to_numpy(), d["box_hi"].to_numpy(), d["box_lo"].to_numpy()
    out = []
    pending = None          # (direction, level, bars_waited, confirmations)
    for i in range(len(c)):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        body = abs(c[i] - o[i])
        rng = h[i] - l[i]
        colour = int(np.sign(c[i] - o[i]))

        if pending is not None:
            dr, lvl, waited, conf = pending
            waited += 1
            inside = c[i] <= lvl if dr > 0 else c[i] >= lvl
            if colour != dr or inside:
                pending = None                       # false breakout: cancel
            else:
                if body >= cfg.med_body_atr * a:
                    conf += 1
                if conf >= cfg.confirm_bars:
                    out.append((i, dr, lvl)); pending = None
                elif waited >= cfg.max_wait:
                    pending = None
                else:
                    pending = (dr, lvl, waited, conf)
            continue

        if not (np.isfinite(hi[i]) and np.isfinite(lo[i])):
            continue
        if hi[i] - lo[i] > cfg.box_max_atr * a:
            continue                                  # not a consolidation
        for dr, lvl in ((1, hi[i]), (-1, lo[i])):
            if dr < 0 and not cfg.allow_short:
                continue
            if (dr > 0 and c[i] > lvl) or (dr < 0 and c[i] < lvl):
                big = (colour == dr and body >= cfg.big_body_atr * a
                       and rng > 0 and body / rng >= cfg.big_body_frac)
                if big:
                    out.append((i, dr, lvl))
                elif colour == dr:
                    pending = (dr, lvl, 0, 0)
                break
    return out


@dataclass
class Trade:
    symbol: str
    direction: int
    entry_i: int
    entry: float
    stop0: float
    risk: float          # 1R per share
    legs: list           # [(bar index, price, fraction of position)]
    reason: str


def simulate(d: pd.DataFrame, entry_i: int, direction: int, stop: float,
             cfg: Config, symbol="") -> Trade | None:
    """Manage one trade from its entry bar. Pessimistic fills:
    gaps through a stop fill at the open; if one bar touches both the stop and
    TP1, the stop is assumed to come first; every fill pays slippage."""
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    ef, es = d["ema_f"].to_numpy(), d["ema_s"].to_numpy()
    slip = cfg.slippage_bps / 1e4
    n = len(o)
    if entry_i >= n:
        return None
    entry = o[entry_i] * (1 + slip * direction)
    risk = (entry - stop) * direction
    if risk <= 0:
        return None                       # opened beyond the stop: no trade
    tp1 = entry + direction * cfg.tp1_r * risk
    legs, left, cur_stop, tp1_done = [], 1.0, stop, False
    exit_next = False

    def fill(px):                          # price after slippage, closing side
        return px * (1 - slip * direction)

    for j in range(entry_i, n):
        if exit_next:
            legs.append((j, fill(o[j]), left)); return Trade(symbol, direction, entry_i, entry, stop, risk, legs, "ema")
        stop_hit = l[j] <= cur_stop if direction > 0 else h[j] >= cur_stop
        tp_hit = (not tp1_done) and (h[j] >= tp1 if direction > 0 else l[j] <= tp1)
        if stop_hit:
            gap = (o[j] < cur_stop) if direction > 0 else (o[j] > cur_stop)
            px = o[j] if (gap and j > entry_i) else cur_stop
            legs.append((j, fill(px), left))
            return Trade(symbol, direction, entry_i, entry, stop, risk, legs,
                         "breakeven" if tp1_done else "stop")
        if tp_hit:
            gap = (o[j] > tp1) if direction > 0 else (o[j] < tp1)
            px = o[j] if (gap and j > entry_i) else tp1
            legs.append((j, fill(px), cfg.tp1_frac))
            left -= cfg.tp1_frac
            tp1_done, cur_stop = True, entry
        if tp1_done:
            crossed = ef[j] < es[j] if direction > 0 else ef[j] > es[j]
            if crossed:
                exit_next = True
    legs.append((n - 1, fill(c[n - 1]), left))
    return Trade(symbol, direction, entry_i, entry, stop, risk, legs, "open_at_end")


def trades_for_symbol(df: pd.DataFrame, cfg: Config, symbol="") -> list[Trade]:
    """One position per symbol at a time: a new signal is ignored while a
    trade is open."""
    d = add_indicators(df, cfg)
    a = d["atr"].to_numpy()
    out, busy_until = [], -1
    for i, dr, lvl in signals(d, cfg):
        if i <= busy_until:
            continue
        stop = lvl - dr * cfg.stop_buf_atr * a[i]
        t = simulate(d, i + 1, dr, stop, cfg, symbol)
        if t is None:
            continue
        out.append(t)
        busy_until = t.legs[-1][0]
    return out


def r_multiple(t: Trade) -> float:
    return sum(frac * (px - t.entry) * t.direction for _, px, frac in t.legs) / t.risk


# --------------------------------------------------------------------------
# Portfolio: mark-to-market every bar, fixed risk per trade, exposure cap.
# --------------------------------------------------------------------------
def portfolio(data: dict, trades: dict, cfg: Config, capital: float = 100_000.0) -> pd.Series:
    """data: {symbol: df with a DatetimeIndex}; trades: {symbol: [Trade]}.
    Returns daily P&L as a fraction of starting capital (no compounding, so
    early luck doesn't inflate later position sizes). Trades are taken in
    time order; if a new trade would push gross exposure past max_gross x
    capital, it is scaled down to fit."""
    events = []
    for s, ts in trades.items():
        for t in ts:
            events.append((data[s].index[t.entry_i], s, t))
    events.sort(key=lambda e: e[0])
    risk_dollars = cfg.risk_per_trade * capital
    pnl = {}
    open_pos = []      # (end_time, notional)
    for when, s, t in events:
        open_pos = [p for p in open_pos if p[0] > when]
        used = sum(p[1] for p in open_pos)
        shares = risk_dollars / t.risk
        room = max(cfg.max_gross * capital - used, 0.0)
        shares = min(shares, room / t.entry)
        if shares <= 0:
            continue
        idx = data[s].index
        close = data[s]["close"].to_numpy()
        end_i = t.legs[-1][0]
        open_pos.append((idx[end_i], shares * t.entry))
        held, prev = 1.0, t.entry
        legs = {}
        for j, px, frac in t.legs:
            legs.setdefault(j, []).append((px, frac))
        for j in range(t.entry_i, end_i + 1):
            bar_pnl = 0.0
            for px, frac in legs.get(j, []):
                bar_pnl += shares * frac * (px - prev) * t.direction
                held -= frac
            bar_pnl += shares * held * (close[j] - prev) * t.direction if held > 1e-9 else 0.0
            prev = close[j]
            day = idx[j].normalize()
            pnl[day] = pnl.get(day, 0.0) + bar_pnl
    s = pd.Series(pnl, dtype=float).sort_index()
    return s / capital


def stats(daily: pd.Series, days: pd.DatetimeIndex) -> dict:
    r = daily.reindex(days, fill_value=0.0)
    if r.empty or r.std() == 0:
        return {}
    curve = r.cumsum()
    return {"ann_return": r.mean() * 252,
            "sharpe": r.mean() / r.std() * np.sqrt(252),
            "max_drawdown": float((curve.cummax() - curve).max()),
            "days": len(r)}
