"""RESEARCH ONLY -- 5-minute Opening Range Breakout on "Stocks in Play".

Replicates Zarattini, Barbon & Aziz (2024), "A Profitable Day Trading
Strategy For The U.S. Equity Market" (SSRN 4729284), then adds what the paper
left out: slippage, an out-of-sample period, and long-only / unlevered
variants. Pure functions, no network; data comes in as DataFrames.

Rules, copied from the paper and frozen before any result was seen:
  universe   open > $5, 14-day avg volume >= 1,000,000, 14-day ATR > $0.50
  rel. vol   opening-range volume / mean of the previous 14 days' OR volume
  pick       rel. vol >= 1.0, top 20 by rel. vol
  direction  OR candle green -> long only, red -> short only, doji -> skip
  entry      stop order at OR high (long) / OR low (short)
  stop loss  10% of ATR from the executed entry price
  exit       stop loss, else the close of the session
  sizing     1% of equity at risk per trade, total leverage capped (4x)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Config:
    or_minutes: int = 5            # opening-range length: 5 or 15
    top_n: int = 20
    min_rel_vol: float = 1.0
    min_price: float = 5.0
    min_avg_volume: float = 1_000_000
    min_atr: float = 0.50
    lookback: int = 14             # days for ATR, avg volume and rel. vol
    min_history: int = 10          # rel. vol needs at least this many prior ORs
    stop_atr_frac: float = 0.10
    risk_per_trade: float = 0.01
    max_leverage: float = 4.0
    allow_short: bool = True
    slippage_bps: float = 0.0      # per side, applied to every fill
    # The entry minute is ambiguous: its low (for a long) may have come BEFORE
    # price broke the level, i.e. before we were even in the trade.
    #   "worst": stopped if the entry minute's range touches the stop at all
    #   "close": stopped on the entry minute only if it CLOSES beyond the stop
    #   "tick":  look it up in tick data (ticks.py); falls back to "worst"
    #            when no tick record exists, so missing data can't flatter it
    # The truth is in between; ticks.py measures where.
    entry_bar: str = "worst"
    commission_per_share: float = 0.0   # Alpaca: 0. Paper assumed IBKR 0.0035
    # US regulatory fees on sells (SEC section 31 + FINRA TAF). Tiny, but real.
    sec_fee_rate: float = 27.80e-6
    taf_per_share: float = 0.000166
    taf_max: float = 8.30


# --------------------------------------------------------------------------
# Daily features: ATR, average volume, eligibility. All use PRIOR days only.
# --------------------------------------------------------------------------
def daily_features(daily: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """daily: symbol, date, open, high, low, close, volume (raw), optionally
    with split-adjusted a_open ... a_volume.

    ATR and average volume use only the `lookback` days BEFORE `date`, so
    nothing known only after the open leaks into the morning's decision.
    Today's open is allowed: it is known at 9:30.

    Splits: if adjusted columns are present, ATR/volume are computed on the
    adjusted series (one consistent unit across the window) and converted
    into the day's own raw units with that day's split factors:
        px_factor  = raw close / adjusted close   (1 unless a split is later)
        vol_factor = adjusted volume / raw volume
    vol_factor is returned so opening-range volume can be put in the same
    unit before computing relative volume.
    """
    d = daily.sort_values(["symbol", "date"]).copy()
    adj = all(c in d for c in ("a_high", "a_low", "a_close", "a_volume"))
    hi, lo, cl, vo = (("a_high", "a_low", "a_close", "a_volume") if adj
                      else ("high", "low", "close", "volume"))
    if adj:
        d["px_factor"] = (d["close"] / d["a_close"]).where(d["a_close"] > 0)
        d["vol_factor"] = (d["a_volume"] / d["volume"]).where(d["volume"] > 0)
    else:
        d["px_factor"] = 1.0
        d["vol_factor"] = 1.0
    g = d.groupby("symbol", sort=False)
    prev_close = g[cl].shift(1)
    d["tr"] = pd.concat([d[hi] - d[lo], (d[hi] - prev_close).abs(),
                         (d[lo] - prev_close).abs()], axis=1).max(axis=1)
    lb = cfg.lookback
    gg = d.groupby("symbol", sort=False)
    atr_adj = gg["tr"].transform(lambda s: s.shift(1).rolling(lb, min_periods=lb).mean())
    vol_adj = gg[vo].transform(lambda s: s.shift(1).rolling(lb, min_periods=lb).mean())
    d["atr"] = atr_adj * d["px_factor"]
    d["avg_volume"] = vol_adj / d["vol_factor"]
    d["eligible"] = ((d["open"] > cfg.min_price)
                     & (d["avg_volume"] >= cfg.min_avg_volume)
                     & (d["atr"] > cfg.min_atr)).fillna(False)
    return d[["symbol", "date", "open", "atr", "avg_volume", "eligible", "vol_factor"]]


# --------------------------------------------------------------------------
# Opening range + relative volume
# --------------------------------------------------------------------------
def opening_ranges(or_bars: pd.DataFrame, cfg: Config, factors: pd.DataFrame | None = None) -> pd.DataFrame:
    """or_bars: 5-minute bars from 9:30 ET with columns symbol, date, k
    (0 = 9:30-9:35, 1 = 9:35-9:40, 2 = 9:40-9:45), open, high, low, close,
    volume. Builds the cfg.or_minutes opening range from the first k bars.
    """
    n = cfg.or_minutes // 5
    b = or_bars[or_bars["k"] < n]
    full = b.groupby(["symbol", "date"])["k"].transform("count") == n
    b = b[full].sort_values(["symbol", "date", "k"])
    g = b.groupby(["symbol", "date"], sort=False)
    o = g.agg(or_open=("open", "first"), or_high=("high", "max"),
              or_low=("low", "min"), or_close=("close", "last"),
              or_volume=("volume", "sum")).reset_index()
    o = o.sort_values(["symbol", "date"])
    if factors is not None:
        # put every day's opening volume in the same (split-adjusted) unit
        o = o.merge(factors, on=["symbol", "date"], how="left")
        o["or_volume"] = o["or_volume"] * o["vol_factor"].fillna(1.0)
        o = o.drop(columns="vol_factor")
    prior = o.groupby("symbol", sort=False)["or_volume"].transform(
        lambda s: s.shift(1).rolling(cfg.lookback, min_periods=cfg.min_history).mean())
    o["rel_vol"] = o["or_volume"] / prior
    o["direction"] = np.sign(o["or_close"] - o["or_open"]).astype(int)
    return o


def select_candidates(feat: pd.DataFrame, ors: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The day's trade list: eligible, rel. vol >= threshold, top N, non-doji."""
    m = ors.merge(feat.drop(columns=["vol_factor"], errors="ignore"),
                  on=["symbol", "date"], how="inner")
    m = m[m["eligible"] & (m["rel_vol"] >= cfg.min_rel_vol) & (m["direction"] != 0)]
    m = m.sort_values(["date", "rel_vol"], ascending=[True, False])
    m = m.groupby("date", sort=False).head(cfg.top_n)
    if not cfg.allow_short:
        # Rank the full list first, then drop shorts: long-only trades exactly
        # the long half of the long/short book rather than a different list.
        m = m[m["direction"] > 0]
    return m.reset_index(drop=True)


# --------------------------------------------------------------------------
# One trade, simulated on 1-minute bars
# --------------------------------------------------------------------------
@dataclass
class Trade:
    symbol: str
    date: object
    direction: int
    entry: float = np.nan
    exit: float = np.nan
    stop: float = np.nan
    risk_ps: float = np.nan        # 1R per share
    reason: str = "no_trigger"     # no_trigger | stop | eod
    entry_minute: int = -1
    exit_minute: int = -1
    level: float = np.nan
    ambiguous: bool = False        # entry minute's range touched the stop


def simulate_trade(bars: pd.DataFrame, direction: int, level: float, atr: float,
                   cfg: Config, symbol="", date=None, tick=None) -> Trade:
    """bars: this symbol's 1-minute bars for the day AFTER the opening range,
    in time order, columns open/high/low/close and `minute` (minutes after
    9:30). Fills are pessimistic:

      * a stop-entry that the bar OPENS beyond fills at that open (a gap
        through the level), never at the better level price;
      * a stop-loss likewise fills at the bar open if price gapped past it;
      * on the entry bar, if the bar's range also reaches the stop, the stop
        is assumed hit (we can't see the order inside a minute -- assume the
        worse one);
      * every fill pays slippage_bps against us.
    """
    t = Trade(symbol, date, direction)
    if bars.empty or not np.isfinite(atr) or atr <= 0:
        return t
    slip = cfg.slippage_bps / 1e4
    risk = cfg.stop_atr_frac * atr
    o = bars["open"].to_numpy(); h = bars["high"].to_numpy()
    lo = bars["low"].to_numpy(); c = bars["close"].to_numpy()
    mins = bars["minute"].to_numpy()

    # ---- entry
    if direction > 0:
        hit = np.nonzero(h >= level)[0]
    else:
        hit = np.nonzero(lo <= level)[0]
    if hit.size == 0:
        return t
    i = int(hit[0])
    raw = max(level, o[i]) if direction > 0 else min(level, o[i])
    entry = raw * (1 + slip * direction)
    stop = entry - direction * risk
    t.entry, t.stop, t.risk_ps, t.entry_minute = entry, stop, risk, int(mins[i])
    t.level = level

    # ---- entry bar: was the stop hit after we got in?
    touched = (lo[i] <= stop) if direction > 0 else (h[i] >= stop)
    closed_past = (c[i] <= stop) if direction > 0 else (c[i] >= stop)
    t.ambiguous = bool(touched)
    if cfg.entry_bar == "tick":
        # tick = (entry_minute, first price through the level, extreme after it)
        if touched and (tick is None or tick[0] != int(mins[i])):
            stopped = True                                   # unknown -> worst case
        elif touched:
            stopped = (tick[2] <= stop) if direction > 0 else (tick[2] >= stop)
        else:
            stopped = False
    else:
        stopped = (cfg.entry_bar == "worst" and touched) or (cfg.entry_bar == "close" and closed_past)
    if stopped:
        t.exit = stop * (1 - slip * direction)
        t.reason, t.exit_minute = "stop", int(mins[i])
        return t
    # ---- subsequent bars
    for j in range(i + 1, len(o)):
        if direction > 0 and lo[j] <= stop:
            px = min(stop, o[j])
        elif direction < 0 and h[j] >= stop:
            px = max(stop, o[j])
        else:
            continue
        t.exit = px * (1 - slip * direction)
        t.reason, t.exit_minute = "stop", int(mins[j])
        return t
    t.exit = c[-1] * (1 - slip * direction)
    t.reason, t.exit_minute = "eod", int(mins[-1])
    return t


# --------------------------------------------------------------------------
# Portfolio
# --------------------------------------------------------------------------
@dataclass
class Result:
    daily: pd.Series                      # daily return, indexed by date
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)


def _fees(shares: int, exit_px: float, entry_px: float, direction: int, cfg: Config) -> float:
    comm = 2 * shares * cfg.commission_per_share
    sell_px = exit_px if direction > 0 else entry_px      # the leg that is a sale
    sec = cfg.sec_fee_rate * shares * sell_px
    taf = min(cfg.taf_per_share * shares, cfg.taf_max)
    return comm + sec + taf


def simulate_candidates(cands: pd.DataFrame, minute_bars, cfg: Config, tick_info=None) -> pd.DataFrame:
    """Outcome of every candidate trade, before any sizing.

    Trade outcomes don't depend on account size, so they are computed once
    and re-used by every sizing variant. minute_bars: mapping
    (symbol, date) -> DataFrame of the session's 1-minute bars with `minute`.
    Each row also carries how many names were on that day's list (n_all, and
    n_long for the long-only book) because the leverage cap is split across
    the list at 9:35, before anyone knows which orders will trigger.
    """
    rows = []
    if cands.empty:
        return pd.DataFrame()
    n_all = cands.groupby("date")["symbol"].transform("count")
    n_long = cands.assign(l=(cands["direction"] > 0).astype(int)).groupby("date")["l"].transform("sum")
    for r, na, nl in zip(cands.itertuples(index=False), n_all, n_long):
        bars = minute_bars.get((r.symbol, r.date))
        if bars is None:
            continue
        after = bars[bars["minute"] >= cfg.or_minutes]
        level = r.or_high if r.direction > 0 else r.or_low
        t = simulate_trade(after, int(r.direction), float(level), float(r.atr),
                           cfg, r.symbol, r.date,
                           tick=(tick_info or {}).get((r.symbol, r.date)))
        if t.reason == "no_trigger":
            continue
        rows.append(dict(date=r.date, symbol=r.symbol, direction=t.direction,
                         entry=t.entry, exit=t.exit, risk_ps=t.risk_ps,
                         reason=t.reason, entry_minute=t.entry_minute,
                         exit_minute=t.exit_minute, level=t.level, stop=t.stop,
                         ambiguous=t.ambiguous,
                         rel_vol=r.rel_vol, n_all=int(na), n_long=int(nl)))
    return pd.DataFrame(rows)


def portfolio(trades: pd.DataFrame, trading_days, cfg: Config,
              start_equity: float = 25_000.0) -> Result:
    """Size and compound the trades. trading_days: every session in the
    window -- days with no trade count as 0% so idle days aren't skipped."""
    equity = start_equity
    rets, out = {}, []
    if not trades.empty and not cfg.allow_short:
        trades = trades[trades["direction"] > 0]
    by_day = {d: g for d, g in trades.groupby("date", sort=True)} if not trades.empty else {}
    for d in trading_days:
        day = by_day.get(d)
        pnl = 0.0
        if day is not None:
            n = day["n_all"].iloc[0] if cfg.allow_short else day["n_long"].iloc[0]
            per_pos_notional = cfg.max_leverage * equity / max(int(n), 1)
            for t in day.itertuples(index=False):
                shares = int(min(cfg.risk_per_trade * equity / t.risk_ps,
                                 per_pos_notional / t.entry))
                if shares <= 0:
                    continue
                gross = shares * (t.exit - t.entry) * t.direction
                net = gross - _fees(shares, t.exit, t.entry, t.direction, cfg)
                pnl += net
                out.append(dict(date=d, symbol=t.symbol, direction=t.direction,
                                shares=shares, pnl=net, reason=t.reason,
                                r_mult=(t.exit - t.entry) * t.direction / t.risk_ps))
        rets[d] = pnl / equity
        equity += pnl
        if equity <= 0:
            break
    return Result(pd.Series(rets, dtype=float).sort_index(), pd.DataFrame(out))


def run_portfolio(cands, minute_bars, trading_days, cfg: Config,
                  start_equity: float = 25_000.0) -> Result:
    """Convenience: simulate then size, in one call."""
    return portfolio(simulate_candidates(cands, minute_bars, cfg),
                     trading_days, cfg, start_equity)


# --------------------------------------------------------------------------
# Stats
# --------------------------------------------------------------------------
def stats(daily: pd.Series, bench: pd.Series | None = None) -> dict:
    daily = daily.dropna()
    if daily.empty:
        return {}
    nav = (1 + daily).cumprod()
    years = len(daily) / 252
    out = {
        "total_return": nav.iloc[-1] - 1,
        "cagr": nav.iloc[-1] ** (1 / years) - 1 if years > 0 and nav.iloc[-1] > 0 else np.nan,
        "vol": daily.std() * np.sqrt(252),
        "sharpe": daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else np.nan,
        "max_drawdown": (1 - nav / nav.cummax()).max(),
        "worst_day": daily.min(),
        "days": len(daily),
    }
    if bench is not None:
        j = pd.concat([daily, bench], axis=1, join="inner").dropna()
        if len(j) > 20:
            x, y = j.iloc[:, 1].to_numpy(), j.iloc[:, 0].to_numpy()
            beta = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
            out["beta"] = beta
            out["alpha_ann"] = (y.mean() - beta * x.mean()) * 252
    return out


def trade_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0}
    return {
        "trades": len(trades),
        "trades_per_day": len(trades) / trades["date"].nunique(),
        "win_rate": float((trades["pnl"] > 0).mean()),
        "avg_r": float(trades["r_mult"].mean()),
        "stopped_pct": float((trades["reason"] == "stop").mean()),
        "long_share": float((trades["direction"] > 0).mean()),
    }
