"""RESEARCH ONLY. Read-only Alpaca market-data fetcher for the ORB study.

Calls data.alpaca.markets for bars, plus one read-only GET of the asset list
on the paper trading host (same call coverage_probe.py makes). Never submits,
cancels or modifies anything.

Every stage writes monthly parquet files and skips months already on disk, so
a timed-out job resumes where it stopped (the workflow caches data/orb).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
BARS = "https://data.alpaca.markets/v2/stocks/bars"
ASSETS = "https://paper-api.alpaca.markets/v2/assets"
FEED = os.environ.get("ORB_FEED", "sip")
PAUSE = float(os.environ.get("ORB_PAUSE", "0.32"))   # free plan: 200 req/min


def _headers():
    k, s = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    if not (k and s):
        raise SystemExit("ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY are empty -- "
                         "check the repository's Actions secrets.")
    return {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}


_last = [0.0]


def get(url: str, tries: int = 6):
    for attempt in range(tries):
        wait = PAUSE - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers=_headers())
            return json.loads(urllib.request.urlopen(req, timeout=90).read())
        except urllib.error.HTTPError as e:
            body = e.read().decode()[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < tries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise


def bars(symbols, timeframe, start, end, adjustment="raw"):
    """All bars for `symbols` between start and end (RFC-3339), paginated.
    Drops symbols Alpaca rejects as invalid instead of losing the chunk."""
    symbols = list(symbols)
    out = {}
    page = None
    while symbols:
        q = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": start,
             "end": end, "limit": "10000", "adjustment": adjustment, "feed": FEED}
        if page:
            q["page_token"] = page
        try:
            js = get(BARS + "?" + urllib.parse.urlencode(q))
        except RuntimeError as e:
            msg = str(e)
            if "invalid symbol" in msg:
                bad = msg.split("invalid symbol:")[-1].split('"')[0].strip()
                if bad in symbols:
                    symbols.remove(bad)
                    page = None
                    out = {}
                    continue
            raise
        for s, b in (js.get("bars") or {}).items():
            out.setdefault(s, []).extend(b)
        page = js.get("next_page_token")
        if not page:
            break
    rows = [dict(symbol=s, t=x["t"], open=x["o"], high=x["h"], low=x["l"],
                 close=x["c"], volume=x["v"]) for s, bl in out.items() for x in bl]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(ET)
    return df


def _chunks(xs, n):
    xs = list(xs)
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _et(d: date, hh: int, mm: int, ss: int = 0) -> str:
    return datetime.combine(d, dtime(hh, mm, ss), ET).isoformat()


# --------------------------------------------------------------------------
# Stage 1: universe + daily bars
# --------------------------------------------------------------------------
def universe(cache: Path) -> list[str]:
    f = cache / "assets.parquet"
    if not f.exists():
        rows = []
        for status in ("active", "inactive"):     # inactive = delisted: no survivorship bias
            for a in get(f"{ASSETS}?status={status}&asset_class=us_equity"):
                rows.append(dict(symbol=a["symbol"], status=status,
                                 exchange=a.get("exchange")))
        pd.DataFrame(rows).drop_duplicates("symbol").to_parquet(f)
    a = pd.read_parquet(f)
    a = a[a["exchange"].isin(["NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"])]
    return sorted(s for s in a["symbol"] if s.replace(".", "").isalpha())


def daily(symbols, start: str, end: str, cache: Path) -> pd.DataFrame:
    """Raw daily bars plus split-adjusted copies (a_open ... a_volume).

    Why both: the strategy trades raw intraday prices, but a 14-day ATR or
    average volume that spans a split mixes two units (a 10:1 split makes
    volume look 10x higher overnight). The adjusted copy lets the features
    be computed in one consistent unit, then converted to that day's units.
    """
    f = cache / "daily2.parquet"
    if f.exists():
        return pd.read_parquet(f)
    out = []
    for adj in ("raw", "split"):
        parts = []
        syms = list(symbols)
        for i, ch in enumerate(_chunks(syms, 100)):
            df = bars(ch, "1Day", start, end, adjustment=adj)
            if not df.empty:
                df["date"] = df["t"].dt.tz_localize(None).dt.normalize()
                parts.append(df.drop(columns="t"))
            if i % 20 == 0:
                print(f"  daily ({adj}): {min((i + 1) * 100, len(syms))}/{len(syms)} symbols", flush=True)
        d = pd.concat(parts, ignore_index=True)
        if adj == "split":
            d = d.rename(columns={c: "a_" + c for c in ("open", "high", "low", "close", "volume")})
        out.append(d)
    merged = out[0].merge(out[1], on=["symbol", "date"], how="left")
    merged.to_parquet(f)
    return merged


# --------------------------------------------------------------------------
# Stage 2: opening 5-minute bars (9:30-9:45) for each day's candidate pool
# --------------------------------------------------------------------------
def opening_bars(pool: dict, cache: Path) -> pd.DataFrame:
    """pool: {date: [symbols]}. Fetches the three 5-minute bars 9:30-9:45 ET,
    enough for both the 5- and 15-minute opening range. Saved per month."""
    out_dir = cache / "or"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_month = {}
    for d in sorted(pool):
        by_month.setdefault(pd.Timestamp(d).strftime("%Y-%m"), []).append(d)
    for m, days in by_month.items():
        f = out_dir / f"{m}.parquet"
        if f.exists():
            continue
        parts = []
        for d in days:
            dd = pd.Timestamp(d).date()
            for ch in _chunks(pool[d], 400):
                df = bars(ch, "5Min", _et(dd, 9, 30), _et(dd, 9, 44, 59))
                if df.empty:
                    continue
                df = df[df["t"].dt.date == dd]
                mins = (df["t"].dt.hour * 60 + df["t"].dt.minute) - 570
                df = df.assign(k=(mins // 5).astype(int), date=pd.Timestamp(dd))
                parts.append(df[df["k"].between(0, 2)].drop(columns="t"))
        pd.concat(parts, ignore_index=True).to_parquet(f) if parts else pd.DataFrame().to_parquet(f)
        print(f"  opening bars: {m} done", flush=True)
    return pd.concat([pd.read_parquet(p) for p in sorted(out_dir.glob("*.parquet"))],
                     ignore_index=True)


# --------------------------------------------------------------------------
# Stage 3: full-session 1-minute bars for the selected names only
# --------------------------------------------------------------------------
def session_bars(picks: dict, cache: Path, months=None):
    """picks: {date: [symbols]}. Saves one parquet per month. Returns nothing;
    load_month() reads them back one month at a time to bound memory."""
    out_dir = cache / "min"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_month = {}
    for d in sorted(picks):
        by_month.setdefault(pd.Timestamp(d).strftime("%Y-%m"), []).append(d)
    for m, days in by_month.items():
        if months and m not in months:
            continue
        f = out_dir / f"{m}.parquet"
        if f.exists():
            continue
        parts = []
        for d in days:
            dd = pd.Timestamp(d).date()
            df = bars(picks[d], "1Min", _et(dd, 9, 30), _et(dd, 15, 59, 59))
            if df.empty:
                continue
            df = df[df["t"].dt.date == dd]
            df = df.assign(minute=(df["t"].dt.hour * 60 + df["t"].dt.minute) - 570,
                           date=pd.Timestamp(dd))
            parts.append(df.drop(columns="t"))
        pd.concat(parts, ignore_index=True).to_parquet(f) if parts else pd.DataFrame().to_parquet(f)
        print(f"  session bars: {m} done", flush=True)


def load_month(cache: Path, m: str) -> dict:
    f = cache / "min" / f"{m}.parquet"
    if not f.exists():
        return {}
    df = pd.read_parquet(f)
    if df.empty:
        return {}
    df = df.sort_values(["symbol", "date", "minute"])
    return {k: g.reset_index(drop=True) for k, g in df.groupby(["symbol", "date"], sort=False)}
