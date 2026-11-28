"""RESEARCH ONLY. Read-only probe of Alpaca's market-data API. Places no orders.

Question: on this account's (free) data plan, which minute-bar data can we get?
  - SIP (all exchanges) for OLD dates?   <- what the ORB backtest needs
  - SIP for recent dates?                <- expected 403 on free plan
  - IEX (one exchange) for old dates?    <- fallback
Only ever calls data.alpaca.markets. Never a trading host.
"""
import json, os, urllib.error, urllib.parse, urllib.request

BARS = "https://data.alpaca.markets/v2/stocks/bars"
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY_ID"],
     "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET_KEY"]}

def get(q):
    url = BARS + "?" + urllib.parse.urlencode(q)
    try:
        js = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=60).read())
        return 200, js
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:200]

cases = {
    "sip_old_1min_2016": dict(symbols="AAPL", timeframe="1Min", start="2016-01-05T14:30:00Z", end="2016-01-05T14:40:00Z", feed="sip"),
    "sip_old_1min_2024": dict(symbols="AAPL", timeframe="1Min", start="2024-01-03T14:30:00Z", end="2024-01-03T14:40:00Z", feed="sip"),
    "sip_old_5min_multi": dict(symbols="AAPL,MSFT,NVDA,TSLA,AMD", timeframe="5Min", start="2024-01-03T14:30:00Z", end="2024-01-03T14:35:00Z", feed="sip"),
    "sip_recent_1min": dict(symbols="AAPL", timeframe="1Min", start="2026-11-25T14:30:00Z", end="2026-11-25T14:40:00Z", feed="sip"),
    "iex_old_1min_2024": dict(symbols="AAPL", timeframe="1Min", start="2024-01-03T14:30:00Z", end="2024-01-03T14:40:00Z", feed="iex"),
    "sip_daily_2016": dict(symbols="AAPL", timeframe="1Day", start="2016-01-04", end="2016-01-08", feed="sip"),
}
for name, q in cases.items():
    q = {**q, "limit": "10000"}
    code, body = get(q)
    if code == 200:
        bars = body.get("bars") or {}
        summary = {s: (len(b), b[0] if b else None) for s, b in bars.items()}
        print(f"{name}: HTTP 200  {json.dumps(summary)[:400]}")
    else:
        print(f"{name}: HTTP {code}  {body}")
