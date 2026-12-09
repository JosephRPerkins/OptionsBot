"""Earnings dates, from Finnhub's free earnings calendar. Optional.

Options lose a lot of value straight after earnings (implied volatility drops), and stocks
gap on them, so knowing when earnings fall matters for any options analysis. Alpaca doesn't
supply earnings dates. Set FINNHUB_API_KEY (free at finnhub.io) to switch this on; without it
this step is skipped and nothing else changes. The key is never printed or logged.
"""
import json
import os
import sqlite3
import urllib.parse
import urllib.request
from datetime import date, timedelta
from typing import Callable, Dict, List, Optional

from .config import RESEARCH, ResearchSettings
from .logbook import Logbook, ensure_schema, now_iso, num

URL = "https://finnhub.io/api/v1/calendar/earnings"


def _get(url: str, timeout: int = 20) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def fetch_earnings(token: str, start: date, end: date, get: Callable[[str], dict] = _get,
                   chunk_days: int = 7) -> List[dict]:
    """Earnings between start and end, fetched a week at a time (keeps each reply small)."""
    out, d = [], start
    while d <= end:
        stop = min(end, d + timedelta(days=chunk_days - 1))
        q = urllib.parse.urlencode({"from": d.isoformat(), "to": stop.isoformat(), "token": token})
        out += (get(f"{URL}?{q}") or {}).get("earningsCalendar") or []
        d = stop + timedelta(days=1)
    return out


def earnings_row(e: dict) -> Optional[dict]:
    if not e.get("symbol") or not e.get("date"):
        return None
    return {"symbol": e["symbol"], "date": e["date"], "hour": e.get("hour") or None,
            "eps_estimate": num(e.get("epsEstimate")), "eps_actual": num(e.get("epsActual")),
            "revenue_estimate": num(e.get("revenueEstimate")), "revenue_actual": num(e.get("revenueActual")),
            "quarter": e.get("quarter"), "year": e.get("year"), "fetched_at": now_iso()}


def sync_earnings(log: Logbook, today: date, rs: ResearchSettings = RESEARCH,
                  token: Optional[str] = None, get: Callable[[str], dict] = _get) -> Optional[dict]:
    token = (token if token is not None else os.environ.get("FINNHUB_API_KEY", "")).strip()
    if not token:
        print("Earnings: skipped (set FINNHUB_API_KEY to collect earnings dates)")
        return None
    try:
        raw = fetch_earnings(token, today - timedelta(days=rs.earnings_days_back),
                             today + timedelta(days=rs.earnings_days_ahead), get)
    except Exception as e:
        print(f"WARNING: could not fetch earnings: {str(e).replace(token, '***')}")
        return {"rows": 0, "error": True}
    rows = list({(r["symbol"], r["date"]): r for r in (earnings_row(e) for e in raw) if r}.values())
    n = log.upsert_many("earnings", rows)
    print(f"Earnings: {n} dates stored")
    return {"rows": n}


def next_earnings(db_path: str, today: date) -> Dict[str, str]:
    """{symbol: next earnings date on or after today} from what has been stored."""
    conn = sqlite3.connect(db_path)
    try:
        ensure_schema(conn)
        return dict(conn.execute("SELECT symbol, MIN(date) FROM earnings WHERE date >= ? GROUP BY symbol",
                                 (today.isoformat(),)).fetchall())
    finally:
        conn.close()
