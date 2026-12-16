"""Mid-session quotes for every contract being followed. Read-only.

The end-of-day follow-up prices contracts after the close, when option spreads are at their
widest, which makes trading costs look worse than they are. This job records one quote per
contract while the market is open, so the analysis can compare the two.

    python -m optionsbot intraday           # does nothing if the market is closed
    python -m optionsbot intraday --force
"""
from datetime import date
from typing import Optional

from .contracts import get_snapshots
from .followup import _g, _pos, tracking_list
from .logbook import Logbook, num


def market_is_open(clients) -> Optional[bool]:
    try:
        return bool(getattr(clients.trading.get_clock(), "is_open", False))
    except Exception as e:
        print(f"WARNING: could not read the market clock ({type(e).__name__}: {e})")
        return None


def quote_row(t: dict, snap, today: date) -> dict:
    q = _g(snap, "latest_quote")
    bid, ask = num(_g(q, "bid_price")), num(_g(q, "ask_price"))
    mid = round((bid + ask) / 2, 4) if _pos(bid) and _pos(ask) and ask >= bid else None
    ts = _g(q, "timestamp")
    return {
        "date": today.isoformat(), "contract": t["contract"], "symbol": t["symbol"], "side": t["side"],
        "role": t["role"], "dte": (t["expiry"] - today).days, "entry_spot": t["entry_spot"],
        "bid": bid, "ask": ask, "mid": mid,
        "spread_pct": round((ask - bid) / mid, 4) if mid else None,
        "bid_size": num(_g(q, "bid_size")), "ask_size": num(_g(q, "ask_size")),
        "iv": num(_g(snap, "implied_volatility")), "delta": num(_g(_g(snap, "greeks"), "delta")),
        "quote_ts": ts.isoformat() if hasattr(ts, "isoformat") else (str(ts) if ts else None),
    }


def run_intraday(clients, log: Logbook, today: date, force: bool = False) -> dict:
    stats = {"tracked": 0, "quoted": 0}
    if not force and market_is_open(clients) is False:
        print("Market is closed: no intraday quotes taken. (Use --force to run anyway.)")
        return stats
    todo = tracking_list(log.path, today)
    todo = todo[todo["expiry"] > today] if not todo.empty else todo
    stats["tracked"] = len(todo)
    if todo.empty:
        print("Intraday: nothing being followed yet")
        return stats
    try:
        snaps = get_snapshots(clients, list(todo["contract"]))
    except Exception as e:
        print(f"WARNING: could not fetch option quotes: {type(e).__name__}: {e}")
        return stats
    rows = [quote_row(t, snaps.get(t["contract"]), today) for t in todo.to_dict("records")]
    log.upsert_many("intraday_quotes", rows)
    stats["quoted"] = sum(1 for r in rows if r["mid"])
    print(f"Intraday: {stats['quoted']} of {stats['tracked']} contracts quoted")
    return stats
