"""What actually happened to orders: fills, fees, expiries, and realised profit per trade.

Read-only. Each day it re-reads the last couple of weeks of orders and account activity from
Alpaca (so late fills and cancels are caught), stores them, then rebuilds closed_trades from
scratch: every option bought, matched first-in-first-out against what closed it (a sell, an
expiry, or an exercise), with entry and exit prices, slippage against the limit price, fees and P&L.
"""
import sqlite3
from collections import defaultdict, deque
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Dict, List, Optional

import pandas as pd

from .config import RESEARCH, ResearchSettings
from .exits import expiry_of
from .logbook import Logbook, ensure_schema, now_iso, num, raw_json, to_dict
from .risk import CONTRACT_MULTIPLIER, underlying_of

FEE_TYPES = ("FEE", "CFEE", "PTC")
CLOSE_TYPES = ("OPEXP", "OPEXC", "OPASN")


def _v(x):
    return str(getattr(x, "value", x)) if x is not None else None


def _ts(x) -> Optional[str]:
    if x is None:
        return None
    return x.isoformat() if hasattr(x, "isoformat") else str(x)


def order_row(o) -> dict:
    sym = getattr(o, "symbol", None)
    return {
        "order_id": str(getattr(o, "id", "")), "client_order_id": getattr(o, "client_order_id", None),
        "symbol": sym, "underlying": underlying_of(sym or "") or sym,
        "asset_class": _v(getattr(o, "asset_class", None)), "side": _v(getattr(o, "side", None)),
        "order_type": _v(getattr(o, "order_type", None) or getattr(o, "type", None)),
        "time_in_force": _v(getattr(o, "time_in_force", None)),
        "qty": num(getattr(o, "qty", None)), "filled_qty": num(getattr(o, "filled_qty", None)),
        "limit_price": num(getattr(o, "limit_price", None)),
        "filled_avg_price": num(getattr(o, "filled_avg_price", None)),
        "status": _v(getattr(o, "status", None)),
        **{k: _ts(getattr(o, k, None)) for k in ("created_at", "submitted_at", "filled_at", "canceled_at",
                                                  "expired_at", "failed_at", "updated_at")},
        "position_intent": _v(getattr(o, "position_intent", None)), "raw_json": raw_json(o),
    }


def activity_row(a: dict) -> dict:
    return {
        "activity_id": a.get("id"), "activity_type": a.get("activity_type"),
        "activity_date": a.get("date") or (a.get("transaction_time") or "")[:10] or None,
        "transaction_time": a.get("transaction_time"), "symbol": a.get("symbol"), "side": a.get("side"),
        "qty": num(a.get("qty")), "price": num(a.get("price")), "net_amount": num(a.get("net_amount")),
        "order_id": a.get("order_id"), "description": a.get("description"), "raw_json": raw_json(a),
    }


def fetch_orders(clients, since: datetime, max_pages: int = 20) -> list:
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest
    out, after = [], since
    for _ in range(max_pages):
        page = list(clients.trading.get_orders(GetOrdersRequest(
            status=QueryOrderStatus.ALL, after=after, direction="asc", limit=500)) or [])
        out += page
        if len(page) < 500:
            break
        after = max(getattr(o, "submitted_at", None) or getattr(o, "created_at") for o in page)
    return out


def fetch_activities(clients, since: date, max_pages: int = 50) -> List[dict]:
    """Alpaca's account activity feed (alpaca-py has no wrapper for it, so the REST path is used)."""
    out, token = [], None
    for _ in range(max_pages):
        params = {"after": since.isoformat(), "direction": "asc", "page_size": 100}
        if token:
            params["page_token"] = token
        page = clients.trading.get("/account/activities", params) or []
        page = [to_dict(a) or {} for a in page]
        out += page
        if len(page) < 100:
            break
        token = page[-1].get("id")
    return out


def _read(db_path: str, sql: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        ensure_schema(conn)
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()


def _close_on(db_path: str, symbol: str, day: str) -> Optional[float]:
    conn = sqlite3.connect(db_path)
    try:
        r = conn.execute("SELECT close FROM underlying_bars WHERE symbol = ? AND date <= ? "
                         "ORDER BY date DESC LIMIT 1", (symbol, day)).fetchone()
        return r[0] if r else None
    finally:
        conn.close()


def build_closed_trades(orders: pd.DataFrame, activities: pd.DataFrame,
                        close_lookup=None) -> List[dict]:
    """FIFO round trips for option contracts. Open lots come back with exit_kind 'open'."""
    events = []
    if not orders.empty:
        o = orders[orders["symbol"].map(lambda x: underlying_of(str(x)) is not None)
                   & (orders["filled_qty"].fillna(0) > 0)]
        for r in o.to_dict("records"):
            events.append({"t": r["filled_at"] or r["updated_at"] or r["submitted_at"], "contract": r["symbol"],
                           "kind": "buy" if r["side"] == "buy" else "sell", "qty": float(r["filled_qty"]),
                           "price": r["filled_avg_price"], "limit": r["limit_price"], "order_id": r["order_id"]})
    if not activities.empty:
        for r in activities[activities["activity_type"].isin(CLOSE_TYPES)].to_dict("records"):
            if not r["symbol"] or underlying_of(str(r["symbol"])) is None:
                continue
            events.append({"t": r["transaction_time"] or r["activity_date"], "contract": r["symbol"],
                           "kind": r["activity_type"], "qty": abs(r["qty"] or 0), "price": None,
                           "limit": None, "order_id": None, "day": r["activity_date"]})
    fees: Dict[str, float] = defaultdict(float)
    if not activities.empty:
        for r in activities[activities["activity_type"].isin(FEE_TYPES)].to_dict("records"):
            if r["symbol"]:
                fees[r["symbol"]] += abs(r["net_amount"] or 0)

    events.sort(key=lambda e: str(e["t"] or ""))
    lots: Dict[str, deque] = defaultdict(deque)
    trades = []
    for e in events:
        c = e["contract"]
        if e["kind"] == "buy":
            lots[c].append(dict(e))
            continue
        qty = e["qty"]
        if e["kind"] == "sell":
            price, kind = e["price"], "sold"
        elif e["kind"] == "OPEXP":
            price, kind = 0.0, "expired"
        else:   # exercised or assigned: worth its intrinsic value at that day's close
            kind = "exercised" if e["kind"] == "OPEXC" else "assigned"
            spot = close_lookup(underlying_of(c), e.get("day") or str(e["t"])[:10]) if close_lookup else None
            strike = int(c[-8:]) / 1000
            price = None if spot is None else max(0.0, spot - strike if c[-9] == "C" else strike - spot)
        while qty > 1e-9 and lots[c]:
            lot = lots[c][0]
            q = min(qty, lot["qty"])
            trades.append(_trade(c, q, lot, e, price, kind))
            lot["qty"] -= q
            qty -= q
            if lot["qty"] <= 1e-9:
                lots[c].popleft()
    for c, q in lots.items():
        for lot in q:
            trades.append(_trade(c, lot["qty"], lot, None, None, "open"))

    # spread each contract's fees over its trades by quantity
    by_contract = defaultdict(float)
    for t in trades:
        by_contract[t["contract"]] += t["qty"]
    for t in trades:
        f = fees.get(t["contract"], 0.0) * t["qty"] / by_contract[t["contract"]] if by_contract[t["contract"]] else 0.0
        t["fees"] = round(f, 4)
        if t["proceeds"] is not None:
            t["pnl"] = round(t["proceeds"] - t["cost"] - f, 2)
            t["pnl_pct"] = round(t["pnl"] / t["cost"], 4) if t["cost"] else None
    return trades


def _trade(contract, qty, lot, exit_e, exit_price, kind) -> dict:
    cost = qty * (lot["price"] or 0) * CONTRACT_MULTIPLIER
    proceeds = None if exit_price is None else qty * exit_price * CONTRACT_MULTIPLIER
    t_in = pd.to_datetime(lot["t"], utc=True, errors="coerce")
    t_out = pd.to_datetime(exit_e["t"], utc=True, errors="coerce") if exit_e else None
    slip = lambda price, limit: round(price - limit, 4) if price is not None and limit is not None else None
    return {
        "contract": contract, "underlying": underlying_of(contract),
        "side": "call" if contract[-9] == "C" else "put", "qty": qty,
        "entry_order_id": lot["order_id"], "entry_time": str(lot["t"]), "entry_price": lot["price"],
        "entry_limit": lot["limit"], "entry_slippage": slip(lot["price"], lot["limit"]),
        "exit_order_id": exit_e["order_id"] if exit_e else None,
        "exit_time": str(exit_e["t"]) if exit_e else None, "exit_price": exit_price,
        "exit_limit": exit_e["limit"] if exit_e else None,
        "exit_slippage": slip(exit_price, exit_e["limit"]) if exit_e else None,
        "exit_kind": kind, "cost": round(cost, 2),
        "proceeds": round(proceeds, 2) if proceeds is not None else None, "fees": 0.0,
        "pnl": None, "pnl_pct": None,
        "holding_days": round((t_out - t_in).total_seconds() / 86400, 2)
        if t_out is not None and not pd.isna(t_out) and not pd.isna(t_in) else None,
        "rebuilt_at": now_iso(),
    }


def sync_fills(clients, log: Logbook, today: date, rs: ResearchSettings = RESEARCH) -> dict:
    stats = {"orders": 0, "activities": 0, "closed": 0, "open_lots": 0, "realised_today": 0.0}
    since = today - timedelta(days=rs.orders_lookback_days)
    try:
        orders = fetch_orders(clients, datetime.combine(since, dtime(), tzinfo=timezone.utc))
        stats["orders"] = log.upsert_many("order_history", [order_row(o) for o in orders])
    except Exception as e:
        print(f"WARNING: could not read order history: {type(e).__name__}: {e}")
    try:
        acts = fetch_activities(clients, since)
        stats["activities"] = log.upsert_many("account_activities", [activity_row(a) for a in acts if a.get("id")])
    except Exception as e:
        print(f"WARNING: could not read account activities: {type(e).__name__}: {e}")

    trades = build_closed_trades(_read(log.path, "SELECT * FROM order_history"),
                                 _read(log.path, "SELECT * FROM account_activities"),
                                 lambda sym, day: _close_on(log.path, sym, day))
    if log.conn is not None:
        try:
            log.conn.execute("DELETE FROM closed_trades")
            log.conn.commit()
        except Exception as e:
            log._warn("could not reset closed_trades", e)
    if trades and log.conn is not None:
        cols = [c for c in trades[0] if c != "run_id"]
        log.conn.executemany(f"INSERT INTO closed_trades ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                             [[t[c] for c in cols] for t in trades])
        log.conn.commit()
    closed = [t for t in trades if t["exit_kind"] != "open"]
    stats["closed"], stats["open_lots"] = len(closed), len(trades) - len(closed)
    stats["realised_today"] = round(sum(t["pnl"] or 0 for t in closed
                                        if str(t["exit_time"] or "")[:10] == today.isoformat()), 2)
    print(f"Fills: {stats['orders']} orders and {stats['activities']} activities synced, "
          f"{stats['closed']} closed option trades, {stats['open_lots']} still open")
    return stats
