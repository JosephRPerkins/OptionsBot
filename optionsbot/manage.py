"""Order management: cancel stale buy orders and sell positions that hit exit rules.

Paper trading only. Dry run unless submit=True. Every position, order and decision is
written to the logbook when one is passed in.
"""
from datetime import date, datetime, timezone
from typing import List

from alpaca.data.requests import OptionSnapshotRequest
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, LimitOrderRequest

from .config import EXITS, ExitSettings
from .data import Clients
from .exits import evaluate_exit, stale_buy_orders
from .risk import underlying_of


def _is_option(position) -> bool:
    asset_class = str(getattr(position.asset_class, "value", position.asset_class)).lower()
    return "option" in asset_class and underlying_of(position.symbol) is not None


def _open_orders(clients: Clients):
    return clients.trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500))


def manage(clients: Clients, submit: bool = False, cfg: ExitSettings = EXITS, log=None) -> None:
    open_orders = list(_open_orders(clients))
    all_positions = list(clients.trading.get_all_positions())
    positions = [p for p in all_positions if _is_option(p)]

    if log is not None:
        log.account(clients.trading.get_account())
        log.orders(open_orders)

    # 1. Cancel stale unfilled buys
    stale = stale_buy_orders(open_orders, datetime.now(timezone.utc), cfg)
    print(f"Stale buy orders (older than {cfg.stale_order_minutes} min): {len(stale)}")
    for o in stale:
        print(f"  CANCEL {o.symbol} x{o.qty} @ {o.limit_price} (order {o.id})")
        done, reason = False, f"unfilled for over {cfg.stale_order_minutes} min"
        if submit:
            try:
                clients.trading.cancel_order_by_id(o.id)
                done = True
            except Exception as e:
                reason += f"; cancel failed: {e}"
                print(f"  FAILED to cancel {o.id}: {e}")
        if log is not None:
            log.decision("CANCEL", reason, symbol=underlying_of(o.symbol), contract=o.symbol,
                         qty=float(o.qty), limit_price=float(o.limit_price or 0),
                         submitted=done, order_id=o.id)

    # 2. Exits on option positions we hold
    print(f"\nOption positions: {len(positions)}")
    if not positions:
        return

    selling = {
        o.symbol for o in open_orders
        if str(getattr(o.side, "value", o.side)).lower() == "sell"
    }
    snaps = clients.option.get_option_snapshots(
        OptionSnapshotRequest(symbol_or_symbols=[p.symbol for p in positions])
    )

    def quote_of(symbol):
        q = getattr(snaps.get(symbol), "latest_quote", None)
        return getattr(q, "bid_price", None), getattr(q, "ask_price", None)

    today = date.today()
    if log is not None:
        log.positions(positions, {p.symbol: quote_of(p.symbol) for p in positions}, today)

    to_sell: List[dict] = []
    for p in positions:
        under = underlying_of(p.symbol)
        if p.symbol in selling:
            print(f"  SKIP {p.symbol}: sell order already open")
            if log is not None:
                log.decision("SKIP", "sell order already open", symbol=under, contract=p.symbol)
            continue
        bid, ask = quote_of(p.symbol)
        d = evaluate_exit(p.symbol, float(p.avg_entry_price), bid, ask, today, cfg)
        if d.sell:
            qty = int(float(getattr(p, "qty_available", None) or p.qty))
            print(f"  SELL {p.symbol} x{qty} @ {d.limit_price}: {d.reason}")
            to_sell.append({"symbol": under, "contract": p.symbol, "qty": qty,
                            "limit": d.limit_price, "reason": d.reason})
        else:
            print(f"  KEEP {p.symbol}: {d.reason}")
            if log is not None:
                log.decision("KEEP", d.reason, symbol=under, contract=p.symbol,
                             qty=float(p.qty), limit_price=None)

    if not submit:
        print("\nDry run only. Re-run with --submit to apply these on the paper account.")
        if log is not None:
            for t in to_sell:
                log.decision("SELL", t["reason"], symbol=t["symbol"], contract=t["contract"],
                             qty=t["qty"], limit_price=t["limit"], submitted=False)
        return

    for t in to_sell:
        order_id, reason = None, t["reason"]
        if t["qty"] < 1:
            reason += "; no quantity available to sell"
            print(f"  skipped {t['contract']}: no quantity available to sell")
        else:
            try:
                order = clients.trading.submit_order(LimitOrderRequest(
                    symbol=t["contract"], qty=t["qty"], side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY, limit_price=t["limit"],
                ))
                order_id = order.id
                print(f"Submitted sell: {t['contract']} x{t['qty']} @ {t['limit']} (order {order_id})")
            except Exception as e:
                reason += f"; submit failed: {e}"
                print(f"  FAILED to sell {t['contract']}: {e}")
        if log is not None:
            log.decision("SELL", reason, symbol=t["symbol"], contract=t["contract"],
                         qty=t["qty"], limit_price=t["limit"],
                         submitted=order_id is not None, order_id=order_id)
