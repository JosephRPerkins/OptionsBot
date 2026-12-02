"""Order management: cancel stale buy orders and sell positions that hit exit rules.

Paper trading only. Dry run unless submit=True.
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


def manage(clients: Clients, submit: bool = False, cfg: ExitSettings = EXITS) -> None:
    open_orders = list(_open_orders(clients))

    # 1. Cancel stale unfilled buys
    stale = stale_buy_orders(open_orders, datetime.now(timezone.utc), cfg)
    print(f"Stale buy orders (older than {cfg.stale_order_minutes} min): {len(stale)}")
    for o in stale:
        print(f"  CANCEL {o.symbol} x{o.qty} @ {o.limit_price} (order {o.id})")
        if submit:
            clients.trading.cancel_order_by_id(o.id)

    # 2. Exits on option positions we hold
    positions = [p for p in clients.trading.get_all_positions() if _is_option(p)]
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

    today = date.today()
    to_sell: List[tuple] = []
    for p in positions:
        if p.symbol in selling:
            print(f"  SKIP {p.symbol}: sell order already open")
            continue
        snap = snaps.get(p.symbol)
        quote = getattr(snap, "latest_quote", None)
        bid = getattr(quote, "bid_price", None)
        ask = getattr(quote, "ask_price", None)
        d = evaluate_exit(p.symbol, float(p.avg_entry_price), bid, ask, today, cfg)
        if d.sell:
            qty = int(float(getattr(p, "qty_available", None) or p.qty))
            print(f"  SELL {p.symbol} x{qty} @ {d.limit_price}: {d.reason}")
            to_sell.append((p.symbol, qty, d.limit_price))
        else:
            print(f"  KEEP {p.symbol}: {d.reason}")

    if not submit:
        print("\nDry run only. Re-run with --submit to apply these on the paper account.")
        return

    for symbol, qty, limit in to_sell:
        if qty < 1:
            print(f"  skipped {symbol}: no quantity available to sell")
            continue
        order = clients.trading.submit_order(LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            limit_price=limit,
        ))
        print(f"Submitted sell: {symbol} x{qty} @ {limit} (order {order.id})")
