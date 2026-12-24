"""Order management: cancel stale buy orders and sell positions that hit exit rules.

Paper trading only. Dry run unless submit=True. Every position, order and decision is
written to the logbook when one is passed in.
"""
import time
import uuid
from datetime import date, datetime, timezone
from typing import List, Optional, Tuple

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


# Marks sell orders this bot placed, so it never re-prices one you placed by hand
EXIT_PREFIX = "optbot-exit-"
CLOSED = {"canceled", "filled", "expired", "rejected", "replaced", "done_for_day"}


def _status(order) -> str:
    st = getattr(order, "status", "")
    return str(getattr(st, "value", st)).lower()


def _is_ours(order) -> bool:
    return str(getattr(order, "client_order_id", "") or "").startswith(EXIT_PREFIX)


def plan_reprice(orders: list, avg_entry: float, bid, ask, decision) -> Tuple[str, Optional[float], str]:
    """What to do with our unfilled sell order(s) on a position, given a fresh quote.

    Returns (action, new limit price, reason); action is "leave", "reprice" or "cancel".
    An unfilled exit is re-priced at the BID so it fills. That applies to take-profits too: they
    go in at the mid first, and move to the bid on the next run. If a take-profit has since
    fallen out of profit without reaching the stop, the order is cancelled and the position goes
    back to being held, with its stop-loss active again."""
    if not (bid and ask and ask >= bid > 0):
        return "leave", None, "sell order open, no usable quote to re-price it"
    target = round(bid, 2)
    if not decision.sell and bid <= avg_entry:
        return "cancel", None, "unfilled sell cancelled: no longer in profit, back to holding"
    if len(orders) == 1 and abs(float(orders[0].limit_price or 0) - target) < 0.005:
        return "leave", None, "sell order already open at the bid"
    why = decision.reason if decision.sell else f"take-profit, now {(bid - avg_entry) / avg_entry:+.0%}"
    return "reprice", target, f"{why}; unfilled sell re-priced to the bid"


def cancel_and_wait(clients: Clients, order, tries: int = 10, pause: float = 0.5) -> Tuple[bool, int]:
    """Cancel an order and wait for Alpaca to confirm, so the contracts are free to sell again.
    Returns (closed?, contracts still unsold). It may fill while being cancelled: then 0 are left."""
    try:
        clients.trading.cancel_order_by_id(order.id)
    except Exception as e:   # usually because it has just filled; the status check below settles it
        print(f"  cancel of {order.id} refused: {e}")
    for i in range(tries):
        now = clients.trading.get_order_by_id(order.id)
        if _status(now) in CLOSED:
            left = float(now.qty or 0) - float(now.filled_qty or 0)
            return True, 0 if _status(now) == "filled" else int(left)
        time.sleep(pause)
    return False, 0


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

    selling: dict = {}
    for o in open_orders:
        if str(getattr(o.side, "value", o.side)).lower() == "sell":
            selling.setdefault(o.symbol, []).append(o)
    snaps = clients.option.get_option_snapshot(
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
        bid, ask = quote_of(p.symbol)
        d = evaluate_exit(p.symbol, float(p.avg_entry_price), bid, ask, today, cfg)
        if p.symbol in selling:
            orders = selling[p.symbol]
            if all(_is_ours(o) for o in orders):
                action, price, reason = plan_reprice(orders, float(p.avg_entry_price), bid, ask, d)
            else:
                action, price, reason = "leave", None, "sell order already open (not placed by this bot)"
            left = sum(int(float(o.qty or 0) - float(o.filled_qty or 0)) for o in orders)
            if action != "leave" and submit:
                try:
                    results = [cancel_and_wait(clients, o) for o in orders]
                    left = sum(n for _, n in results)
                    if not all(ok for ok, _ in results):
                        action, reason = "leave", "cancel not confirmed yet, will retry next run"
                    elif left < 1:
                        action, reason = "leave", "sell order filled while being re-priced"
                except Exception as e:
                    action, reason = "leave", f"could not re-price the sell order: {e}"
            if action == "reprice":
                print(f"  RE-PRICE {p.symbol} x{left} @ {price}: {reason}")
                to_sell.append({"symbol": under, "contract": p.symbol, "qty": left,
                                "limit": price, "reason": reason})
            elif action == "cancel":
                print(f"  CANCEL SELL {p.symbol}: {reason}")
                if log is not None:
                    log.decision("CANCEL", reason, symbol=under, contract=p.symbol, qty=left,
                                 submitted=submit, order_id=orders[0].id)
            else:
                print(f"  SKIP {p.symbol}: {reason}")
                if log is not None:
                    log.decision("SKIP", reason, symbol=under, contract=p.symbol)
            continue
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
                    client_order_id=f"{EXIT_PREFIX}{uuid.uuid4().hex[:20]}",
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
