"""Order placement. Paper trading only, dry-run by default."""
from typing import Dict, List

import pandas as pd
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, LimitOrderRequest

from .config import RISK, Credentials, RiskSettings
from .data import Clients
from .ranking import score_detail
from .risk import Decision, Exposure, evaluate, exposure_from, underlying_of


def load_exposure(clients: Clients, log=None) -> Exposure:
    positions = list(clients.trading.get_all_positions())
    open_orders = list(clients.trading.get_orders(
        GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
    ))
    equity = None
    try:
        account = clients.trading.get_account()
        equity = float(getattr(account, "equity", None))
    except Exception as e:
        print(f"WARNING: could not read account equity ({type(e).__name__}: {e}); using the fixed dollar limits")
        account = None
    if log is not None:
        if account is not None:
            log.account(account)
        log.positions([p for p in positions if underlying_of(p.symbol)])
        log.orders(open_orders)
    return exposure_from(positions, open_orders, equity)


def plan_trades(
    candidates: pd.DataFrame, exposure: Exposure, risk: RiskSettings = RISK
) -> List[dict]:
    """Run candidates through the risk rules in the order given (best-ranked first, see
    ranking.py), tracking exposure as trades are approved."""
    plans = []
    trades = 0
    open_positions = exposure.open_positions
    committed = exposure.committed_premium
    unders = set(exposure.underlyings)

    for _, row in candidates.iterrows():
        running = Exposure(open_positions, committed, frozenset(unders), exposure.equity)
        d: Decision = evaluate(row["contract"], row["bid"], row["ask"], running, trades, risk)
        plans.append({"symbol": row["symbol"], "contract": row["contract"], "decision": d,
                      "rank": row.get("rank"), "score": row.get("score"),
                      "score_detail": score_detail(row) if "score" in row else None})
        if d.approved:
            trades += 1
            open_positions += 1
            committed += d.premium
            unders.add(row["symbol"])
    return plans


def submit(clients: Clients, plans: List[dict]) -> Dict[str, str]:
    """Send approved plans to Alpaca as day limit buy orders. Returns {contract: order_id}.

    A failed order is reported and skipped so one bad order doesn't stop the rest.
    """
    order_ids: Dict[str, str] = {}
    for p in plans:
        d: Decision = p["decision"]
        if not d.approved:
            continue
        req = LimitOrderRequest(
            symbol=p["contract"],
            qty=d.qty,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            limit_price=d.limit_price,
        )
        try:
            order = clients.trading.submit_order(req)
        except Exception as e:
            print(f"FAILED to submit {p['contract']}: {e}")
            p["submit_error"] = str(e)
            continue
        order_ids[p["contract"]] = str(order.id)
        print(f"Submitted: {p['contract']} x{d.qty} @ {d.limit_price} (order {order.id})")
    return order_ids


def require_paper(creds: Credentials) -> None:
    if not creds.paper:
        raise RuntimeError("Refusing to trade: this bot is paper-only for now.")
