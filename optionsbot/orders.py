"""Order placement. Paper trading only, dry-run by default."""
from typing import List

import pandas as pd
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, LimitOrderRequest

from .config import RISK, Credentials, RiskSettings
from .data import Clients
from .risk import Decision, Exposure, evaluate, exposure_from


def load_exposure(clients: Clients) -> Exposure:
    positions = clients.trading.get_all_positions()
    open_orders = clients.trading.get_orders(
        GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
    )
    return exposure_from(positions, open_orders)


def plan_trades(
    candidates: pd.DataFrame, exposure: Exposure, risk: RiskSettings = RISK
) -> List[dict]:
    """Run candidates through the risk rules, tracking exposure as trades are approved."""
    plans = []
    trades = 0
    open_positions = exposure.open_positions
    committed = exposure.committed_premium
    unders = set(exposure.underlyings)

    for _, row in candidates.iterrows():
        running = Exposure(open_positions, committed, frozenset(unders))
        d: Decision = evaluate(row["contract"], row["bid"], row["ask"], running, trades, risk)
        plans.append({"symbol": row["symbol"], "contract": row["contract"], "decision": d})
        if d.approved:
            trades += 1
            open_positions += 1
            committed += d.premium
            unders.add(row["symbol"])
    return plans


def submit(clients: Clients, plans: List[dict]) -> None:
    """Send approved plans to Alpaca as day limit buy orders."""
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
        order = clients.trading.submit_order(req)
        print(f"Submitted: {p['contract']} x{d.qty} @ {d.limit_price} (order {order.id})")


def require_paper(creds: Credentials) -> None:
    if not creds.paper:
        raise RuntimeError("Refusing to trade: this bot is paper-only for now.")
