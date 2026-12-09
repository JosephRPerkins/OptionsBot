"""Pure risk rules. No network or Alpaca imports, so they are easy to test."""
import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional

from .config import RiskSettings

CONTRACT_MULTIPLIER = 100
_OCC = re.compile(r"^([A-Z.]{1,6})\d{6}[CP]\d{8}$")


def underlying_of(contract_symbol: str) -> Optional[str]:
    """Extract the underlying ticker from an OCC option symbol, e.g. AAPL250117C00150000."""
    m = _OCC.match(contract_symbol)
    return m.group(1) if m else None


@dataclass(frozen=True)
class Exposure:
    """What the account already has on, measured in premium."""
    open_positions: int
    committed_premium: float
    underlyings: frozenset
    equity: Optional[float] = None   # account value, used to size the limits; None = use fixed limits


@dataclass(frozen=True)
class Decision:
    approved: bool
    qty: int
    limit_price: float
    premium: float
    reason: str


def limit_price_from(bid: float, ask: float) -> float:
    """Mid price rounded to a cent. Never above the ask."""
    return round(min((bid + ask) / 2, ask), 2)


def evaluate(
    contract_symbol: str,
    bid: float,
    ask: float,
    exposure: Exposure,
    trades_this_run: int,
    risk: RiskSettings,
) -> Decision:
    """Decide whether to buy this contract and how many. Rejections carry a reason."""
    limit = limit_price_from(bid, ask)

    def reject(reason: str) -> Decision:
        return Decision(False, 0, limit, 0.0, reason)

    if limit <= 0:
        return reject("non-positive limit price")
    if trades_this_run >= risk.max_new_trades_per_run:
        return reject("max new trades per run reached")
    if risk.max_open_positions > 0 and exposure.open_positions >= risk.max_open_positions:
        return reject("max open positions reached")

    under = underlying_of(contract_symbol)
    if under is None:
        return reject("could not parse underlying from contract symbol")
    if under in exposure.underlyings:
        return reject(f"already exposed to {under}")

    cost_per_contract = limit * CONTRACT_MULTIPLIER
    per_trade_limit, total_limit = risk.limits(exposure.equity)
    room_total = total_limit - exposure.committed_premium
    budget = min(per_trade_limit, room_total)

    qty = math.floor(budget / cost_per_contract)
    if risk.max_contracts_per_trade > 0:
        qty = min(qty, risk.max_contracts_per_trade)
    if qty < 1:
        if per_trade_limit <= room_total:
            return reject(f"one contract costs {cost_per_contract:.2f}, above the per-trade limit "
                          f"of {per_trade_limit:.2f}")
        return reject(f"one contract costs {cost_per_contract:.2f}, only {max(room_total, 0):.2f} left "
                      f"under the total premium limit of {total_limit:.2f}")

    return Decision(True, qty, limit, round(qty * cost_per_contract, 2), "ok")


def exposure_from(positions: Iterable, open_orders: Iterable, equity: Optional[float] = None) -> Exposure:
    """Build Exposure from Alpaca position and order objects (duck-typed).

    Positions need .symbol, .asset_class, .avg_entry_price, .qty.
    Orders need .symbol, .side, .qty, .limit_price.
    Only long option premium is counted. Stock positions are ignored.
    """
    count = 0
    premium = 0.0
    unders = set()

    for p in positions:
        asset_class = str(getattr(p.asset_class, "value", p.asset_class)).lower()
        if "option" not in asset_class:
            continue
        count += 1
        premium += abs(float(p.avg_entry_price)) * abs(float(p.qty)) * CONTRACT_MULTIPLIER
        u = underlying_of(p.symbol)
        if u:
            unders.add(u)

    for o in open_orders:
        side = str(getattr(o.side, "value", o.side)).lower()
        u = underlying_of(o.symbol)
        if u is None or side != "buy" or o.limit_price is None:
            continue
        count += 1
        premium += float(o.limit_price) * float(o.qty) * CONTRACT_MULTIPLIER
        unders.add(u)

    return Exposure(count, round(premium, 2), frozenset(unders), equity)
