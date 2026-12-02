"""Pure exit rules. No network or Alpaca imports, so they are easy to test."""
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, List, Optional

from .config import ExitSettings

_OCC_DATE = re.compile(r"^[A-Z.]{1,6}(\d{2})(\d{2})(\d{2})[CP]\d{8}$")


def expiry_of(contract_symbol: str) -> Optional[date]:
    """Expiry date from an OCC symbol, e.g. AAPL250117C00150000 -> 2025-01-17."""
    m = _OCC_DATE.match(contract_symbol)
    if not m:
        return None
    yy, mm, dd = (int(g) for g in m.groups())
    try:
        return date(2000 + yy, mm, dd)
    except ValueError:
        return None


@dataclass(frozen=True)
class ExitDecision:
    sell: bool
    reason: str
    limit_price: float = 0.0


def evaluate_exit(
    contract_symbol: str,
    avg_entry: float,
    bid: Optional[float],
    ask: Optional[float],
    today: date,
    cfg: ExitSettings,
) -> ExitDecision:
    """Decide whether to sell a long option position.

    Order of checks: expiry first (always acts, even without a quote), then
    stop-loss, then take-profit. Time and stop-loss exits sell at the bid so they
    fill; take-profit sells at the mid to give up less of the spread.
    """
    expiry = expiry_of(contract_symbol)
    if expiry is None:
        return ExitDecision(False, "could not parse expiry from contract symbol")

    have_quote = bool(bid) and bool(ask) and ask >= bid > 0
    mid = round((bid + ask) / 2, 2) if have_quote else 0.0

    dte = (expiry - today).days
    if dte <= cfg.min_dte:
        if not have_quote:
            return ExitDecision(False, f"{dte} DTE but no usable quote, close manually")
        return ExitDecision(True, f"{dte} DTE <= {cfg.min_dte}", round(bid, 2))

    if not have_quote or avg_entry <= 0:
        return ExitDecision(False, "no usable quote or entry price")

    pnl = (bid - avg_entry) / avg_entry
    if pnl <= -cfg.stop_loss_pct:
        return ExitDecision(True, f"stop-loss ({pnl:+.0%})", round(bid, 2))
    if pnl >= cfg.take_profit_pct:
        return ExitDecision(True, f"take-profit ({pnl:+.0%})", mid)
    return ExitDecision(False, f"hold ({pnl:+.0%}, {dte} DTE)")


def stale_buy_orders(
    open_orders: Iterable, now: datetime, cfg: ExitSettings
) -> List:
    """Open BUY orders older than the cutoff. Orders need .side and .submitted_at."""
    cutoff = now - timedelta(minutes=cfg.stale_order_minutes)
    stale = []
    for o in open_orders:
        side = str(getattr(o.side, "value", o.side)).lower()
        submitted = o.submitted_at
        if side != "buy" or submitted is None:
            continue
        if submitted.tzinfo is None:
            submitted = submitted.replace(tzinfo=timezone.utc)
        if submitted <= cutoff:
            stale.append(o)
    return stale
