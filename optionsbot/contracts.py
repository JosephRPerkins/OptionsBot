"""Stage 3: pick a liquid option contract for a signal."""
from datetime import date, timedelta
from typing import Optional

import pandas as pd
from alpaca.data.requests import OptionSnapshotRequest
from alpaca.trading.enums import ContractType
from alpaca.trading.requests import GetOptionContractsRequest

from .config import Settings
from .data import Clients


def pick_contract(
    clients: Clients, symbol: str, side: str, spot: float, realised_vol: float, s: Settings
) -> Optional[pd.Series]:
    today = date.today()
    req = GetOptionContractsRequest(
        underlying_symbols=[symbol],
        type=ContractType.CALL if side == "call" else ContractType.PUT,
        expiration_date_gte=today + timedelta(days=s.dte_min),
        expiration_date_lte=today + timedelta(days=s.dte_max),
        strike_price_gte=str(round(spot * (1 - s.strike_band), 2)),
        strike_price_lte=str(round(spot * (1 + s.strike_band), 2)),
        limit=1000,
    )
    contracts = clients.trading.get_option_contracts(req).option_contracts
    if not contracts:
        return None

    snaps = clients.option.get_option_snapshots(
        OptionSnapshotRequest(symbol_or_symbols=[c.symbol for c in contracts])
    )

    rows = []
    for c in contracts:
        snap = snaps.get(c.symbol)
        if snap is None or snap.latest_quote is None:
            continue
        bid, ask = snap.latest_quote.bid_price, snap.latest_quote.ask_price
        if not bid or not ask or ask <= 0:
            continue

        mid = (bid + ask) / 2
        spread_pct = (ask - bid) / mid
        oi = float(c.open_interest or 0)
        iv = snap.implied_volatility

        if spread_pct > s.max_spread_pct or oi < s.min_open_interest:
            continue
        if iv is not None and realised_vol > 0 and iv / realised_vol > s.max_iv_rv_ratio:
            continue

        rows.append({
            "contract": c.symbol,
            "strike": float(c.strike_price),
            "expiry": c.expiration_date,
            "bid": bid,
            "ask": ask,
            "mid": round(mid, 2),
            "spread_pct": round(spread_pct, 3),
            "open_interest": oi,
            "iv": iv,
            "iv_rv": round(iv / realised_vol, 2) if iv and realised_vol else None,
            "dist_from_spot": abs(float(c.strike_price) - spot),
        })

    if not rows:
        return None
    return pd.DataFrame(rows).sort_values(["spread_pct", "dist_from_spot"]).iloc[0]
