"""Stage 3: pick a liquid option contract for a signal.

evaluate_contracts looks at EVERY contract returned and records why each was kept or
rejected, so nothing that was read is thrown away unrecorded.
"""
from datetime import date, timedelta
from typing import List, Optional, Tuple

import pandas as pd
from alpaca.data.requests import OptionSnapshotRequest
from alpaca.trading.enums import ContractType
from alpaca.trading.requests import GetOptionContractsRequest

from .config import Settings
from .data import Clients
from .logbook import num, raw_json


def _g(obj, name):
    return getattr(obj, name, None) if obj is not None else None


def get_snapshots(clients, symbols, batch: int = 100) -> dict:
    """Option snapshots for any number of contracts. Alpaca accepts at most 100 symbols per
    request, and a 30-60 day chain on a busy underlying (daily or weekly expiries) is often more."""
    out = {}
    symbols = list(symbols)
    for i in range(0, len(symbols), batch):
        out.update(clients.option.get_option_snapshot(
            OptionSnapshotRequest(symbol_or_symbols=symbols[i:i + batch])) or {})
    return out


def evaluate_contracts(contracts, snaps, symbol: str, side: str, spot: float,
                       realised_vol: float, s: Settings, today: Optional[date] = None) -> List[dict]:
    """One row per contract with all quote/greek data, a status and a reject reason.

    status is 'selected' (best passing contract), 'passed_not_selected', or 'rejected'.
    """
    today = today or date.today()
    rows = []
    for c in contracts:
        snap = snaps.get(c.symbol) if snaps else None
        quote, trade, greeks = _g(snap, "latest_quote"), _g(snap, "latest_trade"), _g(snap, "greeks")
        bid, ask = num(_g(quote, "bid_price")), num(_g(quote, "ask_price"))
        iv = num(_g(snap, "implied_volatility"))
        oi = num(_g(c, "open_interest")) or 0.0
        strike = float(c.strike_price)
        expiry = c.expiration_date

        usable = bool(bid) and bool(ask) and ask > 0 and ask >= bid
        mid = (bid + ask) / 2 if usable else None
        spread_pct = (ask - bid) / mid if usable else None
        iv_rv = iv / realised_vol if iv and realised_vol else None

        reasons = []
        if snap is None or quote is None:
            reasons.append("no quote")
        elif not usable:
            reasons.append("unusable quote (zero or crossed bid/ask)")
        if spread_pct is not None and spread_pct > s.max_spread_pct:
            reasons.append(f"wide spread ({spread_pct:.1%})")
        if oi < s.min_open_interest:
            reasons.append(f"low open interest ({oi:.0f})")
        if iv_rv is not None and iv_rv > s.max_iv_rv_ratio:
            reasons.append(f"IV/RV too high ({iv_rv:.2f})")

        rows.append({
            "symbol": symbol, "contract": c.symbol, "side": side, "strike": strike,
            "expiry": expiry, "dte": (expiry - today).days if expiry else None, "spot": spot,
            "bid": bid, "ask": ask,
            "mid": round(mid, 2) if mid is not None else None,
            "spread_pct": round(spread_pct, 4) if spread_pct is not None else None,
            "bid_size": num(_g(quote, "bid_size")), "ask_size": num(_g(quote, "ask_size")),
            "last_trade_price": num(_g(trade, "price")), "last_trade_size": num(_g(trade, "size")),
            "open_interest": oi, "close_price": num(_g(c, "close_price")),
            "iv": iv, "iv_rv": round(iv_rv, 3) if iv_rv is not None else None,
            "delta": num(_g(greeks, "delta")), "gamma": num(_g(greeks, "gamma")),
            "theta": num(_g(greeks, "theta")), "vega": num(_g(greeks, "vega")),
            "rho": num(_g(greeks, "rho")),
            "status": "rejected" if reasons else "passed_not_selected",
            "reject_reason": "; ".join(reasons) if reasons else None,
            "raw_json": raw_json({"contract": c, "snapshot": snap}),
        })

    passing = [r for r in rows if r["status"] == "passed_not_selected"]
    if passing:
        best = min(passing, key=lambda r: (r["spread_pct"], abs(r["strike"] - spot)))
        best["status"] = "selected"
    return rows


def pick_contract(clients: Clients, symbol: str, side: str, spot: float, realised_vol: float,
                  s: Settings, log=None) -> Tuple[Optional[pd.Series], str]:
    """Returns (selected contract or None, short description of the outcome)."""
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
        return None, "no contracts in range"

    snaps = get_snapshots(clients, [c.symbol for c in contracts])
    rows = evaluate_contracts(contracts, snaps, symbol, side, spot, realised_vol, s, today)

    if log is not None:
        for r in rows:
            log.contract(r)

    selected = [r for r in rows if r["status"] == "selected"]
    if not selected:
        return None, f"none of {len(rows)} contracts passed filters"

    best = {k: v for k, v in selected[0].items() if k != "raw_json"}
    best["dist_from_spot"] = abs(best["strike"] - spot)
    return pd.Series(best), f"selected {best['contract']} of {len(rows)} contracts"
