"""Which stocks to scan, and a quick pre-screen so full history is only fetched for liquid ones.

Scanning every optionable stock is two steps:
  1. resolve_universe: ask Alpaca for every active US stock that has options.
  2. prefilter: fetch a couple of weeks of bars for all of them (cheap) and drop the ones that
     are too cheap or too thinly traded. Only the survivors get the full 400-day history,
     the signal check and, if there is a signal, an option-chain lookup.
Every stock dropped here is still logged, with the reason.
"""
from typing import Dict, List, Tuple

from .config import Settings
from .data import get_daily_bars


# Alpaca's asset attribute for "this stock has listed options" (the API ignores names it doesn't
# know and returns every asset, so the name has to be exactly right)
OPTIONS_ATTRIBUTE = "has_options"


def fetch_option_universe(clients) -> List[str]:
    """Every active, tradable US stock that Alpaca lists as option-enabled.

    Uses the raw REST reply rather than alpaca-py's Asset model: the model rejects the whole list
    whenever Alpaca adds an exchange it doesn't know yet (e.g. TXSE, the Texas Stock Exchange)."""
    assets = clients.trading.get("/assets", {"status": "active", "asset_class": "us_equity",
                                             "attributes": OPTIONS_ATTRIBUTE})
    symbols = set()
    for a in assets or []:
        get = a.get if isinstance(a, dict) else (lambda k, d=None, a=a: getattr(a, k, d))
        sym = get("symbol", "") or ""
        attrs = get("attributes", None)
        if not get("tradable", True) or not sym.isalpha():   # skips BRK.B-style symbols
            continue
        if attrs is not None and OPTIONS_ATTRIBUTE not in [str(getattr(x, "value", x)) for x in attrs]:
            continue
        if str(get("exchange", "") or "").upper() == "OTC":   # OTC listings: thin, patchy data
            continue
        symbols.add(sym)
    return sorted(symbols)


def resolve_universe(clients, s: Settings) -> Tuple[List[str], str]:
    """Return (symbols, a one-line description of where they came from)."""
    static = list(s.universe)
    if s.universe_mode != "all_options":
        return static, f"static list of {len(static)}"
    try:
        symbols = fetch_option_universe(clients)
    except Exception as e:
        print(f"WARNING: could not fetch the option-enabled stock list ({type(e).__name__}: {e}); "
              f"using the static list of {len(static)}")
        return static, f"static list of {len(static)} (Alpaca asset list unavailable)"
    if not symbols:
        print("WARNING: Alpaca returned no option-enabled stocks; using the static list")
        return static, f"static list of {len(static)} (Alpaca returned none)"
    if s.max_universe and len(symbols) > s.max_universe:
        symbols = symbols[:s.max_universe]
        return symbols, f"first {len(symbols)} option-enabled stocks (max_universe)"
    return symbols, f"{len(symbols)} option-enabled US stocks"


def prefilter(clients, symbols: List[str], s: Settings) -> Tuple[List[str], Dict[str, dict]]:
    """Quick liquidity screen on a short window of bars.

    Returns (symbols worth a full scan, {symbol: scan record} for the ones dropped).
    """
    failed: set = set()
    bars = get_daily_bars(clients, symbols, s, days=s.prefilter_days, failed=failed)
    have = {}
    if len(bars):
        for sym, df in bars.groupby(level=0):
            have[sym] = df.droplevel(0) if getattr(df.index, "nlevels", 1) > 1 else df

    keep, dropped = [], {}
    min_dv = s.min_dollar_volume * s.prefilter_slack
    for sym in symbols:
        if sym in failed:
            dropped[sym] = {"reject_reason": "bars request failed"}
            continue
        df = have.get(sym)
        if df is None or df.empty:
            dropped[sym] = {"reject_reason": "no data returned"}
            continue
        price = float(df["close"].iloc[-1])
        dollar_vol = float((df["close"] * df["volume"]).tail(20).mean())
        rec = {"price": price, "avg_dollar_volume": dollar_vol, "bars": len(df)}
        reasons = []
        if price < s.min_price:
            reasons.append(f"price {price:.2f} below minimum {s.min_price}")
        if dollar_vol < min_dv:
            reasons.append(f"avg dollar volume {dollar_vol:,.0f} below minimum {s.min_dollar_volume:,.0f}")
        if reasons:
            dropped[sym] = {**rec, "passed_liquidity": False, "reject_reason": "; ".join(reasons)}
        else:
            keep.append(sym)
    return keep, dropped
