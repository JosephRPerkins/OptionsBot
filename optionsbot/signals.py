"""Stage 1 and 2: liquidity filter and trend/breakout signal on the underlying.

analyse_stock_detailed returns the indicators for EVERY stock it is given, plus the
reason when a stock is rejected, so the full picture can be logged and analysed later.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config import Settings


@dataclass(frozen=True)
class Signal:
    side: str  # "call" or "put"
    price: float
    realised_vol: float


def _rsi(close: pd.Series, n: int = 14) -> Optional[float]:
    """RSI using simple averages of the last n daily changes."""
    delta = close.diff().dropna()
    if len(delta) < n:
        return None
    gain = float(delta.clip(lower=0).tail(n).mean())
    loss = float((-delta.clip(upper=0)).tail(n).mean())
    if loss == 0:
        return 100.0 if gain > 0 else 50.0
    return 100 - 100 / (1 + gain / loss)


def _ret(close: pd.Series, days: int) -> Optional[float]:
    if len(close) <= days:
        return None
    return float(close.iloc[-1] / close.iloc[-1 - days] - 1)


def analyse_stock_detailed(df: pd.DataFrame, s: Settings) -> Tuple[Optional[Signal], dict]:
    """Return (Signal or None, record). The record is always filled as far as the data allows."""
    rec = {"bars": len(df), "signal": None, "reject_reason": None,
           "passed_liquidity": None, "breakout_side": None}

    if len(df) < s.min_bars:
        rec["reject_reason"] = f"insufficient history ({len(df)} < {s.min_bars} bars)"
        return None, rec

    close, vol = df["close"], df["volume"]
    price = float(close.iloc[-1])
    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    window = close.iloc[-s.breakout_days - 1:-1]
    prior_high, prior_low = float(window.max()), float(window.min())
    dollar_vol = float((close * vol).tail(20).mean())
    log_ret = np.log(close / close.shift(1)).dropna()
    realised_vol = float(log_ret.tail(20).std() * np.sqrt(252))

    rec.update({
        "price": price, "volume_last": float(vol.iloc[-1]),
        "avg_volume_20d": float(vol.tail(20).mean()), "avg_dollar_volume": dollar_vol,
        "sma50": sma50, "sma200": sma200, "prior_high": prior_high, "prior_low": prior_low,
        "ret_5d": _ret(close, 5), "ret_20d": _ret(close, 20), "rsi14": _rsi(close),
        "realised_vol": realised_vol,
    })

    try:   # extra volatility measures, logged for analysis only (they don't affect the signal)
        from .research import indicators
        last = indicators(df).iloc[-1]
        for k in ("rel_volume", "gap_pct", "atr_pct", "dist_52w_high", "dist_52w_low"):
            v = last[k]
            rec[k] = None if pd.isna(v) or not np.isfinite(v) else float(v)
    except Exception:
        pass

    # Record the breakout direction whether or not liquidity passes, for later analysis
    if price > prior_high and price > sma50 > sma200:
        rec["breakout_side"] = "call"
    elif price < prior_low and price < sma50 < sma200:
        rec["breakout_side"] = "put"

    liquid_ok = price >= s.min_price and dollar_vol >= s.min_dollar_volume
    rec["passed_liquidity"] = liquid_ok

    reasons = []
    if price < s.min_price:
        reasons.append(f"price {price:.2f} below minimum {s.min_price}")
    if dollar_vol < s.min_dollar_volume:
        reasons.append(f"avg dollar volume {dollar_vol:,.0f} below minimum {s.min_dollar_volume:,.0f}")
    if rec["breakout_side"] is None:
        reasons.append("no breakout or breakdown with trend confirmation")

    if reasons:
        rec["reject_reason"] = "; ".join(reasons)
        return None, rec

    rec["signal"] = rec["breakout_side"]
    return Signal(side=rec["breakout_side"], price=price, realised_vol=realised_vol), rec


def analyse_stock(df: pd.DataFrame, s: Settings) -> Optional[Signal]:
    """Signal only, without the diagnostics."""
    return analyse_stock_detailed(df, s)[0]
