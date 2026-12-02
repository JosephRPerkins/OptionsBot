"""Stage 1 and 2: liquidity filter and trend/breakout signal on the underlying."""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .config import Settings


@dataclass(frozen=True)
class Signal:
    side: str  # "call" or "put"
    price: float
    realised_vol: float


def analyse_stock(df: pd.DataFrame, s: Settings) -> Optional[Signal]:
    """Return a Signal if the stock passes liquidity and has a breakout, else None."""
    if len(df) < s.min_bars:
        return None

    close, vol = df["close"], df["volume"]
    price = float(close.iloc[-1])
    dollar_vol = float((close * vol).tail(20).mean())
    if price < s.min_price or dollar_vol < s.min_dollar_volume:
        return None

    sma50 = close.rolling(50).mean().iloc[-1]
    sma200 = close.rolling(200).mean().iloc[-1]
    window = close.iloc[-s.breakout_days - 1:-1]
    prior_high, prior_low = window.max(), window.min()

    if price > prior_high and price > sma50 > sma200:
        side = "call"
    elif price < prior_low and price < sma50 < sma200:
        side = "put"
    else:
        return None

    log_ret = np.log(close / close.shift(1)).dropna()
    realised_vol = float(log_ret.tail(20).std() * np.sqrt(252))
    return Signal(side=side, price=price, realised_vol=realised_vol)
