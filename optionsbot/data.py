"""Alpaca clients and market data access."""
import time
from datetime import date, timedelta
from typing import Optional

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.enums import Adjustment
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient

from .config import Credentials, Settings


class Clients:
    def __init__(self, creds: Credentials):
        self.stock = StockHistoricalDataClient(creds.key, creds.secret)
        self.option = OptionHistoricalDataClient(creds.key, creds.secret)
        self.trading = TradingClient(creds.key, creds.secret, paper=creds.paper)


def _chunks(items, n):
    items = list(items)
    for i in range(0, len(items), n):
        yield items[i:i + n]


def get_daily_bars(clients: Clients, symbols, s: Settings, days: int = 0,
                   failed: Optional[set] = None) -> pd.DataFrame:
    """Daily bars for many symbols, requested in batches. A batch that keeps failing is skipped
    (its symbols are added to `failed` if given) so one bad request doesn't lose the whole scan."""
    start = date.today() - timedelta(days=days or s.history_days)
    frames = []
    for chunk in _chunks(symbols, max(1, s.bar_batch)):
        req = StockBarsRequest(symbol_or_symbols=chunk, timeframe=TimeFrame.Day, start=start,
                               adjustment=Adjustment(s.bar_adjustment) if s.bar_adjustment else None)
        for attempt in range(3):
            try:
                df = clients.stock.get_stock_bars(req).df
                if df is not None and len(df):
                    frames.append(df)
                break
            except Exception as e:
                if attempt == 2:
                    print(f"WARNING: bars request for {len(chunk)} symbols failed: {e}")
                    if failed is not None:
                        failed.update(chunk)
                else:
                    time.sleep(2 * (attempt + 1))
    return pd.concat(frames) if frames else pd.DataFrame()
