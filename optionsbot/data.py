"""Alpaca clients and market data access."""
from datetime import date, timedelta

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient

from .config import Credentials, Settings


class Clients:
    def __init__(self, creds: Credentials):
        self.stock = StockHistoricalDataClient(creds.key, creds.secret)
        self.option = OptionHistoricalDataClient(creds.key, creds.secret)
        self.trading = TradingClient(creds.key, creds.secret, paper=creds.paper)


def get_daily_bars(clients: Clients, symbols, s: Settings) -> pd.DataFrame:
    req = StockBarsRequest(
        symbol_or_symbols=list(symbols),
        timeframe=TimeFrame.Day,
        start=date.today() - timedelta(days=s.history_days),
    )
    return clients.stock.get_stock_bars(req).df
