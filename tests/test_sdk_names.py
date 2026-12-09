"""Guards against calling an SDK method that doesn't exist.

The other tests use fake clients, so a wrong method name there passes silently and only fails
against real Alpaca. These tests read the code and check every method the bot calls on a client
really exists in the installed alpaca-py.
"""
import pathlib
import re

import pytest

pytest.importorskip("alpaca")
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.trading.client import TradingClient

REAL = {"trading": TradingClient, "option": OptionHistoricalDataClient, "stock": StockHistoricalDataClient}
SRC = pathlib.Path(__file__).resolve().parent.parent / "optionsbot"


def test_every_client_method_called_exists_in_alpaca_py():
    calls = set()
    for f in SRC.glob("*.py"):
        calls |= set(re.findall(r"\bclients?\.(trading|option|stock)\.([a-z_]+)", f.read_text()))
    assert calls, "expected to find client calls"
    missing = [f"{kind}.{name}" for kind, name in sorted(calls) if not hasattr(REAL[kind], name)]
    assert not missing, f"not in alpaca-py: {missing}"
