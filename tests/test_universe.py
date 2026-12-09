import dataclasses
import sqlite3
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from optionsbot.config import SETTINGS
from optionsbot.data import get_daily_bars
from optionsbot.logbook import Logbook
from optionsbot.screener import scan
from optionsbot.universe import fetch_option_universe, prefilter, resolve_universe


def asset(sym, tradable=True, attrs=("has_options",)):
    return NS(symbol=sym, tradable=tradable, attributes=list(attrs))


def bars_df(spec, n=260, seed=0, noise=0.0):
    """spec: {symbol: (price, volume)} -> MultiIndex bars frame like alpaca returns."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    frames = []
    for sym, (price, vol) in spec.items():
        close = price * (1 + rng.normal(0, noise, n))
        df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                           "volume": vol, "vwap": close, "trade_count": 100.0}, index=idx)
        df.index = pd.MultiIndex.from_product([[sym], idx], names=["symbol", "timestamp"])
        frames.append(df)
    return pd.concat(frames)


class FakeStock:
    def __init__(self, spec, fail_chunks=0):
        self.spec, self.calls, self.fail = spec, [], fail_chunks

    def get_stock_bars(self, req):
        syms = req.symbol_or_symbols
        self.calls.append(list(syms))
        if self.fail:
            self.fail -= 1
            raise RuntimeError("rate limited")
        days = (pd.Timestamp.today().date() - pd.Timestamp(req.start).date()).days
        df = bars_df({s: self.spec[s] for s in syms if s in self.spec}, n=max(1, int(days * 5 / 7)))
        return NS(df=df)


def clients(assets, spec, fail_chunks=0):
    stock = FakeStock(spec, fail_chunks)
    trading = NS(get=lambda path, params: assets if path == "/assets" else [])
    return NS(trading=trading, stock=stock, option=NS())


FAST = dataclasses.replace(SETTINGS, bar_batch=2)


def test_universe_filters_untradable_odd_symbols_and_non_option(monkeypatch):
    assets = [asset("AAA"), asset("BBB", tradable=False), asset("BRK.B"), asset("CCC", attrs=()),
              asset("DDD", attrs=("fractional_eh_enabled", "has_options"))]
    assert fetch_option_universe(clients(assets, {})) == ["AAA", "DDD"]


def test_resolve_modes_and_fallbacks(capsys):
    static = dataclasses.replace(SETTINGS, universe_mode="static")
    syms, why = resolve_universe(clients([asset("AAA")], {}), static)
    assert syms == list(SETTINGS.universe) and "static" in why

    syms, why = resolve_universe(clients([asset("AAA"), asset("BBB")], {}), SETTINGS)
    assert syms == ["AAA", "BBB"] and "2 option-enabled" in why

    capped = dataclasses.replace(SETTINGS, max_universe=1)
    assert resolve_universe(clients([asset("AAA"), asset("BBB")], {}), capped)[0] == ["AAA"]

    def boom(*a, **k):
        raise RuntimeError("down")
    c = NS(trading=NS(get=boom))
    syms, why = resolve_universe(c, SETTINGS)
    assert syms == list(SETTINGS.universe) and "unavailable" in why
    assert "WARNING" in capsys.readouterr().out
    assert resolve_universe(clients([], {}), SETTINGS)[0] == list(SETTINGS.universe)


def test_batching_and_failed_batch_is_skipped(capsys):
    spec = {s: (100, 1e6) for s in "ABCDE"}
    c = clients([], spec)
    df = get_daily_bars(c, list(spec), FAST)
    assert [len(x) for x in c.stock.calls] == [2, 2, 1]
    assert set(df.index.get_level_values(0)) == set(spec)

    c = clients([], spec, fail_chunks=3)          # first chunk fails all 3 attempts
    import optionsbot.data as d
    d.time.sleep = lambda s: None
    failed = set()
    df = get_daily_bars(c, list(spec), FAST, failed=failed)
    assert failed == {"A", "B"} and set(df.index.get_level_values(0)) == {"C", "D", "E"}


def test_prefilter_keeps_liquid_drops_rest():
    spec = {"GOOD": (100, 5e6), "CHEAP": (4, 5e6), "THIN": (100, 1e3)}
    c = clients([], spec)
    keep, dropped = prefilter(c, ["GOOD", "CHEAP", "THIN", "GONE"], FAST)
    assert keep == ["GOOD"]
    assert "below minimum" in dropped["CHEAP"]["reject_reason"] and "price" in dropped["CHEAP"]["reject_reason"]
    assert "dollar volume" in dropped["THIN"]["reject_reason"]
    assert dropped["GONE"]["reject_reason"] == "no data returned"


def test_prefilter_marks_failed_batches():
    c = clients([], {"A": (100, 5e6)}, fail_chunks=3)
    import optionsbot.data as d
    d.time.sleep = lambda s: None
    keep, dropped = prefilter(c, ["A"], FAST)
    assert keep == [] and dropped["A"]["reject_reason"] == "bars request failed"


def test_scan_logs_every_symbol_but_bars_only_for_liquid(tmp_path):
    spec = {"GOOD": (100, 5e6), "CHEAP": (4, 5e6), "THIN": (100, 1e3)}
    c = clients([asset(s) for s in spec], spec)
    log = Logbook(command="scan", settings={}, path=str(tmp_path / "t.db"))
    out = scan(c, log, FAST)
    assert out.empty                      # flat random walk: no breakout, so no contract lookups
    log.finish("ok")
    conn = sqlite3.connect(str(tmp_path / "t.db"))
    scans = dict(conn.execute("SELECT symbol, reject_reason FROM underlying_scans").fetchall())
    assert set(scans) == set(spec) and "below minimum" in scans["CHEAP"]
    assert [r[0] for r in conn.execute("SELECT DISTINCT symbol FROM underlying_bars")] == ["GOOD"]


def test_raw_asset_dicts_with_unknown_exchange():
    """alpaca-py's Asset model rejects exchanges it doesn't know (e.g. TXSE); the raw reply is used instead."""
    raw = [{"symbol": "AAA", "exchange": "TXSE", "tradable": True, "attributes": ["has_options"]},
           {"symbol": "BBB", "exchange": "NYSE", "tradable": False, "attributes": ["has_options"]},
           {"symbol": "CCC", "exchange": "NASDAQ", "tradable": True, "attributes": []},
           {"symbol": "DDD", "exchange": "OTC", "tradable": True, "attributes": ["has_options"]}]
    seen = {}

    def get(path, params):
        seen.update(path=path, **params)
        return raw
    assert fetch_option_universe(NS(trading=NS(get=get))) == ["AAA"]
    assert seen == {"path": "/assets", "status": "active", "asset_class": "us_equity", "attributes": "has_options"}  # Alpaca's exact name
