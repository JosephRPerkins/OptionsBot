import sqlite3
from datetime import date
from types import SimpleNamespace as NS

import pandas as pd

from optionsbot import research
from optionsbot.intraday import market_is_open, run_intraday
from test_research import TODAY, Stock, chain_clients, frames_fixture, logbook


def setup(tmp_path):
    fr = frames_fixture()
    log = logbook(tmp_path)
    research.collect_prices(NS(stock=Stock(fr)), log, list(fr), TODAY)
    shadow, _ = research.shadow_scan(log, ["BIG", "CHEAP", "DOWN"], TODAY)
    ch = chain_clients(dict(zip(shadow["symbol"], shadow["close"])))
    research.sample_options(ch, log, shadow, TODAY, pause=0)
    return log, ch


def test_quotes_every_followed_contract_when_open(tmp_path):
    log, ch = setup(tmp_path)
    clients = NS(option=ch.option, trading=NS(get_clock=lambda: NS(is_open=True)))
    stats = run_intraday(clients, log, date.today())
    assert stats == {"tracked": 3, "quoted": 3}
    q = pd.read_sql_query("SELECT * FROM intraday_quotes", sqlite3.connect(log.path))
    assert len(q) == 3 and (q["spread_pct"].round(4) == round(0.05 / 0.975, 4)).all()
    assert set(q["role"]) == {"sampled"} and q["entry_spot"].notna().all()


def test_skips_when_closed_unless_forced(tmp_path, capsys):
    log, ch = setup(tmp_path)
    closed = NS(option=ch.option, trading=NS(get_clock=lambda: NS(is_open=False)))
    assert run_intraday(closed, log, date.today())["quoted"] == 0
    assert "Market is closed" in capsys.readouterr().out
    assert run_intraday(closed, log, date.today(), force=True)["quoted"] == 3


def test_clock_error_is_not_fatal():
    def boom():
        raise RuntimeError("down")
    assert market_is_open(NS(trading=NS(get_clock=boom))) is None
