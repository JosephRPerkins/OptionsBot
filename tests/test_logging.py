import sqlite3
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from optionsbot.config import SETTINGS
from optionsbot.contracts import evaluate_contracts
from optionsbot.logbook import TABLES, Logbook, export_csv
from optionsbot.signals import analyse_stock_detailed

TODAY = date(2024, 12, 1)


def frame(prices, volume=5_000_000):
    idx = pd.date_range(end="2024-11-29", periods=len(prices), freq="B")
    return pd.DataFrame({"open": prices, "high": prices, "low": prices, "close": prices,
                         "volume": volume, "vwap": prices, "trade_count": 1000}, index=idx)


def test_detailed_signal_records_indicators_and_reasons():
    sig, rec = analyse_stock_detailed(frame(np.linspace(50, 150, 300)), SETTINGS)
    assert sig.side == "call" and rec["signal"] == "call" and rec["passed_liquidity"]
    assert rec["rsi14"] is not None and rec["sma50"] > rec["sma200"]

    sig, rec = analyse_stock_detailed(frame(np.full(300, 100.0)), SETTINGS)
    assert sig is None and "no breakout" in rec["reject_reason"]

    sig, rec = analyse_stock_detailed(frame(np.linspace(50, 150, 300), volume=100), SETTINGS)
    assert sig is None and rec["breakout_side"] == "call" and "dollar volume" in rec["reject_reason"]

    sig, rec = analyse_stock_detailed(frame(np.linspace(50, 150, 50)), SETTINGS)
    assert sig is None and "insufficient history" in rec["reject_reason"]


def _contract(symbol, strike):
    return NS(symbol=symbol, strike_price=str(strike), expiration_date=TODAY + timedelta(days=40),
              open_interest="500", close_price="1.0")


def _snap(bid, ask, iv=0.30):
    return NS(latest_quote=NS(bid_price=bid, ask_price=ask, bid_size=10, ask_size=12),
              latest_trade=NS(price=(bid + ask) / 2, size=3), implied_volatility=iv,
              greeks=NS(delta=0.5, gamma=0.05, theta=-0.04, vega=0.1, rho=0.01))


def test_every_contract_is_recorded_with_status_and_reason():
    contracts = [_contract("A1", 100), _contract("A2", 101), _contract("A3", 102),
                 _contract("A4", 103), _contract("A5", 104)]
    snaps = {
        "A1": _snap(1.00, 1.04),               # tight spread, closest -> selected
        "A2": _snap(1.00, 1.06),               # passes, not best
        "A3": _snap(0.50, 1.50),               # wide spread
        "A4": _snap(1.00, 1.05, iv=0.80),      # IV/RV too high
        # A5 has no snapshot
    }
    rows = evaluate_contracts(contracts, snaps, "AAPL", "call", 100.0, 0.30, SETTINGS, TODAY)
    by = {r["contract"]: r for r in rows}
    assert len(rows) == 5
    assert by["A1"]["status"] == "selected"
    assert by["A2"]["status"] == "passed_not_selected"
    assert by["A3"]["status"] == "rejected" and "wide spread" in by["A3"]["reject_reason"]
    assert by["A4"]["status"] == "rejected" and "IV/RV" in by["A4"]["reject_reason"]
    assert by["A5"]["status"] == "rejected" and "no quote" in by["A5"]["reject_reason"]
    assert by["A1"]["delta"] == 0.5 and by["A1"]["dte"] == 40 and by["A1"]["bid_size"] == 10


def test_logbook_roundtrip_and_export(tmp_path):
    db = str(tmp_path / "t.db")
    log = Logbook(command="trade", submit=False, paper=True, settings={"x": 1}, path=db)
    log.bars("AAPL", frame(np.linspace(50, 60, 5)))
    log.bars("AAPL", frame(np.linspace(50, 60, 5)))  # repeat must not duplicate
    sig, rec = analyse_stock_detailed(frame(np.linspace(50, 150, 300)), SETTINGS)
    log.underlying_scan({"symbol": "AAPL", **rec, "contract_result": "selected X"})
    log.account({"equity": "100000", "cash": "50000", "buying_power": "200000", "status": "ACTIVE"})
    log.contract({"symbol": "AAPL", "contract": "A1", "status": "selected", "bid": float("nan")})
    log.positions([NS(symbol="AAPL250117C00150000", qty="1", avg_entry_price="2.0",
                      current_price="2.5", market_value="250", unrealized_pl="50",
                      unrealized_plpc="0.25")], {"AAPL250117C00150000": (2.4, 2.6)}, TODAY)
    log.orders([NS(id="o1", symbol="AAPL250117C00150000", side="buy", qty="1", filled_qty="0",
                   limit_price="2.0", status="new", submitted_at=datetime.now(timezone.utc))])
    log.decision("BUY", "ok", symbol="AAPL", contract="A1", qty=1, limit_price=1.0, premium=100.0)
    log.decision("IGNORE", "max open positions reached", symbol="MSFT", contract="M1")
    log.finish("ok")

    c = sqlite3.connect(db)
    q = lambda sql: c.execute(sql).fetchall()
    assert q("SELECT COUNT(*) FROM underlying_bars")[0][0] == 5
    assert q("SELECT status FROM runs")[0][0] == "ok"
    assert q("SELECT equity FROM account_snapshots")[0][0] == 100000.0
    assert q("SELECT bid FROM contract_candidates")[0][0] is None  # NaN stored as NULL
    assert q("SELECT dte, bid FROM position_snapshots")[0] == (47, 2.4)
    assert q("SELECT order_id, side FROM order_snapshots")[0] == ("o1", "buy")
    assert sorted(r[0] for r in q("SELECT action FROM decisions")) == ["BUY", "IGNORE"]
    assert q("SELECT rsi14 FROM underlying_scans")[0][0] is not None
    c.close()

    out = export_csv(out_dir=str(tmp_path / "x"), path=db)
    names = {p.name for p in out.iterdir()}
    assert "decisions.csv" in names and "contract_candidates.csv" in names
    assert {n[:-4] for n in names} == set(TABLES)


def test_logging_failure_never_raises(tmp_path):
    log = Logbook(command="scan", path=str(tmp_path / "ok.db"))
    log.conn.close()                      # break the connection on purpose
    log.decision("BUY", "should not raise", symbol="AAPL")
    log.contract({"symbol": "AAPL"})
    log.finish("ok")

    bad = Logbook(command="scan", path=str(tmp_path))   # a directory, not a file
    bad.decision("BUY", "should not raise")
    bad.finish("ok")


def test_trade_decisions_logged_as_buy_and_ignore(tmp_path):
    import sqlite3
    import pandas as pd
    from optionsbot.config import RiskSettings
    from optionsbot.orders import plan_trades
    from optionsbot.risk import Exposure
    from optionsbot.screener import log_plans

    risk = RiskSettings(max_new_trades_per_run=1)
    cands = pd.DataFrame([
        {"symbol": "AAPL", "contract": "AAPL250117C00150000", "bid": 1.4, "ask": 1.6},
        {"symbol": "MSFT", "contract": "MSFT250117C00400000", "bid": 1.4, "ask": 1.6},
    ])
    plans = plan_trades(cands, Exposure(0, 0.0, frozenset()), risk)
    log = Logbook(command="trade", path=str(tmp_path / "d.db"))
    log_plans(log, plans, {"AAPL250117C00150000": "ord-1"}, True)
    rows = sqlite3.connect(log.path).execute(
        "SELECT action, symbol, submitted, order_id, reason FROM decisions ORDER BY id").fetchall()
    assert rows[0] == ("BUY", "AAPL", 1, "ord-1", "ok")
    assert rows[1][:3] == ("IGNORE", "MSFT", 0) and "max new trades" in rows[1][4]


def test_manage_logs_positions_orders_and_every_decision(tmp_path):
    import sqlite3
    import optionsbot.manage as m

    exp = (date.today() + timedelta(days=45)).strftime("%y%m%d")
    near = (date.today() + timedelta(days=3)).strftime("%y%m%d")
    tp, sl, hold, expiring = (f"AAPL{exp}C00150000", f"MSFT{exp}C00400000",
                              f"AMD{exp}C00100000", f"NVDA{near}C00500000")
    pos = lambda s, entry: NS(symbol=s, asset_class="us_option", avg_entry_price=str(entry),
                              qty="1", qty_available="1", current_price="1", market_value="1",
                              unrealized_pl="0", unrealized_plpc="0")
    positions = [pos(tp, 2.0), pos(sl, 2.0), pos(hold, 2.0), pos(expiring, 2.0)]
    now = datetime.now(timezone.utc)
    open_orders = [NS(id="old", symbol=f"GOOG{exp}C00100000", side="buy", qty="1",
                      limit_price="1.0", filled_qty="0", status="new",
                      submitted_at=now - timedelta(hours=3))]
    q = lambda b, a: NS(latest_quote=NS(bid_price=b, ask_price=a))
    snaps = {tp: q(3.1, 3.3), sl: q(0.9, 1.1), hold: q(2.0, 2.2), expiring: q(2.0, 2.2)}
    sent, cancelled = [], []
    trading = NS(
        get_orders=lambda r: open_orders, get_all_positions=lambda: positions,
        get_account=lambda: NS(equity="1", cash="1", buying_power="1", portfolio_value="1", status="ACTIVE"),
        cancel_order_by_id=lambda i: cancelled.append(i),
        submit_order=lambda r: (sent.append(r.symbol), NS(id=f"s{len(sent)}"))[1])
    clients = NS(trading=trading, option=NS(get_option_snapshots=lambda r: snaps))

    log = Logbook(command="manage", submit=True, path=str(tmp_path / "m.db"))
    m.manage(clients, submit=True, log=log)
    c = sqlite3.connect(log.path)
    actions = dict(c.execute("SELECT contract, action FROM decisions").fetchall())
    assert actions[tp] == "SELL" and actions[sl] == "SELL" and actions[expiring] == "SELL"
    assert actions[hold] == "KEEP" and actions[f"GOOG{exp}C00100000"] == "CANCEL"
    assert sorted(sent) == sorted([tp, sl, expiring]) and cancelled == ["old"]
    assert c.execute("SELECT COUNT(*) FROM decisions WHERE submitted=1").fetchone()[0] == 4
    assert c.execute("SELECT COUNT(*) FROM position_snapshots").fetchone()[0] == 4
    assert c.execute("SELECT COUNT(*) FROM order_snapshots").fetchone()[0] == 1
    assert c.execute("SELECT bid FROM position_snapshots WHERE contract=?", (tp,)).fetchone()[0] == 3.1
