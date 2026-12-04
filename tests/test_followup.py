import sqlite3
from datetime import date, datetime, timezone
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from optionsbot.config import FollowupSettings
from optionsbot.followup import build_followup_row, run_followup, tracking_list
from optionsbot.logbook import Logbook

TODAY = date(2024, 6, 10)            # a Monday
SEEN = "2024-06-07T15:00:00+00:00"   # the Friday the contracts were first looked at
EXP = date(2024, 7, 19)


def _occ(sym, expiry, side, strike):
    return f"{sym}{expiry:%y%m%d}{'C' if side == 'call' else 'P'}{int(strike * 1000):08d}"


def _logbook(tmp_path):
    log = Logbook(command="trade", path=str(tmp_path / "f.db"))

    def cand(contract, status, expiry=EXP, ts=SEEN, side="call", strike=150.0, sym="AAPL"):
        log.contract({"symbol": sym, "contract": contract, "side": side, "strike": strike,
                      "expiry": expiry, "spot": 150.0, "bid": 2.0, "ask": 2.2, "mid": 2.1,
                      "iv": 0.30, "delta": 0.5, "status": status, "ts": ts})

    c = {k: _occ("AAPL", EXP, "call", 150 + i) for i, k in enumerate("ABCDEFHI")}
    for k in "ABCD":
        cand(c[k], "selected")
    cand(c["E"], "passed_not_selected")
    cand(c["F"], "rejected")                                   # never followed
    cand(c["H"], "selected")                                   # already followed today
    cand(c["I"], "selected", ts="2024-01-02T15:00:00+00:00")   # first seen too long ago
    old = _occ("AAPL", date(2024, 6, 7), "call", 140)
    cand(old, "selected", expiry=date(2024, 6, 7))             # already settled
    log.decision("BUY", "ok", symbol="AAPL", contract=c["A"], submitted=True)
    log.decision("BUY", "ok", symbol="AAPL", contract=c["B"], submitted=False)
    log.decision("IGNORE", "max open positions reached", symbol="AAPL", contract=c["C"])
    log.followup({"followup_date": TODAY.isoformat(), "contract": c["H"], "status": "tracked"})
    log.followup({"followup_date": "2024-06-07", "contract": old, "status": "expired"})
    return log, c


def test_tracking_list_roles_and_exclusions(tmp_path):
    log, c = _logbook(tmp_path)
    t = tracking_list(log.path, TODAY)
    roles = dict(zip(t["contract"], t["role"]))
    assert roles == {c["A"]: "bought", c["B"]: "would_buy", c["C"]: "ignored",
                     c["D"]: "selected", c["E"]: "passed"}
    assert list(t["role"]) == ["bought", "would_buy", "ignored", "selected", "passed"]  # strongest first
    row = t[t["contract"] == c["A"]].iloc[0]
    assert row["entry_mid"] == 2.1 and row["entry_ask"] == 2.2 and row["seen_date"] == date(2024, 6, 7)
    assert row["expiry"] == EXP


def test_tracking_list_can_exclude_passed(tmp_path):
    log, c = _logbook(tmp_path)
    t = tracking_list(log.path, TODAY, FollowupSettings(include_passed=False))
    assert c["E"] not in set(t["contract"]) and c["D"] in set(t["contract"])


def test_tracking_list_empty_logbook(tmp_path):
    log = Logbook(command="scan", path=str(tmp_path / "e.db"))
    assert tracking_list(log.path, TODAY).empty


# ---- build_followup_row -------------------------------------------------------------
def _t(**over):
    base = {"contract": "AAPL240719C00150000", "symbol": "AAPL", "side": "call", "role": "bought",
            "first_seen_run_id": "r1", "first_seen_ts": pd.Timestamp(SEEN), "seen_date": date(2024, 6, 7),
            "strike": 150.0, "expiry": EXP, "entry_spot": 150.0, "entry_bid": 2.0, "entry_ask": 2.2,
            "entry_mid": 2.1, "entry_iv": 0.3, "entry_delta": 0.5}
    base.update(over)
    return base


def _snap(bid, ask, iv=0.31):
    return NS(latest_quote=NS(bid_price=bid, ask_price=ask, bid_size=3, ask_size=4),
              latest_trade=NS(price=(bid + ask) / 2, size=1), implied_volatility=iv,
              greeks=NS(delta=0.6, gamma=0.03, theta=-0.05, vega=0.1, rho=0.01))


def test_row_for_a_live_contract():
    r = build_followup_row(_t(), _snap(3.0, 3.2), 156.0, TODAY)
    assert r["status"] == "tracked" and r["mid"] == 3.1 and r["days_since_seen"] == 3 and r["dte"] == 39
    assert r["mid_return"] == pytest.approx(3.1 / 2.1 - 1, abs=1e-4)
    assert r["bid_return"] == pytest.approx(3.0 / 2.2 - 1, abs=1e-4)      # buy at ask, sell at bid
    assert r["underlying_return_dir"] == pytest.approx(0.04, abs=1e-5)
    assert r["delta"] == 0.6 and r["iv"] == 0.31


def test_put_direction_flips_underlying_sign():
    r = build_followup_row(_t(side="put"), _snap(1.0, 1.2), 156.0, TODAY)
    assert r["underlying_return_dir"] == pytest.approx(-0.04, abs=1e-5)


@pytest.mark.parametrize("snap", [None, _snap(0.0, 0.0), _snap(2.0, 1.0)])
def test_unusable_quote_is_flagged_not_guessed(snap):
    r = build_followup_row(_t(), snap, 150.0, TODAY)
    assert r["status"] == "no_quote" and "mid_return" not in r and "bid_return" not in r


@pytest.mark.parametrize("side,strike,close,expected", [
    ("call", 150.0, 160.0, 10.0), ("call", 150.0, 140.0, 0.0),
    ("put", 150.0, 140.0, 10.0), ("put", 150.0, 160.0, 0.0)])
def test_expiry_settles_to_intrinsic_value(side, strike, close, expected):
    r = build_followup_row(_t(side=side, strike=strike, expiry=TODAY), None, close, TODAY, settle_spot=close)
    assert r["status"] == "expired" and r["settle_value"] == expected
    assert r["mid_return"] == pytest.approx(expected / 2.1 - 1, abs=1e-4)
    assert r["bid_return"] == pytest.approx(expected / 2.2 - 1, abs=1e-4)


def test_expiry_without_settlement_price_returns_none():
    assert build_followup_row(_t(expiry=TODAY), None, 150.0, TODAY, settle_spot=None) is None


# ---- run_followup with fake clients -------------------------------------------------
def _bars(last_close=156.0):
    idx = pd.bdate_range("2024-05-01", "2024-06-10").tz_localize("UTC")
    close = np.linspace(140, last_close, len(idx))
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                       "volume": 5e6, "vwap": close, "trade_count": 1000.0}, index=idx)
    return pd.concat({"AAPL": df}, names=["symbol", "timestamp"])


def _clients(snaps, trading_day=True, fail_options=False, bars=None):
    calls = {"snapshots": 0}

    def get_snaps(req):
        calls["snapshots"] += 1
        if fail_options:
            raise RuntimeError("feed down")
        return {s: snaps[s] for s in req.symbol_or_symbols if s in snaps}

    return NS(
        calls=calls,
        trading=NS(get_calendar=lambda req: [NS(date=req.start)] if trading_day else []),
        stock=NS(get_stock_bars=lambda req: NS(df=bars if bars is not None else _bars())),
        option=NS(get_option_snapshots=get_snaps))


def _counts(path, table="contract_followups", where=""):
    return sqlite3.connect(path).execute(f"SELECT COUNT(*) FROM {table} {where}").fetchone()[0]


def test_run_followup_writes_rows_logs_bars_and_is_idempotent(tmp_path):
    log, c = _logbook(tmp_path)
    before = _counts(log.path)
    clients = _clients({k: _snap(3.0, 3.2) for k in c.values()})
    counts = run_followup(clients, log, today=TODAY)
    assert counts["tracked"] == 5 and counts["not_fetched"] == 0
    assert _counts(log.path) == before + 5
    assert _counts(log.path, "underlying_bars") > 20                    # underlying history extended
    rows = sqlite3.connect(log.path).execute(
        "SELECT role, status, mid_return FROM contract_followups WHERE followup_date=? AND role IS NOT NULL",
        (TODAY.isoformat(),)).fetchall()
    assert {r[0] for r in rows} == {"bought", "would_buy", "ignored", "selected", "passed"}

    again = run_followup(clients, log, today=TODAY)                      # same day, second run
    assert sum(again.values()) == 0 and _counts(log.path) == before + 5


def test_run_followup_skips_non_trading_days_unless_forced(tmp_path):
    log, c = _logbook(tmp_path)
    before = _counts(log.path)
    clients = _clients({k: _snap(3.0, 3.2) for k in c.values()}, trading_day=False)
    assert sum(run_followup(clients, log, today=TODAY).values()) == 0 and clients.calls["snapshots"] == 0
    assert run_followup(clients, log, today=TODAY, force=True)["tracked"] == 5
    assert _counts(log.path) == before + 5


def test_failed_quote_request_writes_nothing_misleading(tmp_path):
    log, _ = _logbook(tmp_path)
    before = _counts(log.path)
    counts = run_followup(_clients({}, fail_options=True), log, today=TODAY)
    assert counts["not_fetched"] == 5 and counts["tracked"] == 0 and counts["no_quote"] == 0
    assert _counts(log.path) == before                                   # picked up again next run


def test_missing_snapshot_in_a_good_response_is_no_quote(tmp_path):
    log, c = _logbook(tmp_path)
    snaps = {k: _snap(3.0, 3.2) for k in c.values() if k != c["A"]}
    counts = run_followup(_clients(snaps), log, today=TODAY)
    assert counts["no_quote"] == 1 and counts["tracked"] == 4


def test_contract_expiring_today_is_settled_once_then_dropped(tmp_path):
    log = Logbook(command="trade", path=str(tmp_path / "x.db"))
    contract = _occ("AAPL", TODAY, "call", 150)
    log.contract({"symbol": "AAPL", "contract": contract, "side": "call", "strike": 150.0, "expiry": TODAY,
                  "spot": 150.0, "bid": 2.0, "ask": 2.2, "mid": 2.1, "status": "selected", "ts": SEEN})
    clients = _clients({}, bars=_bars(last_close=156.0))
    assert run_followup(clients, log, today=TODAY)["expired"] == 1
    row = sqlite3.connect(log.path).execute(
        "SELECT status, settle_value, spot FROM contract_followups").fetchone()
    assert row[0] == "expired" and row[1] == pytest.approx(6.0) and row[2] == pytest.approx(156.0)
    assert tracking_list(log.path, date(2024, 6, 11)).empty              # never followed again


def test_expiry_before_final_bar_exists_waits(tmp_path):
    log = Logbook(command="trade", path=str(tmp_path / "w.db"))
    contract = _occ("AAPL", date(2024, 6, 11), "call", 150)
    log.contract({"symbol": "AAPL", "contract": contract, "side": "call", "strike": 150.0,
                  "expiry": date(2024, 6, 11), "spot": 150.0, "bid": 2.0, "ask": 2.2, "mid": 2.1,
                  "status": "selected", "ts": SEEN})
    counts = run_followup(_clients({}), log, today=date(2024, 6, 12))    # bars stop at the 10th
    assert counts["unsettled"] == 1 and _counts(log.path) == 0
