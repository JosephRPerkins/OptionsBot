import dataclasses
import sqlite3
from datetime import date
from types import SimpleNamespace as NS

import pandas as pd

from optionsbot.alerts import format_daily_summary
from optionsbot.config import RiskSettings
from optionsbot.logbook import SCHEMA
from optionsbot.orders import load_exposure, plan_trades
from optionsbot.risk import Exposure, evaluate

SYM = "AAPL250117C00150000"
RISK = RiskSettings()          # 1.5% per trade, 10% total, fixed $300 / $1,000 fallbacks, no contract cap


def test_limits_scale_with_equity():
    assert RISK.limits(71_000) == (1065.0, 7100.0)
    assert RISK.limits(100_000) == (1500.0, 10000.0)


def test_limits_fall_back_when_equity_unknown_or_bad():
    for eq in (None, 0, -5):
        assert RISK.limits(eq) == (300.0, 1000.0)


def test_zero_percent_means_fixed_dollars():
    r = dataclasses.replace(RISK, max_premium_pct_per_trade=0, max_total_premium_pct=0)
    assert r.limits(71_000) == (300.0, 1000.0)


def test_contract_too_big_for_old_cap_now_fits():
    # mid 4.50 -> $450 a contract: rejected under the fixed $300, approved under 1.5% of $71k
    old = evaluate(SYM, 4.40, 4.60, Exposure(0, 0.0, frozenset()), 0, RISK)
    new = evaluate(SYM, 4.40, 4.60, Exposure(0, 0.0, frozenset(), 71_000), 0, RISK)
    assert not old.approved and new.approved and new.qty == 2 and new.premium == 900.0


def test_per_trade_limit_binds_quantity_and_total_room_binds_too():
    # $450 a contract: 1.5% of $20k = $300 per trade, so none; of $71k and $7,050 already in, room is $50
    assert not evaluate(SYM, 4.40, 4.60, Exposure(0, 0.0, frozenset(), 20_000), 0, RISK).approved
    d = evaluate(SYM, 4.40, 4.60, Exposure(1, 7050.0, frozenset({"X"}), 71_000), 0, RISK)
    assert not d.approved and "only 50.00 left under the total premium limit of 7100.00" in d.reason
    d = evaluate(SYM, 11.40, 11.60, Exposure(0, 0.0, frozenset(), 71_000), 0, RISK)
    assert not d.approved and "above the per-trade limit of 1065.00" in d.reason


def test_plan_trades_keeps_equity_and_running_total():
    cands = pd.DataFrame([
        {"symbol": "AAPL", "contract": SYM, "bid": 4.4, "ask": 4.6},
        {"symbol": "MSFT", "contract": "MSFT250117C00300000", "bid": 4.4, "ask": 4.6},
    ])
    plans = plan_trades(cands, Exposure(0, 0.0, frozenset(), 71_000), RISK)
    assert [p["decision"].approved for p in plans] == [True, True]
    assert sum(p["decision"].premium for p in plans) == 1800.0


def fake_trading(account):
    def get_account():
        if isinstance(account, Exception):
            raise account
        return account
    return NS(get_all_positions=lambda: [], get_orders=lambda req: [], get_account=get_account)


def test_load_exposure_reads_equity():
    e = load_exposure(NS(trading=fake_trading(NS(equity="71000.5"))))
    assert e.equity == 71000.5


def test_load_exposure_falls_back_if_account_unreadable(capsys):
    e = load_exposure(NS(trading=fake_trading(RuntimeError("down"))))
    assert e.equity is None and "fixed dollar limits" in capsys.readouterr().out


def test_daily_summary_shows_cash_and_buying_power(tmp_path):
    db = str(tmp_path / "s.db")
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    conn.execute("INSERT INTO runs (run_id, run_date, command) VALUES ('r1', '2026-01-05', 'followup')")
    conn.execute("INSERT INTO account_snapshots (run_id, ts, equity, cash, buying_power) "
                 "VALUES ('r1', '2026-01-05T21:00:00', 71000, 45000.4, 90000)")
    conn.commit()
    conn.close()
    text = format_daily_summary(db, date(2026, 1, 5))
    assert "Equity $71,000 · cash $45,000 · buying power $90,000" in text


def test_no_fixed_contract_cap_quantity_from_budget():
    # $50 a contract, $1,065 per trade at $71k -> 21 contracts
    d = evaluate(SYM, 0.49, 0.51, Exposure(0, 0.0, frozenset(), 71_000), 0, RISK)
    assert d.approved and d.qty == 21 and d.premium == 1050.0


def test_optional_contract_ceiling_still_works():
    r = dataclasses.replace(RISK, max_contracts_per_trade=5)
    assert evaluate(SYM, 0.49, 0.51, Exposure(0, 0.0, frozenset(), 71_000), 0, r).qty == 5


def test_position_count_only_limited_by_money():
    # 20 small positions worth $2,000 in total: plenty of room left under 10% of $71k
    assert evaluate(SYM, 0.49, 0.51, Exposure(20, 2000.0, frozenset(), 71_000), 0, RISK).approved
    # but once the 10% is used, nothing more
    assert not evaluate(SYM, 0.49, 0.51, Exposure(5, 7100.0, frozenset(), 71_000), 0, RISK).approved


def test_optional_position_ceiling_still_works():
    r = dataclasses.replace(RISK, max_open_positions=7)
    assert not evaluate(SYM, 0.49, 0.51, Exposure(7, 0.0, frozenset(), 71_000), 0, r).approved
