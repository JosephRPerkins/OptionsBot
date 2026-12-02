from types import SimpleNamespace as NS

from optionsbot.config import RiskSettings
from optionsbot.risk import (
    Exposure, evaluate, exposure_from, limit_price_from, underlying_of,
)

RISK = RiskSettings(
    max_premium_per_trade=300, max_contracts_per_trade=2,
    max_total_premium=1000, max_open_positions=3, max_new_trades_per_run=2,
)
EMPTY = Exposure(0, 0.0, frozenset())
SYM = "AAPL250117C00150000"


def test_underlying_parsing():
    assert underlying_of(SYM) == "AAPL"
    assert underlying_of("BRK.B250117P00400000") == "BRK.B"
    assert underlying_of("AAPL") is None


def test_limit_is_mid_and_never_above_ask():
    assert limit_price_from(1.00, 1.10) == 1.05
    assert limit_price_from(1.00, 1.00) == 1.00


def test_approves_and_sizes_within_per_trade_budget():
    d = evaluate(SYM, 1.40, 1.60, EMPTY, 0, RISK)  # mid 1.50 -> 150/contract
    assert d.approved and d.qty == 2 and d.premium == 300.0


def test_per_trade_cap_limits_quantity():
    d = evaluate(SYM, 2.40, 2.60, EMPTY, 0, RISK)  # 250/contract, budget 300 -> 1
    assert d.approved and d.qty == 1 and d.premium == 250.0


def test_rejects_when_one_contract_too_expensive():
    d = evaluate(SYM, 3.90, 4.10, EMPTY, 0, RISK)  # 400/contract > 300
    assert not d.approved and "costs" in d.reason


def test_total_premium_cap():
    exp = Exposure(1, 900.0, frozenset({"MSFT"}))  # only 100 left
    d = evaluate(SYM, 1.40, 1.60, exp, 0, RISK)  # 150/contract
    assert not d.approved


def test_max_open_positions():
    exp = Exposure(3, 100.0, frozenset({"A", "B", "C"}))
    assert not evaluate(SYM, 1.0, 1.1, exp, 0, RISK).approved


def test_max_trades_per_run():
    assert not evaluate(SYM, 1.0, 1.1, EMPTY, 2, RISK).approved


def test_no_double_up_on_same_underlying():
    exp = Exposure(1, 100.0, frozenset({"AAPL"}))
    d = evaluate(SYM, 1.0, 1.1, exp, 0, RISK)
    assert not d.approved and "AAPL" in d.reason


def test_bad_symbol_rejected():
    assert not evaluate("AAPL", 1.0, 1.1, EMPTY, 0, RISK).approved


def test_exposure_counts_option_positions_and_open_buy_orders_only():
    positions = [
        NS(symbol="MSFT250117C00400000", asset_class="us_option", avg_entry_price="2.00", qty="1"),
        NS(symbol="TSLA", asset_class="us_equity", avg_entry_price="200", qty="10"),
    ]
    orders = [
        NS(symbol="NVDA250117C00500000", side="buy", qty="1", limit_price="3.00"),
        NS(symbol="AMD250117P00100000", side="sell", qty="1", limit_price="1.00"),
    ]
    e = exposure_from(positions, orders)
    assert e.open_positions == 2
    assert e.committed_premium == 500.0
    assert e.underlyings == frozenset({"MSFT", "NVDA"})
