from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as NS

from optionsbot.config import ExitSettings
from optionsbot.exits import evaluate_exit, expiry_of, stale_buy_orders

CFG = ExitSettings(take_profit_pct=0.5, stop_loss_pct=0.5, min_dte=7, stale_order_minutes=60)
SYM = "AAPL250117C00150000"   # expires 2025-01-17
FAR = date(2024, 12, 1)       # 47 DTE
NEAR = date(2025, 1, 14)      # 3 DTE


def test_expiry_parsing():
    assert expiry_of(SYM) == date(2025, 1, 17)
    assert expiry_of("AAPL") is None
    assert expiry_of("AAPL251399C00150000") is None  # invalid month/day


def test_take_profit_sells_at_mid():
    d = evaluate_exit(SYM, 2.00, 3.10, 3.30, FAR, CFG)  # bid +55%
    assert d.sell and "take-profit" in d.reason and d.limit_price == 3.20


def test_stop_loss_sells_at_bid():
    d = evaluate_exit(SYM, 2.00, 0.90, 1.10, FAR, CFG)  # bid -55%
    assert d.sell and "stop-loss" in d.reason and d.limit_price == 0.90


def test_holds_inside_the_band():
    d = evaluate_exit(SYM, 2.00, 2.20, 2.40, FAR, CFG)
    assert not d.sell and d.reason.startswith("hold")


def test_time_exit_near_expiry_even_if_flat():
    d = evaluate_exit(SYM, 2.00, 2.00, 2.20, NEAR, CFG)
    assert d.sell and "DTE" in d.reason and d.limit_price == 2.00


def test_near_expiry_without_quote_does_not_guess():
    d = evaluate_exit(SYM, 2.00, None, None, NEAR, CFG)
    assert not d.sell and "manually" in d.reason


def test_no_quote_far_from_expiry_holds():
    assert not evaluate_exit(SYM, 2.00, 0, 0, FAR, CFG).sell


def test_crossed_quote_is_unusable():
    assert not evaluate_exit(SYM, 2.00, 3.0, 2.0, FAR, CFG).sell


def test_stale_orders_only_old_buys():
    now = datetime(2024, 12, 1, 15, 0, tzinfo=timezone.utc)
    orders = [
        NS(id="old-buy", side="buy", submitted_at=now - timedelta(minutes=90)),
        NS(id="new-buy", side="buy", submitted_at=now - timedelta(minutes=10)),
        NS(id="old-sell", side="sell", submitted_at=now - timedelta(minutes=90)),
        NS(id="naive-old-buy", side="buy", submitted_at=(now - timedelta(minutes=61)).replace(tzinfo=None)),
        NS(id="no-time", side="buy", submitted_at=None),
    ]
    ids = {o.id for o in stale_buy_orders(orders, now, CFG)}
    assert ids == {"old-buy", "naive-old-buy"}
