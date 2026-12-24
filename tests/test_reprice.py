import sqlite3
from datetime import date, timedelta
from types import SimpleNamespace as NS

import pytest

import optionsbot.manage as m
from optionsbot.logbook import Logbook

SYM = f"AAPL{(date.today() + timedelta(days=45)).strftime('%y%m%d')}C00150000"


class Broker:
    """A tiny fake Alpaca holding one position (bought at 2.00) with one open sell order."""
    def __init__(self, bid, ask, limit, ours=True, qty=3, filled=0, on_cancel="canceled"):
        cid = f"{m.EXIT_PREFIX}abc" if ours else "manual"
        self.order = NS(id="o1", symbol=SYM, side="sell", qty=str(qty), filled_qty=str(filled),
                        limit_price=str(limit), status="new", submitted_at=None, client_order_id=cid)
        self.on_cancel, self.sent, self.cancelled = on_cancel, [], []
        pos = NS(symbol=SYM, asset_class="us_option", avg_entry_price="2.00", qty=str(qty - filled),
                 qty_available="0", current_price="1", market_value="1", unrealized_pl="0", unrealized_plpc="0")
        self.option = NS(get_option_snapshot=lambda r: {SYM: NS(latest_quote=NS(bid_price=bid, ask_price=ask))})
        self.trading = NS(
            get_orders=lambda r: [self.order], get_all_positions=lambda: [pos],
            get_account=lambda: NS(equity="1", cash="1", buying_power="1", portfolio_value="1", status="ACTIVE"),
            cancel_order_by_id=self._cancel, get_order_by_id=lambda i: self.order,
            submit_order=lambda r: (self.sent.append(r), NS(id="new"))[1])

    def _cancel(self, oid):
        self.cancelled.append(oid)
        self.order.status = self.on_cancel
        if self.on_cancel == "filled":
            self.order.filled_qty = self.order.qty


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(m.time, "sleep", lambda s: None)


def run(b, tmp_path, submit=True):
    log = Logbook(command="manage", submit=submit, path=str(tmp_path / "m.db"))
    m.manage(b, submit=submit, log=log)
    return sqlite3.connect(log.path).execute("SELECT action, reason, submitted FROM decisions").fetchall()


def test_unfilled_take_profit_is_resent_at_the_bid(tmp_path):
    b = Broker(3.10, 3.30, limit=3.60)
    rows = run(b, tmp_path)
    assert b.cancelled == ["o1"] and len(b.sent) == 1
    assert b.sent[0].limit_price == 3.10 and b.sent[0].qty == 3
    assert b.sent[0].client_order_id.startswith(m.EXIT_PREFIX)
    assert rows[0][0] == "SELL" and "re-priced" in rows[0][1] and rows[0][2] == 1


def test_open_take_profit_no_longer_blocks_the_stop_loss(tmp_path):
    b = Broker(0.90, 1.00, limit=3.20)          # the week-2 bug: spiked, then collapsed below the stop
    rows = run(b, tmp_path)
    assert b.sent[0].limit_price == 0.90 and "stop-loss" in rows[0][1]


def test_still_in_profit_sells_but_out_of_profit_goes_back_to_holding(tmp_path):
    b = Broker(2.60, 2.80, limit=3.20)          # +30%: below the target, still worth taking
    run(b, tmp_path)
    assert b.sent[0].limit_price == 2.60
    b = Broker(1.70, 1.90, limit=3.20)          # -15%: neither target nor stop
    rows = run(b, tmp_path)
    assert b.cancelled == ["o1"] and not b.sent and rows[-1][0] == "CANCEL"


def test_leaves_alone_manual_orders_right_price_and_missing_quotes(tmp_path):
    for b in (Broker(0.9, 1.0, limit=3.2, ours=False), Broker(3.1, 3.3, limit=3.1), Broker(0, 0, limit=3.2)):
        rows = run(b, tmp_path)
        assert not b.cancelled and not b.sent and rows[-1][0] == "SKIP"


def test_fill_during_cancel_never_sells_twice(tmp_path):
    b = Broker(3.10, 3.30, limit=3.60, on_cancel="filled")
    rows = run(b, tmp_path)
    assert not b.sent and "filled while" in rows[0][1]


def test_unconfirmed_cancel_waits_and_partial_fill_sells_the_rest(tmp_path):
    b = Broker(3.10, 3.30, limit=3.60, on_cancel="pending_cancel")
    assert "not confirmed" in run(b, tmp_path)[0][1] and not b.sent
    b = Broker(3.10, 3.30, limit=3.60, qty=3, filled=1)
    run(b, tmp_path)
    assert b.sent[0].qty == 2


def test_dry_run_changes_nothing(tmp_path):
    b = Broker(0.90, 1.00, limit=3.20)
    rows = run(b, tmp_path, submit=False)
    assert not b.cancelled and not b.sent and rows[0][2] == 0
