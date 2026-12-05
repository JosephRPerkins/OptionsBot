import dataclasses
import sqlite3
from datetime import date

import pandas as pd
import pytest

from optionsbot.alerts import (Notifier, describe_contract, format_daily_summary, format_error,
                               format_manage_alert, format_trade_alert, send_error, send_run_alert,
                               send_daily_summary, send_test, _split)
from optionsbot.config import ALERTS
from optionsbot.logbook import SCHEMA

TOKEN = "123456:SECRET-TOKEN"


class Fake:
    def __init__(self, fail=False, reply=None):
        self.sent, self.fail, self.reply = [], fail, reply

    def __call__(self, url, payload):
        if self.fail:
            raise RuntimeError(f"boom {url}")
        self.sent.append((url, payload))
        return self.reply or {"ok": True}


def notifier(fake=None):
    return Notifier(TOKEN, "42", fake or Fake())


def dec(**kw):
    base = dict(run_id="r1", action="BUY", symbol="AAPL", contract="AAPL260116C00150000", qty=1.0,
                limit_price=2.5, premium=250.0, submitted=1, reason="ok", id=1)
    base.update(kw)
    return base


def frame(*rows):
    return pd.DataFrame(list(rows))


def test_disabled_without_env(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    n = Notifier.from_env()
    assert not n.enabled and n.send("hi") is False


def test_send_ok_and_chunking():
    fake = Fake()
    assert notifier(fake).send("\n".join(["x" * 100] * 100))
    assert len(fake.sent) > 1 and all(len(p["text"]) <= 4000 for _, p in fake.sent)
    assert fake.sent[0][1]["chat_id"] == "42"


def test_split_long_line():
    assert all(len(p) <= 10 for p in _split("a" * 35, 10))


def test_failure_never_raises_and_redacts_token(capsys):
    assert notifier(Fake(fail=True)).send("hi") is False
    out = capsys.readouterr().out
    assert "WARNING" in out and "SECRET-TOKEN" not in out


def test_telegram_refusal_is_failure():
    assert notifier(Fake(reply={"ok": False, "description": "chat not found"})).send("hi") is False


def test_describe_contract():
    assert describe_contract("AAPL260116C00150000") == "AAPL 16 Jan 26 $150 call"
    assert describe_contract("weird") == "weird"


def test_trade_alert_sent_failed_and_dry_run():
    ctx = {"AAPL260116C00150000": {"dte": 40, "delta": 0.4, "iv": 0.3, "spread_pct": 0.05}}
    text = format_trade_alert(frame(dec()), ctx, dry_run=False)
    assert "BOUGHT" in text and "AAPL 16 Jan 26 $150 call" in text and "40 DTE" in text
    assert "failed" in format_trade_alert(frame(dec(submitted=0, reason="order failed: x")), {}, False)
    dry = frame(dec(submitted=0))
    assert format_trade_alert(dry, {}, dry_run=True) is None
    on = dataclasses.replace(ALERTS, notify_dry_run=True)
    assert "WOULD BUY" in format_trade_alert(dry, {}, True, settings=on)
    assert format_trade_alert(frame(dec(action="IGNORE", submitted=0)), {}, False) is None
    off = dataclasses.replace(ALERTS, notify_orders=False)
    assert format_trade_alert(frame(dec()), {}, False, settings=off) is None


def test_manage_alert():
    sell = dec(action="SELL", reason="take-profit (+51%)")
    assert "SELL" in format_manage_alert(frame(sell), dry_run=False)
    assert "NOT SENT" in format_manage_alert(frame(dict(sell, submitted=0)), dry_run=False)
    assert format_manage_alert(frame(dict(sell, submitted=0)), dry_run=True) is None
    assert format_manage_alert(frame(dec(action="KEEP")), dry_run=False) is None
    assert format_manage_alert(pd.DataFrame(), dry_run=False) is None


def test_error_message():
    t = format_error("trade", "ValueError: bad\nthing", "r9")
    assert "'trade' failed" in t and "r9" in t and "\n" in t and "bad thing" in t
    fake = Fake()
    send_error(notifier(fake), "trade", RuntimeError(f"url had {TOKEN}"), "r9")
    assert TOKEN not in fake.sent[0][1]["text"]
    off = dataclasses.replace(ALERTS, notify_errors=False)
    assert send_error(notifier(Fake()), "trade", RuntimeError("x"), settings=off) is None
    assert send_error(Notifier(None, None), "trade", RuntimeError("x")) is None


def test_empty_logbook_summary(tmp_path):
    db = str(tmp_path / "e.db")
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    conn.close()
    assert "Nothing recorded today" in format_daily_summary(db, date(2026, 1, 5))
    fake = Fake()
    assert send_daily_summary(notifier(fake), db, date(2026, 1, 5), True, {"not_fetched": 2})
    assert "could not be re-priced" in fake.sent[0][1]["text"]
    off = dataclasses.replace(ALERTS, notify_daily_summary=False)
    assert send_daily_summary(notifier(), db, date(2026, 1, 5), settings=off) is None


def test_run_alert_bad_db_does_not_raise(tmp_path, capsys):
    assert send_run_alert(notifier(), str(tmp_path / "missing.db"), "r", "trade", True) is None
    assert "WARNING" in capsys.readouterr().out


def test_send_test(capsys):
    assert send_test(Notifier(None, None)) is False
    assert send_test(notifier()) is True


def test_with_synthetic_logbook(tmp_path):
    from tests.synthetic_logbook import build
    db = build(str(tmp_path / "demo.db"), days=40)
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT r.run_id, r.run_date FROM runs r JOIN decisions d ON d.run_id = r.run_id "
                       "WHERE d.action = 'BUY' AND r.command = 'trade' LIMIT 1").fetchone()
    conn.close()
    assert row, "synthetic logbook should contain a buy"
    fake = Fake()
    text = send_run_alert(notifier(fake), db, row[0], "trade", True)
    assert text and "BOUGHT" in text and fake.sent
    summary = format_daily_summary(db, date.fromisoformat(row[1]))
    assert "Scan:" in summary and "Orders:" in summary
