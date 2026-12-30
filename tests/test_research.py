import sqlite3
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from optionsbot import research
from optionsbot.alerts import format_daily_summary
from optionsbot.config import RESEARCH, SETTINGS
from optionsbot.earnings import fetch_earnings, next_earnings, sync_earnings
from optionsbot.fills import build_closed_trades, sync_fills
from optionsbot.followup import tracking_list
from optionsbot.logbook import Logbook, ensure_schema
from optionsbot.signals import analyse_stock_detailed

TODAY = date(2026, 12, 9)


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    """Price requests count back from 'today', so today must match the test prices."""
    import optionsbot.data as D

    class Frozen(date):
        @classmethod
        def today(cls):
            return TODAY
    monkeypatch.setattr(D, "date", Frozen)



# ---- helpers ------------------------------------------------------------------------
def series(closes, end=TODAY, vol=2e6, last_vol=None):
    idx = pd.bdate_range(end=pd.Timestamp(end), periods=len(closes))
    c = np.asarray(closes, float)
    v = np.full(len(c), vol)
    if last_vol:
        v[-1] = last_vol
    return pd.DataFrame({"open": c * 0.99, "high": c * 1.01, "low": c * 0.98, "close": c, "volume": v,
                         "vwap": c, "trade_count": 100.0}, index=idx)


def trend_then_breakout(start, n=260, up=True):
    c = start * np.exp(np.linspace(0, 0.4 if up else -0.4, n))
    c[-1] = c[-2] * (1.06 if up else 0.94)
    return c


def multi(frames: dict) -> pd.DataFrame:
    out = []
    for sym, df in frames.items():
        d = df.copy()
        d.index = pd.MultiIndex.from_product([[sym], d.index.tz_localize("America/New_York").tz_convert("UTC")],
                                             names=["symbol", "timestamp"])
        out.append(d)
    return pd.concat(out)


class Stock:
    def __init__(self, frames):
        self.frames, self.requests = frames, []

    def get_stock_bars(self, req):
        self.requests.append((list(req.symbol_or_symbols), req.start))
        start = pd.Timestamp(req.start)
        part = {s: f[f.index >= start] for s, f in self.frames.items() if s in req.symbol_or_symbols}
        part = {s: f for s, f in part.items() if len(f)}
        return NS(df=multi(part) if part else pd.DataFrame())


def logbook(tmp_path, name="r.db"):
    return Logbook(command="collect", settings={}, path=str(tmp_path / name))


# ---- indicators ---------------------------------------------------------------------
def test_breakout_matches_trading_signal():
    rng = np.random.default_rng(3)
    for k in range(40):
        drift = rng.normal(0, 0.003)
        c = 50 * np.exp(np.cumsum(rng.normal(drift, 0.02, 300)))
        df = series(c)
        _, rec = analyse_stock_detailed(df, SETTINGS)
        assert research.indicators(df).iloc[-1]["breakout_side"] == rec["breakout_side"]


def test_indicator_values():
    df = series([10.0] * 30 + [11.0], last_vol=6e6)
    last = research.indicators(df).iloc[-1]
    assert last["ret_1d"] == pytest.approx(0.1)
    assert last["gap_pct"] == pytest.approx(11 * 0.99 / 10 - 1)
    assert last["rel_volume"] == pytest.approx(3.0)
    assert last["range_break"] == "up" and last["prior_high"] == 10.0
    assert research.price_band(4) == "0-5" and research.price_band(30) == "25-50" and research.price_band(500) == "100+"


def test_scan_rows_now_carry_volatility_measures():
    _, rec = analyse_stock_detailed(series(trend_then_breakout(50), last_vol=8e6), SETTINGS)
    assert rec["rel_volume"] == pytest.approx(4.0) and rec["gap_pct"] is not None and rec["atr_pct"] > 0


# ---- schema migration -----------------------------------------------------------------
def test_old_logbook_gets_new_columns(tmp_path):
    db = str(tmp_path / "old.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE contract_candidates (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, contract TEXT)")
    conn.commit()
    ensure_schema(conn)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(contract_candidates)")}
    assert {"source", "passed_filters", "earnings_before_expiry", "status"} <= cols
    assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'shadow_signals'").fetchone()


# ---- prices, shadow, context ------------------------------------------------------------
def frames_fixture():
    return {
        "BIG": series(trend_then_breakout(80), vol=3e6),                  # liquid call breakout
        "CHEAP": series(trend_then_breakout(3), vol=4e6, last_vol=2e7),   # cheap call breakout, volume spike
        "DOWN": series(trend_then_breakout(60, up=False)),                # put breakout
        "FLAT": series([20.0] * 260),
        "SPY": series(np.linspace(400, 450, 260), vol=8e7),
        "VIXY": series(np.linspace(20, 15, 260)),
    }


def test_collect_prices_backfills_then_updates(tmp_path):
    fr = frames_fixture()
    clients = NS(stock=Stock(fr))
    log = logbook(tmp_path)
    s1 = research.collect_prices(clients, log, list(fr), TODAY)
    assert s1["backfilled"] == len(fr) and s1["rows"] > 1000
    s2 = research.collect_prices(clients, log, list(fr), TODAY)
    assert s2["updated"] == len(fr) and s2["backfilled"] == 0 and s2["rows"] < 100
    n = sqlite3.connect(log.path).execute("SELECT COUNT(*) FROM underlying_bars").fetchone()[0]
    assert n == sum(len(f[f.index >= pd.Timestamp(TODAY - timedelta(days=RESEARCH.backfill_days))]) for f in fr.values())
    last = sqlite3.connect(log.path).execute("SELECT MAX(date) FROM underlying_bars").fetchone()[0]
    assert last == TODAY.isoformat()


def test_shadow_scan_and_context(tmp_path):
    fr = frames_fixture()
    log = logbook(tmp_path)
    research.collect_prices(NS(stock=Stock(fr)), log, list(fr), TODAY)
    shadow, ctx = research.shadow_scan(log, ["BIG", "CHEAP", "DOWN", "FLAT"], TODAY,
                                       earnings={"BIG": "2026-12-20"})
    by = shadow.set_index("symbol")
    assert set(by.index) == {"BIG", "CHEAP", "DOWN", "FLAT"}           # context ETFs aren't shadow rows
    assert by.loc["BIG", "breakout_side"] == "call" and by.loc["BIG", "would_trade"]
    assert by.loc["CHEAP", "breakout_side"] == "call" and not by.loc["CHEAP", "would_trade"]
    assert by.loc["CHEAP", "price_band"] == "0-5" and by.loc["CHEAP", "rel_volume"] == pytest.approx(5.0)
    assert by.loc["DOWN", "breakout_side"] == "put"
    assert by.loc["BIG", "days_to_earnings"] == 11
    assert set(ctx) == {"SPY", "VIXY"}

    row = research.market_context(log, shadow, ctx)
    assert row["call_breakouts"] == 2 and row["put_breakouts"] == 1 and row["spy_above_sma50"]
    stored = sqlite3.connect(log.path).execute("SELECT COUNT(*) FROM shadow_signals").fetchone()[0]
    assert stored == 4
    research.shadow_scan(log, ["BIG", "CHEAP", "DOWN", "FLAT"], TODAY)  # same day again: replaced, not duplicated
    assert sqlite3.connect(log.path).execute("SELECT COUNT(*) FROM shadow_signals").fetchone()[0] == 4


# ---- option sampling -----------------------------------------------------------------------
def occ(sym, exp, side, strike):
    return f"{sym}{exp:%y%m%d}{side[0].upper()}{int(round(strike * 1000)):08d}"


def chain_clients(spot_by_sym, quoted=True):
    def get_option_contracts(req):
        sym = req.underlying_symbols[0]
        side = "call" if "call" in str(req.type).lower() else "put"
        spot = spot_by_sym[sym]
        out = []
        for dte in (35, 49):
            exp = TODAY + timedelta(days=dte)
            for k in (0.95, 1.0, 1.05):
                out.append(NS(symbol=occ(sym, exp, side, round(spot * k, 1)), strike_price=round(spot * k, 1),
                              expiration_date=exp, open_interest=500, close_price=1.0))
        return NS(option_contracts=out)

    def get_option_snapshot(req):
        if not quoted:
            return {}
        return {s: NS(latest_quote=NS(bid_price=0.95, ask_price=1.0, bid_size=5, ask_size=5),
                      latest_trade=NS(price=0.97, size=1), greeks=NS(delta=0.5, gamma=0.1, theta=-0.01, vega=0.1, rho=0.01),
                      implied_volatility=0.5) for s in req.symbol_or_symbols}
    return NS(trading=NS(get_option_contracts=get_option_contracts), option=NS(get_option_snapshot=get_option_snapshot))


def test_sample_options_logs_chain_and_followup_tracks_sample(tmp_path):
    fr = frames_fixture()
    log = logbook(tmp_path)
    research.collect_prices(NS(stock=Stock(fr)), log, list(fr), TODAY)
    shadow, _ = research.shadow_scan(log, ["BIG", "CHEAP", "DOWN", "FLAT"], TODAY)
    spots = dict(zip(shadow["symbol"], shadow["close"]))
    stats = research.sample_options(chain_clients(spots), log, shadow, TODAY, pause=0)
    assert stats["stocks"] == 3 and stats["sampled"] == 3 and stats["contracts"] == 18
    conn = sqlite3.connect(log.path)
    rows = pd.read_sql_query("SELECT * FROM contract_candidates", conn)
    assert set(rows["source"]) == {"sample"} and (rows["status"] == "sample").sum() == 3
    pick = rows[(rows["symbol"] == "CHEAP") & (rows["status"] == "sample")].iloc[0]
    assert pick["dte"] == 35 and abs(pick["strike"] - spots["CHEAP"]) < 0.06
    notes = dict(conn.execute("SELECT symbol, option_sample FROM shadow_signals").fetchall())
    assert notes["CHEAP"].startswith("sampled") and notes["FLAT"] is None
    todo = tracking_list(log.path, date.today())   # rows are stamped with the real clock
    assert len(todo) == 3 and set(todo["role"]) == {"sampled"}


def test_unquoted_chain_has_no_pick(tmp_path):
    fr = frames_fixture()
    log = logbook(tmp_path)
    research.collect_prices(NS(stock=Stock(fr)), log, list(fr), TODAY)
    shadow, _ = research.shadow_scan(log, ["BIG"], TODAY)
    stats = research.sample_options(chain_clients({"BIG": shadow["close"].iloc[0]}, quoted=False), log, shadow, TODAY, pause=0)
    assert stats["sampled"] == 0 and stats["contracts"] == 6


# ---- fills ---------------------------------------------------------------------------------
C = "AAPL270115C00150000"


def orders_df(rows):
    base = {"order_id": None, "symbol": C, "side": "buy", "filled_qty": 0, "filled_avg_price": None,
            "limit_price": None, "filled_at": None, "updated_at": None, "submitted_at": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def acts_df(rows):
    base = {"activity_type": None, "symbol": C, "qty": None, "net_amount": None, "transaction_time": None, "activity_date": None}
    return pd.DataFrame([{**base, **r} for r in rows]) if rows else pd.DataFrame(columns=list(base))


def test_fifo_sell_expiry_fees_and_slippage():
    o = orders_df([
        {"order_id": "b1", "filled_qty": 3, "filled_avg_price": 1.00, "limit_price": 1.02, "filled_at": "2026-12-01T15:00:00Z"},
        {"order_id": "s1", "side": "sell", "filled_qty": 2, "filled_avg_price": 1.50, "limit_price": 1.48, "filled_at": "2026-12-03T15:00:00Z"},
        {"order_id": "x", "side": "buy", "filled_qty": 0, "filled_avg_price": None},          # never filled: ignored
        {"order_id": "stk", "symbol": "AAPL", "filled_qty": 10, "filled_avg_price": 150},    # stock order: ignored
    ])
    a = acts_df([{"activity_type": "OPEXP", "qty": -1, "activity_date": "2027-01-15", "transaction_time": "2027-01-15T21:00:00Z"},
                 {"activity_type": "FEE", "net_amount": -0.30}])
    t = build_closed_trades(o, a)
    sold = [x for x in t if x["exit_kind"] == "sold"][0]
    exp = [x for x in t if x["exit_kind"] == "expired"][0]
    assert sold["qty"] == 2 and sold["entry_slippage"] == pytest.approx(-0.02) and sold["exit_slippage"] == pytest.approx(0.02)
    assert sold["fees"] == pytest.approx(0.2) and sold["pnl"] == pytest.approx(100 - 0.2)
    assert sold["holding_days"] == pytest.approx(2.0)
    assert exp["qty"] == 1 and exp["pnl"] == pytest.approx(-100 - 0.1) and exp["pnl_pct"] < -1


def test_exercise_uses_intrinsic_and_open_lots_kept():
    o = orders_df([{"order_id": "b1", "filled_qty": 2, "filled_avg_price": 2.0, "filled_at": "2026-12-01T15:00:00Z"}])
    a = acts_df([{"activity_type": "OPEXC", "qty": 1, "activity_date": "2027-01-15", "transaction_time": "2027-01-15T21:00:00Z"}])
    t = build_closed_trades(o, a, close_lookup=lambda sym, day: 155.0)
    ex = [x for x in t if x["exit_kind"] == "exercised"][0]
    assert ex["exit_price"] == pytest.approx(5.0) and ex["pnl"] == pytest.approx(300)
    assert [x["exit_kind"] for x in t].count("open") == 1


def test_sync_fills_with_fake_alpaca(tmp_path):
    t0 = datetime(2026, 12, 8, 15, tzinfo=timezone.utc)
    orders = [NS(id="b1", client_order_id="c", symbol=C, asset_class="us_option", side="buy", order_type="limit",
                 type="limit", time_in_force="day", qty="1", filled_qty="1", limit_price="2.00", filled_avg_price="1.98",
                 status="filled", created_at=t0, submitted_at=t0, filled_at=t0, canceled_at=None, expired_at=None,
                 failed_at=None, updated_at=t0, position_intent="buy_to_open"),
              NS(id="s1", client_order_id="d", symbol=C, asset_class="us_option", side="sell", order_type="limit",
                 type="limit", time_in_force="day", qty="1", filled_qty="1", limit_price="3.00", filled_avg_price="3.00",
                 status="filled", created_at=t0, submitted_at=t0, filled_at=datetime(2026, 12, 9, 15, tzinfo=timezone.utc),
                 canceled_at=None, expired_at=None, failed_at=None, updated_at=t0, position_intent="sell_to_close")]
    pages = [[{"id": f"a{i}", "activity_type": "FILL", "symbol": C, "transaction_time": "2026-12-08T15:00:00Z"} for i in range(100)],
             [{"id": "fee1", "activity_type": "FEE", "symbol": C, "net_amount": "-0.05", "date": "2026-12-09"}]]
    calls = []

    def get(path, params):
        calls.append(params)
        return pages[len(calls) - 1]
    clients = NS(trading=NS(get_orders=lambda req: orders, get=get))
    log = logbook(tmp_path)
    stats = sync_fills(clients, log, TODAY)
    assert stats["orders"] == 2 and stats["activities"] == 101 and stats["closed"] == 1
    assert calls[1]["page_token"] == "a99"
    assert stats["realised_today"] == pytest.approx(102 - 0.05)
    sync_fills(clients.__class__(trading=NS(get_orders=lambda req: orders, get=lambda p, q: [])), log, TODAY)
    assert sqlite3.connect(log.path).execute("SELECT COUNT(*) FROM closed_trades").fetchone()[0] == 1  # rebuilt, not doubled


def test_sync_fills_survives_alpaca_errors(tmp_path, capsys):
    def boom(*a, **k):
        raise RuntimeError("down")
    stats = sync_fills(NS(trading=NS(get_orders=boom, get=boom)), logbook(tmp_path), TODAY)
    assert stats["orders"] == 0 and capsys.readouterr().out.count("WARNING") == 2


# ---- earnings ----------------------------------------------------------------------------------
def test_earnings_chunked_stored_and_looked_up(tmp_path):
    urls = []

    def get(url):
        urls.append(url)
        return {"earningsCalendar": [{"symbol": "AAPL", "date": "2026-12-20", "hour": "amc", "epsEstimate": 1.2},
                                     {"symbol": "MSFT", "date": "2026-12-02"}, {"symbol": None}]}
    log = logbook(tmp_path)
    out = sync_earnings(log, TODAY, token="SECRET", get=get)
    assert out["rows"] == 2 and len(urls) == len(range(0, 7 + 60 + 1, 7))
    assert next_earnings(log.path, TODAY) == {"AAPL": "2026-12-20"}
    assert len(fetch_earnings("t", TODAY, TODAY + timedelta(days=13), get=lambda u: {})) == 0


def test_earnings_off_without_key_and_hides_token(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    assert sync_earnings(logbook(tmp_path), TODAY) is None

    def get(url):
        raise RuntimeError(f"bad url {url}")
    sync_earnings(logbook(tmp_path, "b.db"), TODAY, token="SECRET", get=get)
    assert "SECRET" not in capsys.readouterr().out


# ---- whole run + summary ---------------------------------------------------------------------------
def test_run_research_end_to_end_and_summary(tmp_path, monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    fr = frames_fixture()
    assets = [NS(symbol=s, tradable=True, attributes=["has_options"]) for s in ("BIG", "CHEAP", "DOWN", "FLAT")]
    spots = {s: f["close"].iloc[-1] for s, f in fr.items()}
    ch = chain_clients(spots)

    def fail_orders(req):
        raise RuntimeError("orders down")
    clients = NS(stock=Stock(fr), option=ch.option,
                 trading=NS(get_option_contracts=ch.trading.get_option_contracts, get_orders=fail_orders,
                            get=lambda p, q: assets if p == "/assets" else []))
    monkeypatch.setattr(research.time, "sleep", lambda s: None)
    log = logbook(tmp_path)
    out = research.run_research(clients, log, TODAY)
    assert out["shadow"] == 4 and out["options"]["sampled"] == 3 and out["errors"] == []
    log.finish("ok")
    conn = sqlite3.connect(log.path)
    conn.execute("UPDATE runs SET run_date = ?", (TODAY.isoformat(),))
    conn.commit()
    text = format_daily_summary(log.path, TODAY)
    assert "Research: 4 stocks · 2 call / 1 put breakouts (1 under $10, 2 tradable) · 3 options sampled" in text
    assert "Market: SPY" in text and "above 50-day" in text


def test_a_failing_step_does_not_stop_the_rest(tmp_path, monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    fr = frames_fixture()

    def boom(*a, **k):
        raise RuntimeError("down")
    monkeypatch.setattr(research, "sample_options", boom)
    clients = NS(stock=Stock(fr), option=NS(), trading=NS(get_orders=boom, get=lambda p, q: [] if p == "/assets" else boom()))
    out = research.run_research(clients, logbook(tmp_path), TODAY)
    assert out["errors"] == ["options"] and out["shadow"] > 0 and out["fills"] is not None


def test_snapshots_requested_in_batches_of_100():
    from optionsbot.contracts import get_snapshots
    sizes = []

    def snap(req):
        sizes.append(len(req.symbol_or_symbols))
        return {x: x for x in req.symbol_or_symbols}
    out = get_snapshots(NS(option=NS(get_option_snapshot=snap)), [f"S{i}" for i in range(250)])
    assert sizes == [100, 100, 50] and len(out) == 250


# ---- split adjustment ------------------------------------------------------------------------
def test_bars_requested_split_adjusted():
    from optionsbot.data import get_daily_bars
    seen = []

    def bars(req):
        seen.append(req.adjustment)
        return NS(df=pd.DataFrame())
    get_daily_bars(NS(stock=NS(get_stock_bars=bars)), ["AAA"], SETTINGS)
    assert str(getattr(seen[0], "value", seen[0])) == "split"


def test_split_since_last_update_refetches_history(tmp_path):
    fr = frames_fixture()
    log = logbook(tmp_path)
    stock = Stock(fr)
    research.collect_prices(NS(stock=stock), log, list(fr), TODAY)
    # BIG does a 4-for-1 split: Alpaca now returns its WHOLE history divided by 4
    fr["BIG"] = fr["BIG"].assign(**{c: fr["BIG"][c] / 4 for c in ("open", "high", "low", "close", "vwap")})
    stats = research.collect_prices(NS(stock=stock), log, list(fr), TODAY)
    assert stats["resplit"] == 1
    conn = sqlite3.connect(log.path)
    stored = pd.read_sql_query("SELECT date, close FROM underlying_bars WHERE symbol='BIG' ORDER BY date", conn)
    expect = fr["BIG"]["close"]
    assert stored["close"].iloc[0] == pytest.approx(expect.iloc[-len(stored)])   # old history rescaled too
    assert stored["close"].iloc[-1] == pytest.approx(expect.iloc[-1])
    assert research.collect_prices(NS(stock=stock), log, list(fr), TODAY)["resplit"] == 0


def test_rebuild_prices_rescores_days_and_keeps_notes(tmp_path, monkeypatch):
    fr = frames_fixture()
    assets = [{"symbol": s, "tradable": True, "attributes": ["has_options"]} for s in ("BIG", "CHEAP", "DOWN", "FLAT")]
    clients = NS(stock=Stock(fr), trading=NS(get=lambda p, q: assets))
    log = logbook(tmp_path)
    research.collect_prices(clients, log, list(fr), TODAY)
    research.shadow_scan(log, ["BIG", "CHEAP", "DOWN", "FLAT"], TODAY)
    log.conn.execute("UPDATE shadow_signals SET option_sample = 'sampled X' WHERE symbol = 'BIG'")
    log.conn.commit()
    log.conn.execute("UPDATE underlying_bars SET close = close * 10 WHERE symbol = 'CHEAP'")   # corrupt it
    log.conn.commit()
    stats = research.rebuild_prices(clients, log, TODAY)
    conn = sqlite3.connect(log.path)
    assert stats["rescored_days"] == 1
    assert conn.execute("SELECT option_sample FROM shadow_signals WHERE symbol='BIG'").fetchone()[0] == "sampled X"
    close = conn.execute("SELECT close FROM underlying_bars WHERE symbol='CHEAP' ORDER BY date DESC").fetchone()[0]
    assert close == pytest.approx(fr["CHEAP"]["close"].iloc[-1])
    assert conn.execute("SELECT COUNT(*) FROM market_context").fetchone()[0] == 1
