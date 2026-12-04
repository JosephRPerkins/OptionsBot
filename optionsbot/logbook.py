"""SQLite logbook: every data point read, and every action taken or skipped.

One database file (default data/optionsbot.db, override with OPTIONSBOT_DB). Each run of
the bot gets a run_id, and every row links back to it. The data folder is git-ignored
because it holds account balances and positions.

Tables
    runs                 one row per run: command, settings in force, status
    account_snapshots    equity, cash, buying power at the time of the run
    underlying_bars      daily OHLCV for every symbol scanned (de-duplicated by day)
    underlying_scans     indicators and the pass/fail reason for EVERY symbol scanned
    contract_candidates  EVERY option contract considered, with quotes, greeks and why
                         it was selected or rejected
    decisions            BUY / IGNORE / SELL / KEEP / CANCEL / SKIP, with reason and
                         whether an order was actually sent
    position_snapshots   option positions held, marked to the bid/ask
    order_snapshots      open orders at the time of the run
    contract_followups   end-of-day re-pricing of every contract the bot looked at, from
                         first sighting until expiry (what it was WORTH afterwards)

A logging failure prints a warning and never stops a trading run.
"""
import csv
import json
import math
import os
import sqlite3
import uuid
from dataclasses import asdict
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_DB = "data/optionsbot.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_at TEXT, finished_at TEXT, run_date TEXT,
    command TEXT, submit INTEGER, paper INTEGER, status TEXT, error TEXT,
    settings_json TEXT
);
CREATE TABLE IF NOT EXISTS account_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT,
    equity REAL, cash REAL, buying_power REAL, portfolio_value REAL,
    account_status TEXT, raw_json TEXT
);
CREATE TABLE IF NOT EXISTS underlying_bars (
    symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL,
    volume REAL, vwap REAL, trade_count REAL, PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS underlying_scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, symbol TEXT,
    bars INTEGER, price REAL, volume_last REAL, avg_volume_20d REAL,
    avg_dollar_volume REAL, sma50 REAL, sma200 REAL, prior_high REAL, prior_low REAL,
    ret_5d REAL, ret_20d REAL, rsi14 REAL, realised_vol REAL,
    passed_liquidity INTEGER, breakout_side TEXT, signal TEXT, reject_reason TEXT,
    contract_result TEXT
);
CREATE TABLE IF NOT EXISTS contract_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, symbol TEXT,
    contract TEXT, side TEXT, strike REAL, expiry TEXT, dte INTEGER, spot REAL,
    bid REAL, ask REAL, mid REAL, spread_pct REAL, bid_size REAL, ask_size REAL,
    last_trade_price REAL, last_trade_size REAL, open_interest REAL, close_price REAL,
    iv REAL, iv_rv REAL, delta REAL, gamma REAL, theta REAL, vega REAL, rho REAL,
    status TEXT, reject_reason TEXT, raw_json TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, action TEXT,
    symbol TEXT, contract TEXT, qty REAL, limit_price REAL, premium REAL,
    reason TEXT, submitted INTEGER, order_id TEXT
);
CREATE TABLE IF NOT EXISTS position_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, contract TEXT,
    underlying TEXT, qty REAL, avg_entry REAL, current_price REAL, market_value REAL,
    unrealized_pl REAL, unrealized_plpc REAL, bid REAL, ask REAL, dte INTEGER,
    raw_json TEXT
);
CREATE TABLE IF NOT EXISTS order_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, order_id TEXT,
    contract TEXT, side TEXT, qty REAL, filled_qty REAL, limit_price REAL,
    order_status TEXT, submitted_at TEXT, raw_json TEXT
);
CREATE TABLE IF NOT EXISTS contract_followups (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, followup_date TEXT,
    contract TEXT, symbol TEXT, side TEXT, role TEXT, status TEXT,
    first_seen_run_id TEXT, first_seen_ts TEXT, days_since_seen INTEGER, dte INTEGER,
    strike REAL, expiry TEXT,
    entry_spot REAL, entry_bid REAL, entry_ask REAL, entry_mid REAL, entry_iv REAL,
    entry_delta REAL,
    spot REAL, bid REAL, ask REAL, mid REAL, bid_size REAL, ask_size REAL,
    last_trade_price REAL, last_trade_size REAL, iv REAL, delta REAL, gamma REAL,
    theta REAL, vega REAL, rho REAL, settle_value REAL,
    mid_return REAL, bid_return REAL, underlying_return_dir REAL, raw_json TEXT
);
"""

TABLES = [
    "runs", "account_snapshots", "underlying_bars", "underlying_scans",
    "contract_candidates", "decisions", "position_snapshots", "order_snapshots",
    "contract_followups",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean(value):
    """Make a value safe for SQLite: enums, dates, NaN and bools."""
    if value is None:
        return None
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):  # numpy scalars
        try:
            return clean(value.item())
        except Exception:
            pass
    return value


def num(value) -> Optional[float]:
    """Parse numbers that Alpaca sometimes returns as strings."""
    try:
        return None if value is None else clean(float(value))
    except (TypeError, ValueError):
        return None


def to_dict(obj) -> Optional[dict]:
    """Best-effort conversion of an SDK object to a plain dict."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    for name in ("model_dump", "dict"):
        fn = getattr(obj, name, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    try:
        return dict(vars(obj))
    except TypeError:
        return {"value": str(obj)}


def raw_json(obj) -> Optional[str]:
    d = to_dict(obj)
    return None if d is None else json.dumps(d, default=str)


class Logbook:
    def __init__(self, command: str = "", submit: bool = False, paper: bool = True,
                 settings: Optional[dict] = None, path: Optional[str] = None):
        self.path = path or os.environ.get("OPTIONSBOT_DB", DEFAULT_DB)
        self.run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        self._cols_cache = {}
        self.conn = None
        try:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.path)
            self.conn.executescript(SCHEMA)
            self._insert("runs", {
                "run_id": self.run_id, "started_at": now_iso(),
                "run_date": datetime.now(timezone.utc).date().isoformat(),
                "command": command, "submit": submit, "paper": paper, "status": "running",
                "settings_json": json.dumps(settings or {}, default=str),
            })
        except Exception as e:
            self._warn("could not open logbook", e)

    # ---- plumbing ---------------------------------------------------------------
    @staticmethod
    def _warn(what: str, err: Exception) -> None:
        print(f"WARNING: {what}: {err}. Continuing without logging this item.")

    def _cols(self, table: str):
        if table not in self._cols_cache:
            rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
            self._cols_cache[table] = [r[1] for r in rows]
        return self._cols_cache[table]

    def _insert(self, table: str, row: dict, replace: bool = False) -> None:
        if self.conn is None:
            return
        cols = [c for c in self._cols(table) if c in row and c != "id"]
        sql = (f"INSERT {'OR REPLACE ' if replace else ''}INTO {table} ({', '.join(cols)}) "
               f"VALUES ({', '.join('?' for _ in cols)})")
        self.conn.execute(sql, [clean(row[c]) for c in cols])
        self.conn.commit()

    def _safe_insert(self, table: str, row: dict, **kw) -> None:
        try:
            self._insert(table, {"run_id": self.run_id, "ts": now_iso(), **row}, **kw)
        except Exception as e:
            self._warn(f"could not log to {table}", e)

    # ---- what was read ----------------------------------------------------------
    def account(self, acct) -> None:
        d = to_dict(acct) or {}
        self._safe_insert("account_snapshots", {
            "equity": num(d.get("equity")), "cash": num(d.get("cash")),
            "buying_power": num(d.get("buying_power")),
            "portfolio_value": num(d.get("portfolio_value")),
            "account_status": d.get("status"), "raw_json": raw_json(acct),
        })

    def bars(self, symbol: str, df) -> None:
        if self.conn is None:
            return
        try:
            rows = []
            for idx, r in df.iterrows():
                day = idx.date().isoformat() if hasattr(idx, "date") else str(idx)
                rows.append((symbol, day, num(r.get("open")), num(r.get("high")),
                             num(r.get("low")), num(r.get("close")), num(r.get("volume")),
                             num(r.get("vwap")), num(r.get("trade_count"))))
            self.conn.executemany(
                "INSERT OR REPLACE INTO underlying_bars VALUES (?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()
        except Exception as e:
            self._warn(f"could not log bars for {symbol}", e)

    def underlying_scan(self, row: dict) -> None:
        self._safe_insert("underlying_scans", row)

    def contract(self, row: dict) -> None:
        self._safe_insert("contract_candidates", row)

    def positions(self, positions: Iterable, quotes: Optional[dict] = None, today=None) -> None:
        from .exits import expiry_of
        from .risk import underlying_of
        quotes = quotes or {}
        today = today or date.today()
        for p in positions:
            sym = p.symbol
            exp = expiry_of(sym)
            bid, ask = quotes.get(sym, (None, None))
            self._safe_insert("position_snapshots", {
                "contract": sym, "underlying": underlying_of(sym),
                "qty": num(getattr(p, "qty", None)),
                "avg_entry": num(getattr(p, "avg_entry_price", None)),
                "current_price": num(getattr(p, "current_price", None)),
                "market_value": num(getattr(p, "market_value", None)),
                "unrealized_pl": num(getattr(p, "unrealized_pl", None)),
                "unrealized_plpc": num(getattr(p, "unrealized_plpc", None)),
                "bid": num(bid), "ask": num(ask),
                "dte": (exp - today).days if exp else None, "raw_json": raw_json(p),
            })

    def orders(self, orders: Iterable) -> None:
        for o in orders:
            self._safe_insert("order_snapshots", {
                "order_id": str(getattr(o, "id", "")), "contract": getattr(o, "symbol", None),
                "side": getattr(o, "side", None), "qty": num(getattr(o, "qty", None)),
                "filled_qty": num(getattr(o, "filled_qty", None)),
                "limit_price": num(getattr(o, "limit_price", None)),
                "order_status": getattr(o, "status", None),
                "submitted_at": getattr(o, "submitted_at", None), "raw_json": raw_json(o),
            })

    def followup(self, row: dict) -> None:
        self._safe_insert("contract_followups", row)

    # ---- what was done ----------------------------------------------------------
    def decision(self, action: str, reason: str, symbol: Optional[str] = None,
                 contract: Optional[str] = None, qty=None, limit_price=None,
                 premium=None, submitted: bool = False, order_id=None) -> None:
        """action is one of BUY, IGNORE, SELL, KEEP, CANCEL, SKIP."""
        self._safe_insert("decisions", {
            "action": action, "symbol": symbol, "contract": contract, "qty": qty,
            "limit_price": limit_price, "premium": premium, "reason": reason,
            "submitted": submitted, "order_id": str(order_id) if order_id else None,
        })

    def finish(self, status: str = "ok", error: Optional[str] = None) -> None:
        if self.conn is None:
            return
        try:
            self.conn.execute(
                "UPDATE runs SET finished_at=?, status=?, error=? WHERE run_id=?",
                (now_iso(), status, error, self.run_id))
            self.conn.commit()
        except Exception as e:
            self._warn("could not close run", e)


def settings_snapshot() -> dict:
    from .config import EXITS, RISK, SETTINGS
    return {"settings": asdict(SETTINGS), "risk": asdict(RISK), "exits": asdict(EXITS)}


def export_csv(out_dir: Optional[str] = None, on_date: Optional[str] = None,
               path: Optional[str] = None) -> Path:
    """Write every table to CSV for analysis. Optionally only one run date (YYYY-MM-DD)."""
    db = path or os.environ.get("OPTIONSBOT_DB", DEFAULT_DB)
    if not Path(db).exists():
        raise FileNotFoundError(f"No logbook at {db}. Run the bot first.")
    out = Path(out_dir or f"data/exports/{on_date or 'all'}")
    out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    try:
        conn.executescript(SCHEMA)  # logbooks made before a table existed still export
        for table in TABLES:
            sql, params = f"SELECT * FROM {table}", ()
            if on_date and table == "runs":
                sql, params = f"{sql} WHERE run_date = ?", (on_date,)
            elif on_date and table != "underlying_bars":
                sql = f"{sql} WHERE run_id IN (SELECT run_id FROM runs WHERE run_date = ?)"
                params = (on_date,)
            cur = conn.execute(sql, params)
            with open(out / f"{table}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow([d[0] for d in cur.description])
                w.writerows(cur.fetchall())
    finally:
        conn.close()
    return out
