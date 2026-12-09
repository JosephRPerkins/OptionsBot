"""End-of-day follow-up: record what every contract the bot looked at is worth now.

Read-only. It only reads market data; it never places or cancels an order.

Run it once a day after the US market closes:   python -m optionsbot followup

Which contracts are followed
    Every contract the screener SELECTED, plus (by default) the ones that passed the
    filters but were not selected, so the choice can later be compared with the
    alternatives. Each is followed from the day it was first selected (or first passed)
    until it expires, or max_track_days after first being seen.

    role, strongest first:
        bought     an order was sent for it
        would_buy  the risk rules approved it in a dry run
        ignored    it passed the filters but the risk rules turned it down
        selected   it was the contract picked for a signal, nothing more
        passed     it passed the filters but a different contract was picked
        sampled    research only: the near-the-money contract logged for a shadow breakout
                   (any stock, including ones the bot couldn't trade); see research.py

What is recorded each day (table contract_followups)
    bid, ask, mid, last trade, implied volatility and greeks now, the stock price now, and
    - mid_return: value now at the mid, against the mid when first seen (a paper buy at mid)
    - bid_return: value now at the bid, against the ask when first seen (buy at the ask,
      sell at the bid: the pessimistic round trip)
    - underlying_return_dir: how the stock moved, signed so positive means the call/put
      direction was right
    On expiry it records the settlement value (intrinsic value at that day's close) once,
    then stops following the contract.
"""
import sqlite3
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import FOLLOWUP, FollowupSettings
from .logbook import SCHEMA, Logbook, ensure_schema, num, raw_json

ROLE_RANK = {"bought": 0, "would_buy": 1, "ignored": 2, "selected": 3, "passed": 4, "sampled": 5}
STATUS_RANK = {"selected": 0, "passed_not_selected": 1, "sample": 2}

TRACK_COLUMNS = ["contract", "symbol", "side", "role", "first_seen_run_id", "first_seen_ts",
                 "seen_date", "strike", "expiry", "entry_spot", "entry_bid", "entry_ask",
                 "entry_mid", "entry_iv", "entry_delta"]


def market_today() -> date:
    """Today's date in New York, where the market closes."""
    return datetime.now(ZoneInfo("America/New_York")).date()


def _pos(x) -> bool:
    """True for a usable positive number."""
    try:
        return x is not None and not np.isnan(float(x)) and float(x) > 0
    except (TypeError, ValueError):
        return False


# ---- which contracts to follow ------------------------------------------------------
def tracking_list(db_path: str, today: date, cfg: FollowupSettings = FOLLOWUP) -> pd.DataFrame:
    """Contracts that still need a follow-up row today, one row each, with their entry quote."""
    conn = sqlite3.connect(db_path)
    try:
        ensure_schema(conn)
        cands = pd.read_sql_query(
            "SELECT run_id, ts, symbol, contract, side, strike, expiry, spot, bid, ask, mid, iv, delta, status "
            "FROM contract_candidates WHERE status IN ('selected', 'passed_not_selected', 'sample')", conn)
        dec = pd.read_sql_query(
            "SELECT contract, action, submitted FROM decisions "
            "WHERE action IN ('BUY', 'IGNORE') AND contract IS NOT NULL", conn)
        done = pd.read_sql_query("SELECT contract, followup_date, status FROM contract_followups", conn)
    finally:
        conn.close()

    if cands.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS)

    cands["first_ts"] = pd.to_datetime(cands["ts"], errors="coerce", utc=True)
    cands = cands.dropna(subset=["first_ts", "contract"])
    if not cfg.include_passed:
        cands = cands[cands["status"] != "passed_not_selected"]
    if not cfg.include_samples:
        cands = cands[cands["status"] != "sample"]

    selected = set(cands.loc[cands["status"] == "selected", "contract"])
    passed = set(cands.loc[cands["status"] == "passed_not_selected", "contract"])
    bought = set(dec[(dec["action"] == "BUY") & (dec["submitted"] == 1)]["contract"])
    would_buy = set(dec[(dec["action"] == "BUY") & (dec["submitted"] != 1)]["contract"])
    ignored = set(dec[dec["action"] == "IGNORE"]["contract"])

    def role(c: str) -> str:
        if c in bought:
            return "bought"
        if c in would_buy:
            return "would_buy"
        if c in ignored:
            return "ignored"
        if c in selected:
            return "selected"
        return "passed" if c in passed else "sampled"

    # Entry quote: the first time it was selected, else the first time it merely passed
    first = (cands.assign(_passed_only=cands["status"].map(STATUS_RANK))
             .sort_values(["_passed_only", "first_ts"])
             .drop_duplicates("contract", keep="first"))
    first["expiry_d"] = pd.to_datetime(first["expiry"], errors="coerce").dt.date
    first["seen_date"] = first["first_ts"].dt.date
    first = first[first["expiry_d"].notna()]
    first = first[first["seen_date"].map(lambda d: 0 <= (today - d).days <= cfg.max_track_days)]

    settled = set(done.loc[done["status"] == "expired", "contract"])
    followed_today = set(done.loc[done["followup_date"] == today.isoformat(), "contract"])
    first = first[~first["contract"].isin(settled | followed_today)]
    if first.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS)

    out = pd.DataFrame({
        "contract": first["contract"], "symbol": first["symbol"], "side": first["side"],
        "role": first["contract"].map(role), "first_seen_run_id": first["run_id"],
        "first_seen_ts": first["first_ts"], "seen_date": first["seen_date"],
        "strike": first["strike"], "expiry": first["expiry_d"],
        "entry_spot": first["spot"], "entry_bid": first["bid"], "entry_ask": first["ask"],
        "entry_mid": first["mid"], "entry_iv": first["iv"], "entry_delta": first["delta"],
    })
    out["_rank"] = out["role"].map(ROLE_RANK)
    return out.sort_values(["_rank", "first_seen_ts"]).drop(columns="_rank").reset_index(drop=True)


# ---- valuing one contract -----------------------------------------------------------
def _g(obj, name):
    return getattr(obj, name, None) if obj is not None else None


def build_followup_row(t: dict, snap, spot: Optional[float], today: date,
                       settle_spot: Optional[float] = None) -> Optional[dict]:
    """One contract_followups row, or None when an expired contract can't be settled yet.

    t is a row of tracking_list as a dict. snap is the Alpaca option snapshot (or None).
    settle_spot is the stock's close on the expiry date, when that is known.
    """
    expiry, side = t["expiry"], t["side"]
    sign = 1 if side == "call" else -1
    row = {
        "followup_date": today.isoformat(), "contract": t["contract"], "symbol": t["symbol"],
        "side": side, "role": t["role"], "first_seen_run_id": t["first_seen_run_id"],
        "first_seen_ts": t["first_seen_ts"], "days_since_seen": (today - t["seen_date"]).days,
        "dte": (expiry - today).days, "strike": t["strike"], "expiry": expiry,
        "entry_spot": t["entry_spot"], "entry_bid": t["entry_bid"], "entry_ask": t["entry_ask"],
        "entry_mid": t["entry_mid"], "entry_iv": t["entry_iv"], "entry_delta": t["entry_delta"],
        "spot": spot,
    }

    if expiry <= today:
        if settle_spot is None:
            return None
        k = float(t["strike"])
        intrinsic = max(settle_spot - k, 0.0) if side == "call" else max(k - settle_spot, 0.0)
        row.update(status="expired", spot=settle_spot, settle_value=round(intrinsic, 4))
        value_mid = value_bid = intrinsic
    else:
        quote, trade, greeks = _g(snap, "latest_quote"), _g(snap, "latest_trade"), _g(snap, "greeks")
        bid, ask = num(_g(quote, "bid_price")), num(_g(quote, "ask_price"))
        row.update(
            bid=bid, ask=ask, bid_size=num(_g(quote, "bid_size")), ask_size=num(_g(quote, "ask_size")),
            last_trade_price=num(_g(trade, "price")), last_trade_size=num(_g(trade, "size")),
            iv=num(_g(snap, "implied_volatility")), delta=num(_g(greeks, "delta")),
            gamma=num(_g(greeks, "gamma")), theta=num(_g(greeks, "theta")),
            vega=num(_g(greeks, "vega")), rho=num(_g(greeks, "rho")),
            raw_json=raw_json({"snapshot": snap}) if snap is not None else None)
        if _pos(bid) and _pos(ask) and ask >= bid:
            row.update(status="tracked", mid=round((bid + ask) / 2, 4))
            value_mid, value_bid = row["mid"], bid
        else:
            row["status"] = "no_quote"
            value_mid = value_bid = None

    if value_mid is not None and _pos(t["entry_mid"]):
        row["mid_return"] = round(value_mid / float(t["entry_mid"]) - 1, 4)
    if value_bid is not None and _pos(t["entry_ask"]):
        row["bid_return"] = round(value_bid / float(t["entry_ask"]) - 1, 4)
    if _pos(spot) and _pos(t["entry_spot"]):
        row["underlying_return_dir"] = round(sign * (float(spot) / float(t["entry_spot"]) - 1), 5)
    return row


# ---- market data helpers ------------------------------------------------------------
def _bar_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize()


def close_on_or_before(df: pd.DataFrame, day: date):
    """(bar date, close) of the last daily bar on or before day, else (None, None)."""
    dates = _bar_dates(df)
    pos = np.flatnonzero(dates <= pd.Timestamp(day))
    if len(pos) == 0:
        return None, None
    return dates[pos[-1]].date(), float(df["close"].iloc[pos[-1]])


def is_trading_day(clients, day: date) -> bool:
    """True if the market had a session on day. If the calendar can't be read, assume yes."""
    try:
        from alpaca.trading.requests import GetCalendarRequest
        cal = clients.trading.get_calendar(GetCalendarRequest(start=day, end=day))
        return any(getattr(c, "date", None) == day for c in cal)
    except Exception as e:
        print(f"Could not read the market calendar ({e}); carrying on as if the market was open.")
        return True


def _fetch_bars(clients, symbols: List[str], start: date) -> Dict[str, pd.DataFrame]:
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    df = clients.stock.get_stock_bars(StockBarsRequest(
        symbol_or_symbols=list(symbols), timeframe=TimeFrame.Day, start=start)).df
    if df is None or df.empty:
        return {}
    have = set(df.index.get_level_values(0))
    return {s: df.loc[s] for s in symbols if s in have}


# ---- the end-of-day job -------------------------------------------------------------
def run_followup(clients, log: Logbook, cfg: FollowupSettings = FOLLOWUP,
                 today: Optional[date] = None, force: bool = False) -> Dict[str, int]:
    """Re-price every contract still being followed and log one row each.

    Skips non-trading days unless force is set. Safe to run twice on the same day: a contract
    that already has a row for today is left alone.
    """
    today = today or market_today()
    counts = {"tracked": 0, "no_quote": 0, "expired": 0, "unsettled": 0, "not_fetched": 0}

    if not force and not is_trading_day(clients, today):
        print(f"{today} was not a trading day: nothing to follow up. (Use --force to run anyway.)")
        return counts

    todo = tracking_list(log.path, today, cfg)
    if todo.empty:
        print("No contracts to follow up today.")
        return counts
    print(f"Following up {len(todo)} contracts "
          f"({', '.join(f'{n} {r}' for r, n in todo['role'].value_counts().items())}).")

    symbols = sorted(todo["symbol"].unique())
    bars = _fetch_bars(clients, symbols, todo["seen_date"].min() - timedelta(days=7))
    spots, last_bar = {}, {}
    for sym, df in bars.items():
        log.bars(sym, df)
        last_bar[sym], spots[sym] = close_on_or_before(df, today)

    rows = todo.to_dict("records")
    live = [r["contract"] for r in rows if r["expiry"] > today]
    snaps, fetched = {}, set()
    for i in range(0, len(live), cfg.snapshot_batch):
        chunk = live[i:i + cfg.snapshot_batch]
        try:
            from alpaca.data.requests import OptionSnapshotRequest
            snaps.update(clients.option.get_option_snapshot(OptionSnapshotRequest(symbol_or_symbols=chunk)) or {})
            fetched.update(chunk)
        except Exception as e:
            print(f"WARNING: could not fetch quotes for {len(chunk)} contracts: {e}. "
                  "They will be picked up on the next run.")

    for r in rows:
        sym, expiry = r["symbol"], r["expiry"]
        if expiry > today:
            if r["contract"] not in fetched:
                counts["not_fetched"] += 1
                continue
            out = build_followup_row(r, snaps.get(r["contract"]), spots.get(sym), today)
        else:
            settle = None
            df = bars.get(sym)
            if df is not None and _bar_dates(df).max().date() >= expiry:
                settle = close_on_or_before(df, expiry)[1]
            out = build_followup_row(r, None, spots.get(sym), today, settle)
            if out is None:
                counts["unsettled"] += 1
                continue
        log.followup(out)
        counts[out["status"]] += 1

    summary = ", ".join(f"{n} {k}" for k, n in counts.items() if n)
    print(f"Follow-up logged: {summary or 'nothing'}")
    return counts
