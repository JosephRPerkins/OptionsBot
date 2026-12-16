"""End-of-day research collection. Read-only: it never places, changes or cancels an order,
and it does not change what the bot trades. It only records data for later analysis.

Steps (each one is independent: if one fails, the rest still run)
    1. prices     keep a local daily price history for every option-enabled stock (fetches only
                  the new days; the first run backfills ~400 days)
    2. shadow     compute indicators and the breakout signal for EVERY stock, cheap and thinly
                  traded ones included, and record whether the bot could actually have traded it
    3. context    market trend (SPY, QQQ, IWM, DIA, VIXY) and breadth across all stocks
    4. earnings   upcoming earnings dates (only if FINNHUB_API_KEY is set)
    5. options    for stocks with a shadow breakout, sample the near-the-money option chain, so we
                  learn what a small account could have bought; the chosen contract is then
                  followed daily like the bot's own picks
    6. fills      every order with its fill price, account activity (fees, expiries), and option
                  round trips rebuilt into closed_trades with P&L and slippage
"""
import gc
import sqlite3
import time
from datetime import date, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import RESEARCH, SETTINGS, ResearchSettings, Settings
from .data import get_daily_bars
from .logbook import Logbook, ensure_schema


# ---- indicators ------------------------------------------------------------------------
def _labels(a, a_label, b, b_label) -> pd.Series:
    """Label rows a_label where a, b_label where b, else None (kept as None, not NaN)."""
    out = pd.Series([None] * len(a), index=a.index, dtype=object)
    out[b.fillna(False).astype(bool)] = b_label
    out[a.fillna(False).astype(bool)] = a_label
    return out


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Daily indicators for one stock. df: columns open/high/low/close/volume, sorted by date.

    The breakout rule is the same as the trading signal (signals.py): close above the prior
    20-day high with close > SMA50 > SMA200 is a call; the mirror image is a put."""
    o, h, l, c, v = (df[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    prev = c.shift(1)
    out = pd.DataFrame(index=df.index)
    out["close"], out["open"], out["high"], out["low"], out["volume"] = c, o, h, l, v
    out["ret_1d"] = c / prev - 1
    out["ret_5d"] = c / c.shift(5) - 1
    out["ret_20d"] = c / c.shift(20) - 1
    out["gap_pct"] = o / prev - 1
    out["avg_volume_20d"] = v.shift(1).rolling(20).mean()            # the 20 days BEFORE today
    out["rel_volume"] = v / out["avg_volume_20d"]
    out["avg_dollar_volume"] = (c * v).rolling(20).mean()
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.rolling(14).mean()
    out["atr_pct"] = out["atr14"] / c
    out["realised_vol"] = np.log(c / prev).rolling(20).std() * np.sqrt(252)
    d = c.diff()
    gain, loss = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    out["rsi14"] = rsi.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    for n in (20, 50, 200):
        out[f"sma{n}"] = c.rolling(n).mean()
    out["prior_high"] = prev.rolling(20).max()
    out["prior_low"] = prev.rolling(20).min()
    out["high_52w"] = h.rolling(252, min_periods=20).max()
    out["low_52w"] = l.rolling(252, min_periods=20).min()
    out["dist_52w_high"] = c / out["high_52w"] - 1
    out["dist_52w_low"] = c / out["low_52w"] - 1
    out["range_break"] = _labels(c > out["prior_high"], "up", c < out["prior_low"], "down")
    call = (c > out["prior_high"]) & (c > out["sma50"]) & (out["sma50"] > out["sma200"])
    put = (c < out["prior_low"]) & (c < out["sma50"]) & (out["sma50"] < out["sma200"])
    out["breakout_side"] = _labels(call, "call", put, "put")
    out["bars"] = np.arange(1, len(df) + 1)
    return out


def price_band(price, bands=RESEARCH.price_bands) -> Optional[str]:
    if price is None or pd.isna(price):
        return None
    lo = 0
    for b in bands:
        if price < b:
            return f"{lo:g}-{b:g}"
        lo = b
    return f"{bands[-1]:g}+"


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


# ---- 1. prices --------------------------------------------------------------------------
def stored_last_dates(db_path: str) -> Dict[str, str]:
    conn = sqlite3.connect(db_path)
    try:
        ensure_schema(conn)
        return dict(conn.execute("SELECT symbol, MAX(date) FROM underlying_bars GROUP BY symbol").fetchall())
    finally:
        conn.close()


def collect_prices(clients, log: Logbook, symbols: List[str], today: date,
                   s: Settings = SETTINGS, rs: ResearchSettings = RESEARCH) -> dict:
    """Bring the local price history up to date. Symbols seen in the last 10 days get the
    last 10 days again (harmless overlap catches late corrections); others are backfilled.

    Prices are split-adjusted. When a stock splits, Alpaca rescales its whole history, so the
    newly fetched days no longer match what is stored: those stocks are detected from the
    overlap and their full history is fetched again and replaced."""
    last = stored_last_dates(log.path)
    recent = (today - timedelta(days=10)).isoformat()
    fresh = [x for x in symbols if last.get(x) and last[x] >= recent]
    stale = [x for x in symbols if x not in set(fresh)]
    stats = {"symbols": len(symbols), "updated": len(fresh), "backfilled": len(stale), "rows": 0, "failed": 0,
             "resplit": 0}
    resplit: List[str] = []
    for group, days in ((fresh, 10), (stale, rs.backfill_days)):
        for i in range(0, len(group), rs.chunk_size):   # fetch, store, forget: one chunk in memory at a time
            failed: set = set()
            bars = get_daily_bars(clients, group[i:i + rs.chunk_size], s, days=days, failed=failed)
            if days == 10 and len(bars):
                changed = rescaled_symbols(log.path, bars)
                resplit += changed
                if changed:
                    bars = bars[~bars.index.get_level_values(0).isin(changed)]
            stats["rows"] += log.bars_bulk(bars)
            stats["failed"] += len(failed)
            del bars
        gc.collect()
    for i in range(0, len(resplit), rs.chunk_size):       # split since last time: replace the history
        chunk = resplit[i:i + rs.chunk_size]
        bars = get_daily_bars(clients, chunk, s, days=rs.backfill_days)
        delete_bars(log, chunk)
        stats["rows"] += log.bars_bulk(bars)
    stats["resplit"] = len(resplit)
    print(f"Prices: {stats['updated']} stocks updated, {stats['backfilled']} backfilled, "
          f"{stats['rows']:,} bars stored" + (f", {stats['failed']} failed" if stats["failed"] else "")
          + (f", {len(resplit)} re-fetched after a split ({', '.join(resplit[:5])}"
             f"{'...' if len(resplit) > 5 else ''})" if resplit else ""))
    return stats


def rescaled_symbols(db_path: str, bars: pd.DataFrame, tolerance: float = 0.02) -> List[str]:
    """Symbols whose newly fetched closes disagree with the stored closes for the same days by
    more than `tolerance`: a split (or a correction) has rescaled their history."""
    from .logbook import pd_dates
    df = bars.reset_index()
    ts_col = "timestamp" if "timestamp" in df.columns else df.columns[1]
    new = pd.DataFrame({"symbol": df["symbol"], "date": pd_dates(df[ts_col]), "new": df["close"].astype(float)})
    syms = sorted(new["symbol"].unique())
    conn = sqlite3.connect(db_path)
    try:
        marks = ",".join("?" * len(syms))
        old = pd.read_sql_query(f"SELECT symbol, date, close AS old FROM underlying_bars "
                                f"WHERE symbol IN ({marks}) AND date >= ?", conn, params=(*syms, new["date"].min()))
    finally:
        conn.close()
    both = new.merge(old, on=["symbol", "date"])
    both = both[(both["old"] > 0) & both["new"].notna()]
    bad = both[(both["new"] / both["old"] - 1).abs() > tolerance]
    return sorted(bad["symbol"].unique())


def delete_bars(log: Logbook, symbols: List[str]) -> None:
    if log.conn is None or not symbols:
        return
    log.conn.execute(f"DELETE FROM underlying_bars WHERE symbol IN ({','.join('?' * len(symbols))})", list(symbols))
    log.conn.commit()


def rebuild_prices(clients, log: Logbook, today: date, s: Settings = SETTINGS,
                   rs: ResearchSettings = RESEARCH) -> dict:
    """One-off: throw away the stored price history, fetch it again split-adjusted, and
    recompute the shadow signals and market context for every day already recorded.
    Use it once after switching to split-adjusted prices."""
    from .earnings import next_earnings
    from .universe import resolve_universe
    conn = sqlite3.connect(log.path)
    try:
        ensure_schema(conn)
        days = [r[0] for r in conn.execute("SELECT DISTINCT date FROM shadow_signals ORDER BY date")]
        notes = conn.execute("SELECT date, symbol, option_sample FROM shadow_signals "
                             "WHERE option_sample IS NOT NULL").fetchall()
        conn.execute("DELETE FROM underlying_bars")
        conn.commit()
    finally:
        conn.close()
    print(f"Rebuilding prices: stored history cleared; re-fetching, then re-scoring {len(days)} day(s)")
    universe, source = resolve_universe(clients, s)
    stats = collect_prices(clients, log, sorted(set(universe) | set(rs.context_symbols)), today, s, rs)
    for d in days:
        day = date.fromisoformat(d)
        shadow, ctx = shadow_scan(log, universe, day, s, rs, next_earnings(log.path, day))
        market_context(log, shadow, ctx)
    if notes and log.conn is not None:
        log.conn.executemany("UPDATE shadow_signals SET option_sample = ? WHERE date = ? AND symbol = ?",
                             [(n, d, sym) for d, sym, n in notes])
        log.conn.commit()
    stats["rescored_days"] = len(days)
    return stats


def load_history(db_path: str, symbols: List[str], today: date, rs: ResearchSettings = RESEARCH) -> pd.DataFrame:
    """Stored bars for just these symbols (call it a chunk at a time)."""
    if not symbols:
        return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    conn = sqlite3.connect(db_path)
    try:
        marks = ",".join("?" * len(symbols))
        return pd.read_sql_query(
            f"SELECT symbol, date, open, high, low, close, volume FROM underlying_bars "
            f"WHERE symbol IN ({marks}) AND date >= ? AND date <= ? ORDER BY symbol, date",
            conn, params=(*symbols, (today - timedelta(days=rs.lookback_days)).isoformat(), today.isoformat()))
    finally:
        conn.close()


def latest_bar_date(db_path: str, today: date) -> Optional[str]:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT MAX(date) FROM underlying_bars WHERE date <= ?", (today.isoformat(),)).fetchone()[0]
    finally:
        conn.close()


# ---- 2. shadow signals ------------------------------------------------------------------
def shadow_scan(log: Logbook, symbols: List[str], today: date, s: Settings = SETTINGS,
                rs: ResearchSettings = RESEARCH, earnings: Optional[Dict[str, str]] = None):
    """Indicators and signal for every stock with a bar on the latest market day.

    Returns (shadow rows as a DataFrame, {symbol: indicator frame} for the context symbols)."""
    asof = latest_bar_date(log.path, today)
    if asof is None:
        print("Shadow scan: no stored prices yet")
        return pd.DataFrame(), {}
    earnings = earnings or {}
    rows, context = [], {}
    for sym, df in load_history(log.path, list(rs.context_symbols), today, rs).groupby("symbol"):
        context[sym] = indicators(df.set_index("date"))
    symbols = list(symbols)
    for i in range(0, len(symbols), rs.chunk_size):   # a chunk of stocks in memory at a time
        hist = load_history(log.path, symbols[i:i + rs.chunk_size], today, rs)
        for sym, df in hist.groupby("symbol", sort=False):
            df = df.set_index("date")
            if df.index[-1] != asof:
                continue
            r = {k: _clean(v) for k, v in indicators(df).iloc[-1].items()}
            price = r["close"]
            passes_price = bool(price is not None and price >= s.min_price)
            passes_liq = bool(passes_price and (r["avg_dollar_volume"] or 0) >= s.min_dollar_volume)
            nxt = earnings.get(sym)
            r.update({
                "date": asof, "symbol": sym, "price_band": price_band(price, rs.price_bands),
                "passes_price": passes_price, "passes_liquidity": passes_liq,
                "would_trade": bool(passes_liq and r["breakout_side"] and r["bars"] >= s.min_bars),
                "next_earnings": nxt,
                "days_to_earnings": (date.fromisoformat(nxt) - date.fromisoformat(asof)).days if nxt else None,
            })
            rows.append(r)
        del hist
    gc.collect()
    shadow = pd.DataFrame(rows)
    n = log.upsert_many("shadow_signals", rows)
    sides = shadow["breakout_side"].value_counts() if not shadow.empty else {}
    print(f"Shadow scan ({asof}): {n} stocks, {sides.get('call', 0)} call and "
          f"{sides.get('put', 0)} put breakouts, "
          f"{int(shadow['would_trade'].sum()) if not shadow.empty else 0} tradable under current filters")
    return shadow, context


# ---- 3. market context -------------------------------------------------------------------
def market_context(log: Logbook, shadow: pd.DataFrame, context: Dict[str, pd.DataFrame]) -> Optional[dict]:
    if shadow.empty and not context:
        return None
    asof = shadow["date"].iloc[0] if not shadow.empty else max(ind.index[-1] for ind in context.values())
    row = {"date": asof}
    for sym, ind in context.items():
        if ind.index[-1] != asof:
            continue
        last, p = ind.iloc[-1], sym.lower()
        row.update({f"{p}_close": last["close"], f"{p}_ret_1d": last["ret_1d"],
                    f"{p}_ret_5d": last["ret_5d"], f"{p}_ret_20d": last["ret_20d"],
                    f"{p}_above_sma50": None if pd.isna(last["sma50"]) else bool(last["close"] > last["sma50"]),
                    f"{p}_above_sma200": None if pd.isna(last["sma200"]) else bool(last["close"] > last["sma200"])})
    if not shadow.empty:
        def pct(mask, base):
            return float(mask.sum() / base.sum()) if base.sum() else None
        row.update({
            "stocks": len(shadow),
            "pct_above_sma50": pct(shadow["close"] > shadow["sma50"], shadow["sma50"].notna()),
            "pct_above_sma200": pct(shadow["close"] > shadow["sma200"], shadow["sma200"].notna()),
            "new_20d_highs": int((shadow["range_break"] == "up").sum()),
            "new_20d_lows": int((shadow["range_break"] == "down").sum()),
            "call_breakouts": int((shadow["breakout_side"] == "call").sum()),
            "put_breakouts": int((shadow["breakout_side"] == "put").sum()),
            "advancers": int((shadow["ret_1d"] > 0).sum()),
            "decliners": int((shadow["ret_1d"] < 0).sum()),
            "median_ret_1d": _clean(shadow["ret_1d"].median()),
            "median_rel_volume": _clean(shadow["rel_volume"].median()),
        })
    row = {k: _clean(v) for k, v in row.items()}
    log.upsert("market_context", row)
    spy, breadth = row.get("spy_ret_1d"), row.get("pct_above_sma50")
    print(f"Market context ({asof})" + (f": SPY {spy:+.2%} today" if spy is not None else "")
          + (f", {breadth:.0%} of stocks above their 50-day" if breadth is not None else ""))
    return row


# ---- 5. option sampling -------------------------------------------------------------------
def sample_options(clients, log: Logbook, shadow: pd.DataFrame, today: date, s: Settings = SETTINGS,
                   rs: ResearchSettings = RESEARCH, pause: float = 0.3) -> dict:
    """For shadow breakouts, log the near-the-money chain 30-60 days out. The nearest usable
    contract is marked 'sample' and followed daily; the rest are 'sample_alt' (one-off quotes)."""
    from alpaca.trading.enums import ContractType
    from alpaca.trading.requests import GetOptionContractsRequest
    from .contracts import evaluate_contracts, get_snapshots

    stats = {"stocks": 0, "contracts": 0, "sampled": 0, "no_chain": 0, "errors": 0}
    if shadow.empty or not rs.sample_options:
        return stats
    cands = (shadow[shadow["breakout_side"].notna()]
             .sort_values("rel_volume", ascending=False, na_position="last")
             .head(rs.max_option_samples))
    results = {}
    for r in cands.to_dict("records"):
        sym, side, spot = r["symbol"], r["breakout_side"], r["close"]
        stats["stocks"] += 1
        try:
            req = GetOptionContractsRequest(
                underlying_symbols=[sym], type=ContractType.CALL if side == "call" else ContractType.PUT,
                expiration_date_gte=today + timedelta(days=s.dte_min),
                expiration_date_lte=today + timedelta(days=s.dte_max),
                strike_price_gte=str(round(spot * (1 - rs.sample_strike_band), 2)),
                strike_price_lte=str(round(spot * (1 + rs.sample_strike_band), 2)), limit=1000)
            contracts = clients.trading.get_option_contracts(req).option_contracts or []
            if not contracts:
                stats["no_chain"] += 1
                results[sym] = "no contracts in range"
                continue
            snaps = get_snapshots(clients, [c.symbol for c in contracts])
            rows = evaluate_contracts(contracts, snaps, sym, side, spot, r.get("realised_vol"), s, today)
        except Exception as e:
            stats["errors"] += 1
            results[sym] = f"error: {type(e).__name__}: {str(e)[:200]}"
            print(f"  option sample for {sym} failed: {type(e).__name__}: {str(e)[:300]}")
            continue
        usable = [x for x in rows if x["mid"]]
        pick = min(usable, key=lambda x: (x["dte"], abs(x["strike"] - spot))) if usable else None
        nxt = r.get("next_earnings")
        for x in rows:
            x["passed_filters"] = x["status"] != "rejected"
            x["status"] = "sample" if x is pick else "sample_alt"
            x["source"] = "sample"
            x["next_earnings"] = nxt
            x["earnings_before_expiry"] = (bool(nxt and nxt <= str(x["expiry"])) if nxt else None)
        stats["contracts"] += log.upsert_many("contract_candidates", rows)
        stats["sampled"] += int(pick is not None)
        results[sym] = (f"sampled {pick['contract']} of {len(rows)}" if pick else f"{len(rows)} contracts, none quoted")
        time.sleep(pause)
    if results and log.conn is not None:
        try:
            log.conn.executemany("UPDATE shadow_signals SET option_sample = ? WHERE date = ? AND symbol = ?",
                                 [(v, shadow["date"].iloc[0], k) for k, v in results.items()])
            log.conn.commit()
        except Exception as e:
            log._warn("could not note option samples", e)
    print(f"Option samples: {stats['sampled']} of {stats['stocks']} breakout stocks "
          f"({stats['contracts']} contracts logged, {stats['no_chain']} without a chain in range"
          + (f", {stats['errors']} errors" if stats["errors"] else "") + ")")
    return stats


# ---- the whole collection ----------------------------------------------------------------
def run_research(clients, log: Logbook, today: date, s: Settings = SETTINGS,
                 rs: ResearchSettings = RESEARCH) -> dict:
    """Run every research step. A failed step is reported and the others carry on."""
    from .earnings import next_earnings, sync_earnings
    from .fills import sync_fills
    from .universe import resolve_universe

    out: dict = {"errors": []}

    def step(name, fn):
        try:
            return fn()
        except Exception as e:
            print(f"WARNING: research step '{name}' failed: {type(e).__name__}: {e}")
            out["errors"].append(name)
            return None

    universe, source = resolve_universe(clients, s)
    print(f"Research universe: {source}")
    symbols = sorted(set(universe) | set(rs.context_symbols))
    out["prices"] = step("prices", lambda: collect_prices(clients, log, symbols, today, s, rs))
    out["earnings"] = step("earnings", lambda: sync_earnings(log, today, rs))
    earn = step("earnings lookup", lambda: next_earnings(log.path, today)) or {}
    shadow_ctx = step("shadow", lambda: shadow_scan(log, universe, today, s, rs, earn))
    shadow, context = shadow_ctx if shadow_ctx else (pd.DataFrame(), {})
    out["shadow"] = len(shadow)
    out["context"] = step("context", lambda: market_context(log, shadow, context))
    out["options"] = step("options", lambda: sample_options(clients, log, shadow, today, s, rs))
    out["fills"] = step("fills", lambda: sync_fills(clients, log, today, rs))
    return out
