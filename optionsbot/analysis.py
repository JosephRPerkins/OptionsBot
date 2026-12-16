"""Analysis helpers for the OptionsBot logbook. Pure pandas: no Alpaca imports, no network.

The notebook in analysis/logbook_analysis.ipynb is a thin layer over these functions, so
the logic can be unit tested.
"""
import os
import re
import sqlite3
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .config import Settings
from .logbook import DEFAULT_DB, SCHEMA, TABLES, ensure_schema

HORIZONS = (5, 10, 20)
FOLLOWUP_HORIZONS = (1, 3, 7, 14, 21, 28)
_OCC_SIDE = re.compile(r"^[A-Z.]{1,6}\d{6}([CP])\d{8}$")


# ---- loading ------------------------------------------------------------------------
def load_logbook(path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Read every table. Child tables get a run_date column and timestamps are parsed."""
    db = path or os.environ.get("OPTIONSBOT_DB", DEFAULT_DB)
    if not Path(db).exists():
        raise FileNotFoundError(
            f"No logbook at {db}. Run the bot first (python -m optionsbot) or point "
            "OPTIONSBOT_DB at an existing file."
        )
    conn = sqlite3.connect(db)
    try:
        existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        tables = {name: (pd.read_sql_query(f"SELECT * FROM {name}", conn) if name in existing
                         else _empty_table(name)) for name in TABLES}
    finally:
        conn.close()

    run_dates = tables["runs"].set_index("run_id")["run_date"]
    for name, df in tables.items():
        if name != "runs" and "run_id" in df.columns:
            df["run_date"] = df["run_id"].map(run_dates)
        if "ts" in df.columns:
            df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True)
    tables["runs"]["started_at"] = pd.to_datetime(tables["runs"]["started_at"], errors="coerce", utc=True)
    tables["underlying_bars"]["date"] = pd.to_datetime(tables["underlying_bars"]["date"])
    for name in ("contract_candidates", "contract_followups"):
        tables[name]["expiry"] = pd.to_datetime(tables[name]["expiry"], errors="coerce")
    tables["contract_followups"]["followup_date"] = pd.to_datetime(
        tables["contract_followups"]["followup_date"], errors="coerce")
    return tables


def _empty_table(name: str) -> pd.DataFrame:
    """An empty frame with the right columns, for logbooks made before a table existed."""
    mem = sqlite3.connect(":memory:")
    try:
        ensure_schema(mem)
        return pd.read_sql_query(f"SELECT * FROM {name}", mem)
    finally:
        mem.close()


def option_side(contract: str) -> Optional[str]:
    """'call' or 'put' from an OCC symbol such as AAPL250117C00150000."""
    m = _OCC_SIDE.match(str(contract))
    return None if not m else ("call" if m.group(1) == "C" else "put")


# ---- why things were rejected -------------------------------------------------------
def reject_categories(reason) -> list:
    """Split a reject reason into short categories with the numbers stripped out.

    'wide spread (12.0%); low open interest (40)' -> ['wide spread', 'low open interest']
    """
    if reason is None or (isinstance(reason, float) and np.isnan(reason)):
        return []
    out = []
    for part in str(reason).split(";"):
        part = re.sub(r"\(.*?\)", "", part)
        part = re.sub(r"exposed to \S+", "exposed to <symbol>", part)
        part = re.sub(r"[-+]?\d[\d,]*\.?\d*%?", "#", part)
        part = re.sub(r"\s+", " ", part).strip()
        if part:
            out.append(part)
    return out


def reasons_table(df: pd.DataFrame, col: str = "reject_reason") -> pd.Series:
    """Count how often each reject category appears, most common first."""
    if df.empty or col not in df.columns:
        return pd.Series(dtype=int)
    cats = df[col].map(reject_categories).explode().dropna()
    return cats.value_counts()


# ---- funnel -------------------------------------------------------------------------
def funnel(t: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per run: symbols scanned -> liquid -> signal -> contract found -> bought."""
    scans = t["underlying_scans"]
    if scans.empty:
        return pd.DataFrame()
    g = scans.groupby("run_id")
    f = pd.DataFrame({
        "scanned": g.size(),
        "liquid": g["passed_liquidity"].apply(lambda x: int(x.fillna(0).astype(bool).sum())),
        "signal": g["signal"].apply(lambda x: int(x.notna().sum())),
        "contract_selected": g["contract_result"].apply(
            lambda x: int(x.fillna("").str.startswith("selected").sum())),
    })
    d = t["decisions"]
    f["buy_approved"] = 0
    f["orders_sent"] = 0
    if not d.empty:
        buys = d[d["action"] == "BUY"]
        f["buy_approved"] = buys.groupby("run_id").size().reindex(f.index).fillna(0).astype(int)
        f["orders_sent"] = (buys[buys["submitted"] == 1].groupby("run_id").size()
                            .reindex(f.index).fillna(0).astype(int))
    runs = t["runs"].set_index("run_id")[["run_date", "command", "submit"]]
    return runs.join(f, how="inner").sort_values(["run_date"]).reset_index()


# ---- replaying the contract filters on logged data ----------------------------------
def contract_passes(c: pd.DataFrame, max_spread_pct: float, min_open_interest: float,
                    max_iv_rv_ratio: float) -> pd.Series:
    """Re-apply the contract filters (same rules as contracts.evaluate_contracts)."""
    usable = c["spread_pct"].notna()
    too_wide = c["spread_pct"] > max_spread_pct
    thin = c["open_interest"].fillna(0) < min_open_interest
    pricey_iv = c["iv_rv"].notna() & (c["iv_rv"] > max_iv_rv_ratio)
    return usable & ~too_wide & ~thin & ~pricey_iv


def threshold_sweep(c: pd.DataFrame, param: str, values: Sequence[float], base: dict) -> pd.DataFrame:
    """For each value of one filter, how many (run, symbol) pairs would still find a contract."""
    if c.empty:
        return pd.DataFrame(columns=[param, "contracts_passing", "symbols_with_contract"])
    rows = []
    for v in values:
        ok = contract_passes(c, **{**base, param: v})
        rows.append({
            param: v,
            "contracts_passing": int(ok.sum()),
            "symbols_with_contract": int(c[ok].groupby(["run_id", "symbol"]).ngroups),
        })
    return pd.DataFrame(rows)


# ---- does the underlying signal work? -----------------------------------------------
def signal_history(bars: pd.DataFrame, s: Settings, cooldown: int = 0) -> pd.DataFrame:
    """Re-run the screener's signal over every logged bar. Mirrors signals.analyse_stock_detailed.

    cooldown: skip a signal if the same symbol already signalled within this many bars,
    so one long breakout isn't counted as many independent signals.
    """
    out = []
    for sym, df in bars.sort_values("date").groupby("symbol"):
        df = df.reset_index(drop=True)
        close, vol = df["close"], df["volume"]
        sma50, sma200 = close.rolling(50).mean(), close.rolling(200).mean()
        prior_high = close.shift(1).rolling(s.breakout_days).max()
        prior_low = close.shift(1).rolling(s.breakout_days).min()
        dollar_vol = (close * vol).rolling(20).mean()

        long_ = (close > prior_high) & (close > sma50) & (sma50 > sma200)
        short_ = (close < prior_low) & (close < sma50) & (sma50 < sma200)
        liquid = (close >= s.min_price) & (dollar_vol >= s.min_dollar_volume)
        enough = pd.Series(np.arange(len(df)) + 1 >= s.min_bars, index=df.index)
        ok = (liquid & enough & (long_ | short_)).to_numpy()

        last_kept = -10**9
        for i in np.flatnonzero(ok):
            if i - last_kept <= cooldown:
                continue
            last_kept = i
            out.append({"symbol": sym, "date": df["date"].iloc[i],
                        "side": "call" if long_.iloc[i] else "put"})
    return pd.DataFrame(out, columns=["symbol", "date", "side"])


def forward_returns(bars: pd.DataFrame, events: pd.DataFrame,
                    horizons: Sequence[int] = HORIZONS) -> pd.DataFrame:
    """Add forward underlying returns after each event.

    events needs symbol and date, and optionally side. The event is priced at the last bar
    on or before its date. fwd_Nd is the raw return N trading days later (NaN if that bar
    does not exist yet). dir_Nd flips the sign for puts, so positive always means the
    trade direction was right.
    """
    cols = [f"fwd_{h}d" for h in horizons] + [f"dir_{h}d" for h in horizons]
    if events.empty:
        return events.assign(**{c: np.nan for c in cols})

    px = {sym: g.sort_values("date").reset_index(drop=True) for sym, g in bars.groupby("symbol")}
    rows = []
    for e in events.to_dict("records"):
        g = px.get(e["symbol"])
        pos = -1 if g is None else int(g["date"].searchsorted(pd.Timestamp(e["date"]), side="right")) - 1
        for h in horizons:
            if pos >= 0 and pos + h < len(g):
                e[f"fwd_{h}d"] = float(g["close"].iloc[pos + h] / g["close"].iloc[pos] - 1)
            else:
                e[f"fwd_{h}d"] = np.nan
        rows.append(e)
    df = pd.DataFrame(rows)
    sign = df["side"].map({"call": 1, "put": -1}) if "side" in df.columns else 1
    for h in horizons:
        df[f"dir_{h}d"] = df[f"fwd_{h}d"] * sign
    return df


def summarise_forward(fwd: pd.DataFrame, horizons: Sequence[int] = HORIZONS,
                      by: Optional[str] = "side") -> pd.DataFrame:
    """n, mean, median and hit rate of directional forward returns, per group and horizon."""
    groups = fwd.groupby(by) if by and not fwd.empty else [("all", fwd)]
    rows = []
    for key, g in groups:
        for h in horizons:
            x = g[f"dir_{h}d"].dropna() if f"dir_{h}d" in g else pd.Series(dtype=float)
            rows.append({
                (by or "group"): key, "horizon_days": h, "n": len(x),
                "mean": x.mean() if len(x) else np.nan,
                "median": x.median() if len(x) else np.nan,
                "hit_rate": float((x > 0).mean()) if len(x) else np.nan,
            })
    return pd.DataFrame(rows)


def baseline_forward(bars: pd.DataFrame, horizons: Sequence[int] = HORIZONS) -> pd.DataFrame:
    """What 'just being long' or 'just being short' on any day would have done, same columns
    as summarise_forward, for comparison with the signal."""
    rows = []
    for h in horizons:
        r = (bars.sort_values("date").groupby("symbol")["close"]
             .apply(lambda c: c.shift(-h) / c - 1).dropna())
        for side, x in (("call", r), ("put", -r)):
            rows.append({"side": side, "horizon_days": h, "n": len(x),
                         "mean": x.mean() if len(x) else np.nan,
                         "median": x.median() if len(x) else np.nan,
                         "hit_rate": float((x > 0).mean()) if len(x) else np.nan})
    return pd.DataFrame(rows)


def decision_forward(decisions: pd.DataFrame, bars: pd.DataFrame,
                     horizons: Sequence[int] = HORIZONS) -> pd.DataFrame:
    """Forward underlying returns after every BUY and IGNORE decision, in the trade's direction."""
    d = decisions[decisions["action"].isin(["BUY", "IGNORE"])].copy()
    if d.empty:
        return forward_returns(bars, pd.DataFrame(columns=["symbol", "date", "side", "action"]), horizons)
    d["side"] = d["contract"].map(option_side)
    d["date"] = d["ts"].dt.tz_localize(None).dt.normalize()
    d = d.dropna(subset=["symbol", "side"])
    return forward_returns(bars, d[["symbol", "date", "side", "action", "contract"]], horizons)


# ---- positions and trade outcomes ---------------------------------------------------
def trade_outcomes(decisions: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """One row per order-sent BUY: still open, closed, or never showed up as a position.

    Closed P&L is approximate: it assumes the sell limit order filled at its limit price.
    """
    buys = decisions[(decisions["action"] == "BUY") & (decisions["submitted"] == 1)]
    sells = decisions[(decisions["action"] == "SELL") & (decisions["submitted"] == 1)]
    cols = ["contract", "symbol", "buy_ts", "qty", "entry", "status", "exit_reason",
            "exit_price", "pnl_usd", "pnl_pct"]
    rows = []
    for b in buys.sort_values("ts").itertuples():
        snaps = positions[positions["contract"] == b.contract].sort_values("ts")
        later_sells = sells[(sells["contract"] == b.contract) & (sells["ts"] >= b.ts)].sort_values("ts")
        entry = float(snaps["avg_entry"].iloc[0]) if not snaps.empty and pd.notna(snaps["avg_entry"].iloc[0]) \
            else float(b.limit_price)
        rec = {"contract": b.contract, "symbol": b.symbol, "buy_ts": b.ts, "qty": b.qty,
               "entry": entry, "status": "no position seen", "exit_reason": None,
               "exit_price": np.nan, "pnl_usd": np.nan, "pnl_pct": np.nan}
        if not later_sells.empty:
            sell = later_sells.iloc[0]
            rec.update(status="closed (assumes sell filled)", exit_reason=sell["reason"],
                       exit_price=float(sell["limit_price"]))
            rec["pnl_usd"] = (rec["exit_price"] - entry) * float(sell["qty"]) * 100
            rec["pnl_pct"] = rec["exit_price"] / entry - 1 if entry else np.nan
        elif not snaps.empty:
            last = snaps.iloc[-1]
            rec.update(status="open", pnl_usd=last["unrealized_pl"], pnl_pct=last["unrealized_plpc"])
        rows.append(rec)
    return pd.DataFrame(rows, columns=cols)


# ---- what the contracts were worth afterwards (end-of-day follow-ups) -----------------
_AT_COLUMNS = ["contract", "symbol", "side", "role", "status", "days_since_seen", "mid_return",
               "bid_return", "underlying_return_dir", "horizon_days"]


def add_pick_group(f: pd.DataFrame) -> pd.DataFrame:
    """Label each follow-up row 'picked' (the bot chose it) or 'passed' (an alternative that
    passed the filters but wasn't chosen), so the choice can be compared with the alternatives."""
    return f.assign(group=np.where(f["role"] == "passed", "passed (alternatives)", "picked"))


def followup_at_horizons(f: pd.DataFrame, horizons: Sequence[int] = FOLLOWUP_HORIZONS,
                         tolerance: int = 3) -> pd.DataFrame:
    """For each contract and horizon, the first valid observation at least h calendar days after it
    was first seen (and no more than tolerance days later). Contracts without one are left out."""
    if f.empty:
        return pd.DataFrame(columns=_AT_COLUMNS)
    ok = f[f["status"].isin(["tracked", "expired"])]
    parts = []
    for h in horizons:
        window = ok[(ok["days_since_seen"] >= h) & (ok["days_since_seen"] <= h + tolerance)]
        parts.append(window.sort_values("days_since_seen")
                     .drop_duplicates("contract", keep="first").assign(horizon_days=h))
    return pd.concat(parts, ignore_index=True)


def summarise_followup(at: pd.DataFrame, by: str = "role") -> pd.DataFrame:
    """n, mean and median option return at the mid, hit rate, the pessimistic bid-based return and
    the stock's directional move, per group and horizon."""
    cols = [by, "horizon_days", "n", "mean_mid_return", "median_mid_return", "hit_rate",
            "mean_bid_return", "mean_underlying_dir"]
    if at.empty:
        return pd.DataFrame(columns=cols)
    out = (at.groupby([by, "horizon_days"], observed=True)
           .agg(n=("contract", "count"), mean_mid_return=("mid_return", "mean"),
                median_mid_return=("mid_return", "median"),
                hit_rate=("mid_return", lambda x: float((x.dropna() > 0).mean()) if x.notna().any() else np.nan),
                mean_bid_return=("bid_return", "mean"),
                mean_underlying_dir=("underlying_return_dir", "mean"))
           .reset_index())
    return out[cols]


# ---- research data: every stock, option affordability, context, real trades ---------------
SHADOW_HORIZONS = (1, 5, 10, 20)


def shadow_forward(shadow: pd.DataFrame, bars: pd.DataFrame,
                   horizons: Sequence[int] = SHADOW_HORIZONS) -> pd.DataFrame:
    """Each shadow row plus the stock's return h trading days later. dir_ret_h is signed by the
    breakout side (positive = the call/put direction was right); rows without a side use the raw return."""
    if shadow.empty or bars.empty:
        return shadow.assign(**{f"ret_{h}": np.nan for h in horizons}, **{f"dir_ret_{h}": np.nan for h in horizons})
    b = bars[["symbol", "date", "close"]].copy()
    b["date"] = pd.to_datetime(b["date"])
    b = b.sort_values(["symbol", "date"])
    g = b.groupby("symbol")["close"]
    for h in horizons:
        b[f"fwd_{h}"] = g.shift(-h)
    s = shadow.copy()
    s["date"] = pd.to_datetime(s["date"])
    s = s.merge(b.drop(columns="close"), on=["symbol", "date"], how="left")
    sign = np.where(s["breakout_side"] == "put", -1.0, 1.0)
    for h in horizons:
        s[f"ret_{h}"] = s[f"fwd_{h}"] / s["close"] - 1
        s[f"dir_ret_{h}"] = s[f"ret_{h}"] * sign
    return s.drop(columns=[f"fwd_{h}" for h in horizons])


def summarise_shadow(fwd: pd.DataFrame, by: Sequence[str] = ("price_band", "breakout_side"),
                     horizons: Sequence[int] = SHADOW_HORIZONS) -> pd.DataFrame:
    """n, mean and median directional return and hit rate, per group and horizon (long format)."""
    cols = list(by) + ["horizon", "n", "mean_dir_ret", "median_dir_ret", "hit_rate"]
    parts = []
    for h in horizons:
        col = f"dir_ret_{h}"
        if col not in fwd or fwd[col].notna().sum() == 0:
            continue
        x = fwd.dropna(subset=[col])
        parts.append(x.groupby(list(by), dropna=False, observed=True)[col]
                     .agg(n="count", mean_dir_ret="mean", median_dir_ret="median",
                          hit_rate=lambda v: float((v > 0).mean()))
                     .reset_index().assign(horizon=h))
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


def band_order(bands) -> list:
    """Price-band labels sorted by their lower bound ('0-5', '5-10', ..., '100+')."""
    def lo(b):
        try:
            return float(str(b).split("-")[0].rstrip("+"))
        except ValueError:
            return float("inf")
    return sorted({b for b in bands if isinstance(b, str)}, key=lo)


def sample_affordability(c: pd.DataFrame) -> pd.DataFrame:
    """For the research option samples: one-contract cost, spread and whether it passed the
    trading filters, per price band of the stock."""
    from .research import price_band
    s = c[c["source"] == "sample"].copy() if "source" in c.columns else c.iloc[0:0]
    if s.empty:
        return pd.DataFrame(columns=["price_band", "contracts", "median_cost", "p25_cost", "p75_cost",
                                     "median_spread", "passed_filters"])
    s["price_band"] = s["spot"].map(price_band)
    s["cost"] = s["mid"] * 100
    out = (s.groupby("price_band", observed=True)
           .agg(contracts=("contract", "count"), median_cost=("cost", "median"),
                p25_cost=("cost", lambda v: v.quantile(0.25)), p75_cost=("cost", lambda v: v.quantile(0.75)),
                median_spread=("spread_pct", "median"), passed_filters=("passed_filters", "mean"))
           .reset_index())
    out["price_band"] = pd.Categorical(out["price_band"], band_order(out["price_band"]), ordered=True)
    return out.sort_values("price_band")


def closed_trade_summary(ct: pd.DataFrame) -> pd.Series:
    closed = ct[ct["exit_kind"] != "open"] if not ct.empty else ct
    if closed.empty:
        return pd.Series({"closed trades": 0}, name="summary")
    return pd.Series({
        "closed trades": len(closed), "still open": int((ct["exit_kind"] == "open").sum()),
        "win rate": f"{(closed['pnl'] > 0).mean():.0%}",
        "total P&L ($)": round(closed["pnl"].sum(), 2),
        "average return": f"{closed['pnl_pct'].mean():+.0%}",
        "fees ($)": round(closed["fees"].sum(), 2),
        "avg entry slippage vs limit": round(closed["entry_slippage"].mean(), 4)
        if closed["entry_slippage"].notna().any() else None,
        "avg holding days": round(closed["holding_days"].mean(), 1) if closed["holding_days"].notna().any() else None,
    }, name="summary")


def rank_outcomes(followups: pd.DataFrame, decisions: pd.DataFrame, groups: int = 3) -> pd.DataFrame:
    """Did higher-scored candidates do better? Each trade candidate's option follow-up results,
    grouped by its ranking score (high / middle / low third), whether it was bought or not."""
    cols = ["contract", "rank", "score"]
    if followups.empty or decisions.empty or "score" not in decisions:
        return pd.DataFrame()
    d = (decisions[decisions["action"].isin(["BUY", "IGNORE"]) & decisions["score"].notna()]
         .sort_values("id").drop_duplicates("contract")[cols])
    if len(d) < groups:
        return pd.DataFrame()
    labels = ["low score", "middle score", "high score"] if groups == 3 else [f"group {i + 1}" for i in range(groups)]
    d["score_group"] = pd.qcut(d["score"].rank(method="first"), groups, labels=labels)
    f = followups.merge(d[["contract", "score_group"]], on="contract")
    if f.empty:
        return pd.DataFrame()
    return summarise_followup(followup_at_horizons(f), by="score_group")
