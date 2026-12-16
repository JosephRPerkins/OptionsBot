"""Performance report for a recent period, printed in the terminal (no notebook needed).

    python -m optionsbot report                  # everything since the first run
    python -m optionsbot report --days 7         # the last 7 days
    python -m optionsbot report --since 2026-12-09 --save reports/week1

It reads the logbook only (no Alpaca calls) and loads just the rows it needs, so it is safe to
run on the small VM alongside the bots. Every section copes with missing data.

What it answers
  1. Health          did every scheduled run happen and finish?
  2. Account         equity, cash and buying power, first and last
  3. Trading         orders sent, fill rate, exits and why, open positions, realised P&L
  4. Option results  how the contracts the bot bought / would have bought / ignored / passed
                     over are doing since first seen (mid price, and the pessimistic bid price)
  5. Ranking         did higher-scored candidates do better than lower-scored ones?
  6. Signal test     breakouts across every optionable stock: did the stock move the right way,
                     compared with the average stock on the same day? By price band and volume.
  7. Small accounts  what options on cheap stocks cost, and how the sampled ones are doing
  8. Market          what the market did over the period

With a week of data, treat everything as a first look, not proof: see the caveats at the end.
"""
import argparse
import os
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import analysis as A
from .logbook import DEFAULT_DB, ensure_schema

FOLLOW_H = (1, 3, 5, 7)
SHADOW_H = (1, 3, 5)


# ---- loading: only the rows for the period ------------------------------------------------
def load(db: str, since: Optional[str]) -> Dict[str, pd.DataFrame]:
    if not Path(db).exists():
        raise FileNotFoundError(f"No logbook at {db}")
    conn = sqlite3.connect(db)
    ensure_schema(conn)

    def q(sql, params=()):
        return pd.read_sql_query(sql, conn, params=params)

    if since is None:
        since = conn.execute("SELECT MIN(run_date) FROM runs").fetchone()[0] or date.today().isoformat()
    t = {"since": since}
    t["runs"] = q("SELECT run_id, run_date, command, submit, status, error, started_at FROM runs WHERE run_date >= ?", (since,))
    t["account"] = q("SELECT r.run_date, r.command, a.ts, a.equity, a.cash, a.buying_power FROM account_snapshots a "
                     "JOIN runs r USING (run_id) WHERE r.run_date >= ? ORDER BY a.ts", (since,))
    t["decisions"] = q("SELECT d.*, r.run_date, r.command FROM decisions d JOIN runs r USING (run_id) "
                       "WHERE r.run_date >= ?", (since,))
    t["orders"] = q("SELECT * FROM order_history WHERE substr(submitted_at, 1, 10) >= ?", (since,))
    t["closed"] = q("SELECT * FROM closed_trades")
    last_pos_run = conn.execute("SELECT run_id FROM position_snapshots ORDER BY id DESC LIMIT 1").fetchone()
    t["positions"] = q("SELECT * FROM position_snapshots WHERE run_id = ?", (last_pos_run[0],)) if last_pos_run \
        else pd.DataFrame()
    t["followups"] = q("SELECT * FROM contract_followups WHERE substr(first_seen_ts, 1, 10) >= ?", (since,))
    t["samples"] = q("SELECT c.contract, c.symbol, c.spot, c.mid, c.spread_pct, c.passed_filters, c.source, c.status "
                     "FROM contract_candidates c JOIN runs r USING (run_id) "
                     "WHERE r.run_date >= ? AND c.source = 'sample'", (since,))
    t["shadow"] = q("SELECT date, symbol, close, price_band, breakout_side, range_break, rel_volume, gap_pct, "
                    "would_trade FROM shadow_signals WHERE date >= ?", (since,))
    t["bars"] = q("SELECT symbol, date, close FROM underlying_bars WHERE date >= ?", (since,))
    t["market"] = q("SELECT * FROM market_context WHERE date >= ? ORDER BY date", (since,))
    t["intraday"] = q("SELECT date, contract, role, entry_spot, spread_pct FROM intraday_quotes "
                      "WHERE date >= ? AND spread_pct IS NOT NULL", (since,))
    conn.close()
    for name in ("followups",):
        if not t[name].empty:
            t[name]["followup_date"] = pd.to_datetime(t[name]["followup_date"], errors="coerce")
            t[name]["expiry"] = pd.to_datetime(t[name]["expiry"], errors="coerce")
    return t


# ---- small statistics helpers --------------------------------------------------------------
def winsorise(x: np.ndarray, tail: float = 0.025) -> np.ndarray:
    """Clip the most extreme values (the top and bottom 2.5%) to the 2.5th/97.5th percentile, so
    a handful of freak moves (a data glitch, a squeeze, a buyout) can't dominate an average."""
    if len(x) < 10:
        return x
    lo, hi = np.percentile(x, [100 * tail, 100 * (1 - tail)])
    return np.clip(x, lo, hi)


def mean_ci(x: pd.Series, n_boot: int = 2000, seed: int = 0, robust: bool = True):
    """Mean with a 95% bootstrap interval. Returns (n, mean, low, high).

    robust=True (the default) uses the winsorised mean, which is what the verdicts rest on."""
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy()
    if robust:
        x = winsorise(x)
    if len(x) < 3:
        return len(x), (float(x.mean()) if len(x) else np.nan), np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return len(x), float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def excess_returns(fwd: pd.DataFrame, horizons=SHADOW_H) -> pd.DataFrame:
    """Directional return minus what the AVERAGE stock did over the same days, in the same
    direction. Strips out the market move, so a breakout only scores if it beat the crowd."""
    f = fwd.copy()
    sign = np.where(f["breakout_side"] == "put", -1.0, 1.0)
    for h in horizons:
        day_mean = f.groupby("date")[f"ret_{h}"].transform("mean")
        f[f"excess_{h}"] = f[f"dir_ret_{h}"] - sign * day_mean
    return f


def ci_table(df: pd.DataFrame, by, col_prefix: str, horizons) -> pd.DataFrame:
    rows = []
    groups = df.groupby(by, dropna=False, observed=True) if by else [("all", df)]
    for key, g in groups:
        for h in horizons:
            vals = pd.to_numeric(g[f"{col_prefix}_{h}"], errors="coerce").dropna()
            n, m, lo, hi = mean_ci(vals)
            if n == 0:
                continue
            k = key if isinstance(key, tuple) else (key,)
            rows.append({**dict(zip(by or ["group"], k)), "horizon_days": h, "n": n,
                         "median": float(vals.median()), "raw_mean": float(vals.mean()), "mean": m,
                         "ci_low": lo, "ci_high": hi,
                         "verdict": ("better" if lo > 0 else "worse" if hi < 0 else "can't tell yet")
                         if not np.isnan(lo) else "too few"})
    return sort_bands(pd.DataFrame(rows))


def sort_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Put price bands in price order ($0-5, $5-10, ... $100+) instead of alphabetical."""
    if df.empty or "price_band" not in df:
        return df
    order = {b: i for i, b in enumerate(A.band_order(df["price_band"]))}
    keys = [c for c in ("horizon_days",) if c in df]
    return (df.assign(_o=df["price_band"].map(order)).sort_values(["_o"] + keys)
            .drop(columns="_o").reset_index(drop=True))


# ---- printing --------------------------------------------------------------------------------
PCT_COLS = ("mean", "median", "raw_mean", "ci_low", "ci_high", "mean_mid_return", "median_mid_return", "hit_rate", "mean_bid_return",
            "mean_underlying_dir", "mean_dir_ret", "median_dir_ret", "median_spread", "passed_filters",
            "pnl_pct", "spread_pct", "unrealized_plpc", "intraday_spread", "close_spread")


def fmt(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "  (no data yet)"
    d = df.copy()
    for c in d.columns:
        if c in PCT_COLS and pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}" if c not in ("hit_rate", "passed_filters")
                            else f"{v:.0%}")
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:,.2f}")
    return "\n".join("  " + line for line in d.to_string(index=False).splitlines())


class Report:
    def __init__(self, save: Optional[str] = None):
        self.save = Path(save) if save else None
        if self.save:
            self.save.mkdir(parents=True, exist_ok=True)
        self.lines = []

    def h(self, title):
        self.out(f"\n{'=' * 78}\n{title}\n{'=' * 78}")

    def out(self, text=""):
        print(text)
        self.lines.append(text)

    def table(self, name, df, note=None):
        if note:
            self.out(note)
        self.out(fmt(df))
        if self.save is not None and df is not None and len(df):
            df.to_csv(self.save / f"{name}.csv", index=False)

    def finish(self):
        if self.save is not None:
            (self.save / "report.txt").write_text("\n".join(self.lines))
            print(f"\nSaved report.txt and CSV tables to {self.save}/")


def spread_comparison(intraday: pd.DataFrame, followups: pd.DataFrame) -> pd.DataFrame:
    """Median bid/ask spread (% of mid) per stock price band: mid-session vs after the close."""
    from .research import price_band
    if intraday.empty or followups.empty:
        return pd.DataFrame()
    f = followups[(followups["bid"] > 0) & (followups["ask"] >= followups["bid"])].copy()
    f["date"] = pd.to_datetime(f["followup_date"]).dt.strftime("%Y-%m-%d")
    f["close_spread"] = (f["ask"] - f["bid"]) / ((f["ask"] + f["bid"]) / 2)
    m = intraday.merge(f[["date", "contract", "close_spread"]], on=["date", "contract"])
    if m.empty:
        return pd.DataFrame()
    m["price_band"] = m["entry_spot"].map(price_band)
    out = (m.groupby("price_band").agg(contracts=("contract", "count"),
                                       median=("spread_pct", "median"), raw_mean=("close_spread", "median"))
           .reset_index().rename(columns={"median": "median_spread", "raw_mean": "close_spread"}))
    out["intraday_spread"] = out.pop("median_spread")
    return sort_bands(out[["price_band", "contracts", "intraday_spread", "close_spread"]])


# ---- the report ------------------------------------------------------------------------------
def run(db: str, since: Optional[str] = None, save: Optional[str] = None) -> Report:
    t = load(db, since)
    r = Report(save)
    days = sorted(t["runs"]["run_date"].unique())
    r.out(f"OptionsBot report: {t['since']} to {days[-1] if days else t['since']}  ({len(days)} days with runs)")
    r.out(f"Logbook: {db}")

    # 1. Health
    r.h("1. HEALTH: did every run happen and finish?")
    runs = t["runs"]
    if runs.empty:
        r.out("  No runs in this period.")
    else:
        piv = runs.pivot_table(index="run_date", columns="command", values="run_id", aggfunc="count", fill_value=0)
        r.table("runs_per_day", piv.reset_index(), "Runs per day (trade 1, manage ~12, followup 1 expected on trading days):")
        bad = runs[runs["status"] != "ok"]
        r.out(f"\n  {len(bad)} of {len(runs)} runs did not finish OK.")
        if len(bad):
            r.table("failed_runs", bad[["run_date", "command", "status", "error"]].tail(10))

    # 2. Account
    r.h("2. ACCOUNT")
    acct = t["account"].dropna(subset=["equity"])
    if acct.empty:
        r.out("  No account snapshots.")
    else:
        first, last = acct.iloc[0], acct.iloc[-1]
        r.out(f"  Equity       ${first['equity']:,.0f} -> ${last['equity']:,.0f}  ({last['equity'] - first['equity']:+,.0f}, "
              f"{last['equity'] / first['equity'] - 1:+.2%})")
        r.out(f"  Cash         ${last['cash']:,.0f}   Buying power ${last['buying_power']:,.0f}")
        r.out("  (Equity includes anything else in this paper account, e.g. the stock bot.)")

    # 3. Trading
    r.h("3. TRADING")
    d = t["decisions"]
    if d.empty:
        r.out("  No decisions logged.")
    else:
        counts = d.groupby(["action", "submitted"]).size().rename("n").reset_index()
        counts["submitted"] = counts["submitted"].map({1: "sent", 0: "not sent"})
        r.table("decision_counts", counts, "Decisions (BUY/SELL/CANCEL sent to Alpaca, IGNORE = risk rules said no):")
        ign = d[d["action"] == "IGNORE"]
        if len(ign):
            cats = A.reasons_table(ign, "reason").head(6).rename("n").reset_index()
            cats.columns = ["why ignored", "n"]
            r.table("ignore_reasons", cats, "\nWhy candidates were passed over:")
        sells = d[(d["action"] == "SELL")]
        if len(sells):
            why = sells["reason"].str.extract(r"^([a-z\- ]+)")[0].str.strip().value_counts().rename("n").reset_index()
            why.columns = ["exit reason", "n"]
            r.table("exit_reasons", why, "\nExits:")
    o = t["orders"]
    opt = o[o["symbol"].astype(str).str.len() > 12] if not o.empty else o
    if len(opt):
        st = opt.groupby(["side", "status"]).size().rename("n").reset_index()
        filled = (opt["filled_qty"].fillna(0) > 0)
        r.table("option_orders", st, f"\nOption orders from Alpaca: {len(opt)} ({filled.mean():.0%} filled at least partly):")
    ct = t["closed"]
    r.out("\nClosed trades (real fills, all time):")
    r.out(fmt(A.closed_trade_summary(ct).to_frame().reset_index().rename(columns={"index": "", "summary": "value"})))
    pos = t["positions"]
    if len(pos):
        p = pos[["contract", "qty", "avg_entry", "bid", "ask", "unrealized_pl", "unrealized_plpc", "dte"]].copy()
        r.table("open_positions", p, f"\nOpen positions at the last run ({len(p)}; unrealised P&L "
                                     f"${p['unrealized_pl'].sum():+,.0f}):")

    # 4. Option results by role
    r.h("4. OPTION RESULTS since first seen, by what the bot did with them")
    f = t["followups"]
    if f.empty:
        r.out("  No follow-ups yet (the end-of-day followup job fills these).")
    else:
        at = A.followup_at_horizons(f, FOLLOW_H)
        r.table("option_results_by_role", A.summarise_followup(at, "role"),
                "mid = buy and sell at the mid price; bid = pessimistic (buy at ask, sell at bid).\n"
                "bought = real buys, ignored = qualified but the risk rules said no, passed = alternatives\n"
                "not chosen, sampled = research samples (any stock).")
        r.out("\n  Is 'bought' better than 'ignored'? (option return at the mid, 95% interval)")
        sub = at[at["role"].isin(["bought", "would_buy", "ignored"])].copy()
        sub["group"] = np.where(sub["role"] == "ignored", "ignored", "bought")
        rows = []
        for (g, h), x in sub.groupby(["group", "horizon_days"]):
            n, m, lo, hi = mean_ci(x["mid_return"])
            rows.append({"group": g, "horizon_days": h, "n": n, "median": x["mid_return"].median(),
                         "mean": m, "ci_low": lo, "ci_high": hi})
        r.table("bought_vs_ignored", pd.DataFrame(rows))

    # 5. Ranking
    r.h("5. RANKING: did high-scored candidates do better?")
    ro = A.rank_outcomes(f, d) if not f.empty and not d.empty else pd.DataFrame()
    r.table("ranking", ro, "Option return by score third (needs scored candidates with follow-ups):")

    # 6. Signal test
    r.h("6. SIGNAL TEST: breakouts across every optionable stock")
    sh, bars = t["shadow"], t["bars"]
    if sh.empty:
        r.out("  No shadow signals yet.")
    else:
        fwd = excess_returns(A.shadow_forward(sh, bars, SHADOW_H))
        bo = fwd[fwd["breakout_side"].notna()]
        r.out(f"  {sh['date'].nunique()} days, {sh['symbol'].nunique():,} stocks, {len(bo):,} breakouts "
              f"({(bo['breakout_side'] == 'call').sum()} call, {(bo['breakout_side'] == 'put').sum()} put).")
        r.out("  'excess' = the stock's move in the breakout direction MINUS the average stock's move\n"
              "  that day. Positive means the breakout beat the crowd.\n"
              "  mean = average with the most extreme 5% of moves clipped (so a few freak moves can't\n"
              "  dominate); raw_mean = plain average; ci = 95% interval of the clipped mean, which the\n"
              "  verdict uses. If raw_mean and median disagree a lot, a few outliers are at work.")
        r.table("signal_overall", ci_table(bo, ["breakout_side"], "excess", SHADOW_H), "\nAll breakouts:")
        r.table("signal_by_price_band", ci_table(bo, ["price_band"], "excess", SHADOW_H), "\nBy stock price band ($):")
        b2 = bo.assign(volume=pd.cut(bo["rel_volume"], [0, 1.5, 3, np.inf], labels=["<1.5x", "1.5-3x", "3x+"]))
        r.table("signal_by_volume", ci_table(b2, ["volume"], "excess", SHADOW_H), "\nBy relative volume on the breakout day:")
        b3 = bo.assign(tradable=bo["would_trade"].map({1: "passes bot filters", 0: "filtered out"}))
        r.table("signal_by_tradable", ci_table(b3, ["tradable"], "excess", SHADOW_H),
                "\nStocks the bot could trade vs the ones its price/liquidity filters drop:")

    # 7. Small accounts
    r.h("7. SMALL ACCOUNTS: option cost and results by stock price")
    samples = t["samples"]
    if samples.empty:
        r.out("  No option samples yet.")
    else:
        r.table("option_cost_by_band", A.sample_affordability(samples).astype({"price_band": str}),
                "One-contract cost at the mid ($), spread, and share passing the bot's filters:")
        fs = f[f["role"] == "sampled"].copy() if not f.empty else f
        if len(fs):
            from .research import price_band
            fs["price_band"] = fs["entry_spot"].map(price_band)
            out = A.summarise_followup(A.followup_at_horizons(fs, FOLLOW_H), "price_band")
            r.table("sampled_results_by_band", sort_bands(out), "\nHow the sampled options have done, by stock price band:")

    r.out("")
    r.table("spread_intraday_vs_close", spread_comparison(t["intraday"], f),
            "Spread during the session vs after the close, same contracts and days (the intraday\n"
            "job records the first; if it isn't scheduled yet this table is empty):")

    # 8. Market
    r.h("8. MARKET over the period")
    m = t["market"]
    if m.empty:
        r.out("  No market context yet.")
    else:
        spy = m["spy_close"].dropna()
        if len(spy) > 1:
            r.out(f"  SPY {spy.iloc[0]:,.2f} -> {spy.iloc[-1]:,.2f} ({spy.iloc[-1] / spy.iloc[0] - 1:+.2%})")
        mm = m[["date", "spy_ret_1d", "vixy_close", "pct_above_sma50", "call_breakouts", "put_breakouts"]].copy()
        mm["spy_ret_1d"] = mm["spy_ret_1d"].map(lambda v: "" if pd.isna(v) else f"{v:+.2%}")
        mm["pct_above_sma50"] = mm["pct_above_sma50"].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")
        r.table("market", mm, "Daily: SPY move, VIXY (volatility proxy), share of stocks above their 50-day, breakouts")

    r.h("CAVEATS")
    r.out("""  * One week is a tiny sample. Most days move together (the whole market rises or falls),
    so 1,000 breakouts over 5 days are closer to 5 independent results than 1,000. Treat any
    'better'/'worse' verdict as a hint to keep watching, not a conclusion.
  * Option results at 7 days only exist for contracts first seen 7+ days ago.
  * Paper fills are kinder than real ones; the bid-based return is the realistic case.
  * Re-run weekly: the same commands build up evidence as the data grows.""")
    r.finish()
    return r


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m optionsbot report", description=__doc__.split("\n")[0])
    p.add_argument("--db", default=os.environ.get("OPTIONSBOT_DB", DEFAULT_DB))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--since", help="first date to include, YYYY-MM-DD (default: first run)")
    g.add_argument("--days", type=int, help="only the last N calendar days")
    p.add_argument("--save", help="folder to write report.txt and CSV tables to")
    a = p.parse_args(argv)
    since = a.since or ((date.today() - timedelta(days=a.days)).isoformat() if a.days else None)
    pd.set_option("display.width", 200)
    run(a.db, since, a.save)


if __name__ == "__main__":
    main()
