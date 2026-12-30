"""Backtest: does the breakout signal work across market conditions, and which direction cap helps?

    python -m optionsbot backtest --sample 500      # quick look: 500 random stocks
    python -m optionsbot backtest                   # every option-enabled stock, 5 years
    python -m optionsbot backtest --no-fetch        # re-run on the history already downloaded

Read-only: it never places an order. Price history goes in its own file (data/history.db), so the
live logbook is untouched. The download can be interrupted: run it again and it carries on.

Part 1, the signal: every breakout in a stock the bot could trade, followed for 1-20 days from the
next day's open, split by the market's state at the time (see `regimes`).

Part 2, the caps: replays the bot's own rules (best-ranked first, 4 new trades a day, 1.5% of
equity each, 10% in total, one per stock, +50% / -50% / 7-day exits) under different limits on how
much may point the same way.

IMPORTANT: past option prices aren't available here, so part 2 MODELS them (Black-Scholes,
at-the-money, 45 days, volatility fixed at entry). Use it to compare policies with one another. It
is not an estimate of what the bot would have earned.
"""
import argparse
import os
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import RANK, RISK, SETTINGS, Settings
from .report import Report

HORIZONS = (1, 5, 10, 20, 40, 60)
CLIP = (-0.5, 1.0)       # halving / doubling: symmetric, so freak moves are tamed without a bias
PATH_DAYS = 29            # closes kept after entry: enough to reach the 7-days-to-expiry exit
DTE = 45
CAL = 7 / 5               # calendar days per trading day
MARKET = "SPY"
STATES = ("established up", "early up", "flux", "early down", "established down")


# ---- market state ---------------------------------------------------------------------------
def regimes(close: pd.Series, established_days: int = 20) -> pd.DataFrame:
    """The market's state each day, using only data up to that day.

    up:    SPY above its 50-day average AND its 20-day average above its 50-day
    down:  the mirror image
    flux:  anything else (the two disagree, so the market is turning or going sideways)
    An up or down state is 'early' until it has lasted `established_days` in a row."""
    s20, s50 = close.rolling(20).mean(), close.rolling(50).mean()
    state = pd.Series(np.where((close > s50) & (s20 > s50), 1, np.where((close < s50) & (s20 < s50), -1, 0)),
                      index=close.index)
    streak = state.groupby((state != state.shift()).cumsum()).cumcount() + 1
    name = np.select([(state == 1) & (streak >= established_days), state == 1,
                      (state == -1) & (streak >= established_days), state == -1],
                     ["established up", "early up", "established down", "early down"], "flux")
    vol = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(252)
    out = pd.DataFrame({"state": state, "streak": streak, "regime": name, "market_vol": vol})
    return out[s50.notna()]


# ---- cap policies -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Policy:
    """Largest share of the total options budget allowed in calls and in puts, per market state."""
    name: str
    established: Tuple[float, float] = (1.0, 1.0)    # (with the trend, against it)
    early: Tuple[float, float] = (1.0, 1.0)
    flux: float = 1.0                                # each direction
    high_vol: Optional[float] = None                 # above this market volatility, halve every cap

    def cap(self, side: str, regime: str, vol: float) -> float:
        if regime == "flux":
            c = self.flux
        else:
            with_trend = (side == "call") == regime.endswith("up")
            pair = self.established if regime.startswith("established") else self.early
            c = pair[0] if with_trend else pair[1]
        if self.high_vol is not None and vol > self.high_vol:
            c *= 0.5
        return c


POLICIES = (
    Policy("A no cap (today)"),
    Policy("B fixed 60%", (0.6, 0.6), (0.6, 0.6), 0.6),
    Policy("C variable", (0.9, 0.25), (0.65, 0.4), 0.5),
    Policy("D variable, small in flux", (0.9, 0.25), (0.65, 0.4), 0.3),
    Policy("E as D, halved when volatile", (0.9, 0.25), (0.65, 0.4), 0.3, high_vol=0.25),
)


# ---- price history ------------------------------------------------------------------------------
def open_history(path: str) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS bars (symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL,
            volume REAL, PRIMARY KEY (symbol, date)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS fetched (symbol TEXT PRIMARY KEY, days INTEGER, fetched_on TEXT);""")
    return conn


def fetch_history(clients, conn, symbols: List[str], years: float, s: Settings = SETTINGS, chunk: int = 25) -> None:
    """Download split-adjusted daily bars, a few stocks at a time (keeps memory low on a small VM)."""
    from .data import get_daily_bars
    from .logbook import pd_dates
    days = int(years * 365) + 300                    # extra so the 200-day average exists from the start
    done = {r[0] for r in conn.execute("SELECT symbol FROM fetched WHERE days >= ?", (days,))}
    todo = [x for x in symbols if x not in done]
    print(f"History: {len(symbols) - len(todo)} stocks already stored, {len(todo)} to download", flush=True)
    for i in range(0, len(todo), chunk):
        part, failed = todo[i:i + chunk], set()
        bars = get_daily_bars(clients, part, s, days=days, failed=failed)
        if len(bars):
            df = bars.reset_index()
            rows = zip(df["symbol"], pd_dates(df["timestamp"]), *(df[c].astype(float) for c in
                                                                 ("open", "high", "low", "close", "volume")))
            conn.executemany("INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?)", rows)
        conn.executemany("INSERT OR REPLACE INTO fetched VALUES (?,?,?)",
                         [(x, days, date.today().isoformat()) for x in part if x not in failed])
        conn.commit()
        n = i + len(part)
        if n % 500 < chunk or n == len(todo):
            print(f"  {n:,} of {len(todo):,} stocks downloaded", flush=True)


def load_bars(conn, symbols: List[str]) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM bars WHERE symbol IN ({','.join('?' * len(symbols))}) "
                             "ORDER BY symbol, date", conn, params=symbols)


# ---- events ----------------------------------------------------------------------------------------
def collect_events(conn, symbols: List[str], calendar: pd.Index, s: Settings = SETTINGS, chunk: int = 50):
    """Every tradable breakout, and the average move of ALL stocks from each day (for comparison).

    Entry is the next day's OPEN: the signal is only known once the day has closed."""
    from .research import indicators
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    # [0] every stock, [1] only those passing the bot's price and volume filters
    total = np.zeros((2, len(calendar), len(HORIZONS)))
    count = np.zeros_like(total)
    frames, paths = [], []
    for i in range(0, len(symbols), chunk):
        for sym, df in load_bars(conn, symbols[i:i + chunk]).groupby("symbol", sort=False):
            df = df[df["date"].isin(pos.index)].set_index("date")
            if len(df) < s.min_bars + 2:
                continue
            ind = indicators(df)
            o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
            day, n = pos[df.index].to_numpy(), len(df)
            entry = np.append(o[1:], np.nan)
            entry[entry <= 0] = np.nan
            padded = np.append(c, np.full(max(PATH_DAYS, max(HORIZONS)) + 1, np.nan))
            fwd = np.stack([padded[np.arange(n) + h] / entry - 1 for h in HORIZONS], axis=1)
            ok = np.isfinite(fwd) & (np.arange(n) >= s.min_bars - 1)[:, None]
            liquid = (c >= s.min_price) & (ind["avg_dollar_volume"] >= s.min_dollar_volume).to_numpy()
            for k, use in enumerate((ok, ok & liquid[:, None])):
                total[k, day] += np.where(use, np.clip(np.nan_to_num(fwd), *CLIP), 0)    # one row per day
                count[k, day] += use
            pick = np.flatnonzero(ind["breakout_side"].notna().to_numpy() & (ind["bars"] >= s.min_bars).to_numpy()
                                  & liquid & np.isfinite(entry))
            if not len(pick):
                continue
            e = ind.iloc[pick]
            call = (e["breakout_side"] == "call").to_numpy()
            edge = np.where(call, e["close"] - e["prior_high"], e["prior_low"] - e["close"])
            frames.append(pd.DataFrame({
                "day": day[pick].astype(np.int32), "symbol": sym, "call": call, "entry": entry[pick].astype(np.float32),
                "breakout_atr": (edge / e["atr14"].to_numpy()).astype(np.float32),
                "rel_volume": e["rel_volume"].to_numpy(np.float32), "rvol": e["realised_vol"].to_numpy(np.float32),
                **{f"ret_{h}": np.clip(fwd[pick, k], *CLIP).astype(np.float32) for k, h in enumerate(HORIZONS)}}))
            paths.append(np.stack([padded[pick + 1 + k] / entry[pick] for k in range(PATH_DAYS)], axis=1).astype(np.float32))
    if not frames:
        return pd.DataFrame(), np.empty((0, PATH_DAYS), np.float32), (total, count)
    ev, joined = pd.concat(frames, ignore_index=True), np.concatenate(paths)
    frames.clear(), paths.clear()
    ev["symbol"] = ev["symbol"].astype("category")
    order = np.lexsort((ev["symbol"].cat.codes, ev["day"]))
    return ev.iloc[order].reset_index(drop=True), joined[order], (total, count)


# ---- option model ------------------------------------------------------------------------------------
def norm_cdf(x):
    """Normal CDF (Abramowitz & Stegun 7.1.26, error below 2e-7), so scipy isn't needed."""
    z = np.abs(x) / np.sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    erf = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * np.exp(-z * z)
    return np.where(x >= 0, 0.5 * (1 + erf), 0.5 * (1 - erf))


def option_value(spot, strike, years, vol, call):
    """Black-Scholes value, no interest or dividends."""
    sd = vol * np.sqrt(np.maximum(years, 1e-9))
    d1 = np.log(spot / strike) / sd + sd / 2
    c = spot * norm_cdf(d1) - strike * norm_cdf(d1 - sd)
    return np.where(call, c, c - spot + strike)


def model_options(ev: pd.DataFrame, paths: np.ndarray, chunk: int = 10_000, **kw):
    """_model_chunk over the events a slice at a time, to keep memory low."""
    call, rvol = ev["call"].to_numpy(), ev["rvol"].to_numpy(float)
    parts = [_model_chunk(call[i:i + chunk], rvol[i:i + chunk], paths[i:i + chunk], **kw)
             for i in range(0, max(len(ev), 1), chunk)]
    return tuple(np.concatenate(x) for x in zip(*parts))


def _model_chunk(call, rvol, paths, spread: float = 0.05, iv_rv: float = 1.1,
                 take: float = 0.5, stop: float = 0.5, min_dte: int = 7):
    """An at-the-money option on each event. Pays half the spread on the way in and out.

    Returns (cost per $1 of stock, daily value/cost marks at the bid, exit day index, return)."""
    vol = np.clip(rvol * iv_rv, 0.12, 2.5)[:, None]
    call = call[:, None]
    cost = option_value(1.0, 1.0, DTE / 365, vol, call)[:, 0] * (1 + spread / 2)
    left = np.maximum(DTE - CAL * np.arange(PATH_DAYS), 0)[None, :]
    marks = option_value(paths.astype(float), 1.0, left / 365, vol, call) * (1 - spread / 2) / cost[:, None]
    valid = np.isfinite(marks)
    hit = valid & ((marks >= 1 + take) | (marks <= 1 - stop) | (left <= min_dte))
    last = np.where(valid.any(1), PATH_DAYS - 1 - valid[:, ::-1].argmax(1), -1)      # last day with a price
    exit_day = np.where(hit.any(1), hit.argmax(1), last)
    ret = np.where(exit_day >= 0, marks[np.arange(len(marks)), np.maximum(exit_day, 0)] - 1, np.nan)
    ret = np.where(hit.any(1), ret, np.nan)          # still open when the data ends: no result yet
    return cost, marks.astype(np.float32), exit_day, ret


# ---- portfolio replay ----------------------------------------------------------------------------------
def rank_order(ev: pd.DataFrame, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Order in which each day's candidates are tried: the bot's score (the two parts known from
    stock data), or random when an rng is given."""
    if rng is not None:
        score = rng.random(len(ev))
    else:
        g = ev.groupby("day")
        score = (RANK.w_breakout * g["breakout_atr"].rank(pct=True).fillna(0.5)
                 + RANK.w_rel_volume * g["rel_volume"].rank(pct=True).fillna(0.5)).to_numpy()
    return np.lexsort((-score, ev["day"]))


def replay(ev, cost, marks, exit_day, reg: pd.DataFrame, n_days: int, policy: Policy, order: np.ndarray,
           start_equity: float = 70_000.0) -> dict:
    """Run the bot's sizing rules day by day. reg is indexed by day number."""
    day, call, entry = ev["day"].to_numpy(), ev["call"].to_numpy(), ev["entry"].to_numpy(float)
    sym = ev["symbol"].astype("category").cat.codes.to_numpy()
    regime, mvol = reg["regime"].to_dict(), reg["market_vol"].to_dict()
    starts = np.searchsorted(day[order], np.arange(n_days + 1))
    cash, held, curve, trades = start_equity, [], np.full(n_days, np.nan), []
    first = min(regime)
    for t in range(first + 1, n_days):               # signals from day t-1 are bought at t's open
        equity = cash + sum(h["cost"] * h["mark"] for h in held)
        budget, per_trade = RISK.max_total_premium_pct * equity, RISK.max_premium_pct_per_trade * equity
        used = {True: sum(h["cost"] for h in held if h["call"]), False: sum(h["cost"] for h in held if not h["call"])}
        owned, new = {h["sym"] for h in held}, 0
        for e in order[starts[t - 1]:starts[t]]:
            if new >= RISK.max_new_trades_per_run:
                break
            side = bool(call[e])
            if sym[e] in owned or exit_day[e] < 0:
                continue
            one = cost[e] * entry[e] * 100
            cap = policy.cap("call" if side else "put", regime[t - 1], mvol[t - 1]) * budget
            room = min(per_trade, budget - used[True] - used[False], cap - used[side])
            qty = int(room // one) if one > 0 else 0
            if qty < 1:
                continue
            paid = qty * one
            cash -= paid
            used[side] += paid
            owned.add(sym[e])
            new += 1
            held.append({"e": e, "t": t, "cost": paid, "mark": 1.0, "call": side, "sym": sym[e]})
        keep = []
        for h in held:
            k = t - h["t"]
            m = marks[h["e"], k] if k < PATH_DAYS else np.nan
            if np.isfinite(m):
                h["mark"] = float(m)
            if k >= exit_day[h["e"]]:
                cash += h["cost"] * h["mark"]
                trades.append((h["t"] - 1, h["call"], h["cost"], h["mark"] - 1))
            else:
                keep.append(h)
        held = keep
        curve[t] = cash + sum(h["cost"] * h["mark"] for h in held)
    return {"curve": curve[first + 1:], "days": np.arange(first + 1, n_days),
            "trades": pd.DataFrame(trades, columns=["day", "call", "cost", "ret"])}


def stats(curve: np.ndarray, start: float = 70_000.0) -> dict:
    c = np.insert(curve, 0, start)
    dd = (c / np.maximum.accumulate(c) - 1).min()
    week = (c[5:] / c[:-5] - 1).min() if len(c) > 5 else np.nan
    return {"total_return": c[-1] / start - 1, "max_drawdown": dd, "worst_5_days": week}


# ---- signal statistics ------------------------------------------------------------------------------------
def block_ci(day: np.ndarray, x: np.ndarray, block: int = 20, n_boot: int = 1000, seed: int = 0):
    """Mean with a 95% interval that resamples whole MONTHS of trading days, not single breakouts.
    Breakouts on the same days rise and fall together, so treating them as independent (as the
    weekly report does) makes results look far more certain than they are."""
    ok = np.isfinite(x)
    day, x = day[ok], x[ok]
    if not len(x):
        return 0, 0, np.nan, np.nan, np.nan
    b = np.unique(day // block, return_inverse=True)[1]
    s, n = np.bincount(b, x), np.bincount(b)
    if len(n) < 4:
        return len(x), len(n), float(x.mean()), np.nan, np.nan
    pick = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
    m = s[pick].sum(1) / n[pick].sum(1)
    return len(x), len(n), float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def signal_table(ev: pd.DataFrame, by: List[str], horizons=(5, 20)) -> pd.DataFrame:
    """'move' is what the stock did in the bet's direction; 'vs_avg' subtracts the average stock."""
    rows = []
    for key, g in ev.groupby(by, observed=True, sort=False):
        for h in horizons:
            n, months, m, lo, hi = block_ci(g["day"].to_numpy(), g[f"dir_{h}"].to_numpy(float), max(20, h))
            ex = block_ci(g["day"].to_numpy(), g[f"exc_{h}"].to_numpy(float), max(20, h))
            if n:
                rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "days_held": h, "n": n,
                             "blocks": months, "move": m, "ci_low": lo, "ci_high": hi, "vs_avg": ex[2],
                             "verdict": "too few" if np.isnan(lo) else "works" if lo > 0 else
                             "fails" if hi < 0 else "not proven"})
    return pd.DataFrame(rows)


# ---- the run ------------------------------------------------------------------------------------------------
def run(conn, symbols: List[str], save: Optional[str] = None, spread: float = 0.05, shuffles: int = 20,
        s: Settings = SETTINGS) -> Report:
    spy = load_bars(conn, [MARKET]).set_index("date")["close"]
    if len(spy) < 300:
        raise SystemExit("Not enough market history stored. Run without --no-fetch first.")
    cal = spy.index
    reg = regimes(spy)
    r = Report(save)
    r.out(f"Backtest: {cal[0]} to {cal[-1]}, {len(symbols):,} stocks", )
    print("Scanning every stock for breakouts...", flush=True)
    ev, paths, (total, count) = collect_events(conn, symbols, cal, s)
    avg = total[1] / np.maximum(count[1], 1)
    byday = reg.set_axis(np.arange(len(cal))[-len(reg):])
    first = max(s.min_bars, int(byday.index[0]))
    byday = byday.loc[first:]
    if not ev.empty:
        keep = (ev["day"] >= first).to_numpy()
        ev, paths = ev[keep].reset_index(drop=True), paths[keep]
    if ev.empty:
        r.out("No tradable breakouts found.")
        return r
    ev["regime"] = pd.Categorical(ev["day"].map(byday["regime"]), STATES, ordered=True)
    ev["year"] = pd.Categorical(np.array([d[:4] for d in cal])[ev["day"]])
    ev["bet"] = pd.Categorical(np.where(ev["call"], "call", "put"), ["call", "put"], ordered=True)
    sign = np.where(ev["call"], 1, -1).astype(np.float32)
    for k, h in enumerate(HORIZONS):
        ev[f"dir_{h}"] = sign * ev[f"ret_{h}"]
        ev[f"exc_{h}"] = ev[f"dir_{h}"] - sign * avg[ev["day"], k].astype(np.float32)

    r.h("1. THE MARKET: how often was it in each state?")
    mk = byday.groupby("regime").size().reindex(STATES).fillna(0).astype(int).rename("days").reset_index()
    mk["share"] = (mk["days"] / mk["days"].sum()).map("{:.0%}".format)
    mk.columns = ["state", "days", "share"]
    r.table("market_states", mk)
    now = byday.iloc[-1]
    r.out(f"\n  Now ({cal[-1]}): {now['regime']}, day {int(now['streak'])} of this state, "
          f"SPY volatility {now['market_vol']:.0%}")

    r.h("SANITY CHECK: buying with no signal at all, measured by the same code")
    bars = load_bars(conn, [MARKET])
    o, c = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
    rows = []
    for k, h in enumerate(HORIZONS):
        t = np.arange(first, len(c) - h)
        pool = [total[j, first:, k].sum() / max(count[j, first:, k].sum(), 1) for j in (0, 1)]
        rows.append({"days_held": h, "SPY": (c[t + h] / o[t + 1] - 1).mean(), "every stock": pool[0],
                     "stocks the bot could trade": pool[1]})
    sane = pd.DataFrame(rows)
    r.table("sanity", sane.assign(**{x: sane[x].map("{:+.2%}".format) for x in sane.columns[1:]}),
            f"  SPY went from {c[first]:,.2f} to {c[-1]:,.2f} ({c[-1] / c[first] - 1:+.0%}) over the days tested.\n"
            "  Average move after buying at the open on ANY day. If the market rose, these should be positive:")

    r.h("2. THE SIGNAL: did the stock move the right way after a breakout?")
    r.out("  move = average stock move in the direction of the bet, from the next day's open.\n"
          "  vs_avg = the same, minus what the average tradable stock did. You are paid on 'move'.\n"
          "  A put's move is positive when the stock FALLS.\n"
          "  The interval resamples whole months, so it allows for stocks moving together.")
    fmtd = lambda t: t.assign(**{c: t[c].map(lambda v: "" if pd.isna(v) else f"{v:+.2%}")
                                 for c in ("move", "ci_low", "ci_high", "vs_avg")}) if len(t) else t
    r.table("signal_overall", fmtd(signal_table(ev, ["bet"], HORIZONS)), "\nOverall:")
    r.table("signal_by_state", fmtd(signal_table(ev.sort_values(["regime", "bet"]), ["regime", "bet"])), "\nBy market state:")
    r.table("signal_by_year", fmtd(signal_table(ev.sort_values(["year", "bet"]), ["year", "bet"], (5,))), "\nBy year:")

    r.h("3. MODELLED OPTIONS: average return per trade")
    cost, marks, exit_day, ret = model_options(ev, paths, spread=spread)
    ev["opt"] = ret
    ev["free"] = model_options(ev, paths, spread=0.0, iv_rv=1.0)[3]
    rows = []
    for (g, b), x in ev.sort_values(["regime", "bet"]).groupby(["regime", "bet"], observed=True, sort=False):
        n, _, m, lo, hi = block_ci(x["day"].to_numpy(), x["opt"].to_numpy(float))
        rows.append({"state": g, "bet": b, "n": n, "before_costs": f"{x['free'].mean():+.1%}",
                     "after_costs": f"{m:+.1%}", "ci_low": f"{lo:+.1%}",
                     "ci_high": f"{hi:+.1%}", "win_rate": f"{(x['opt'] > 0).mean():.0%}"})
    r.table("options_by_state", pd.DataFrame(rows),
            f"At-the-money, {DTE} days, {spread:.0%} spread, the bot's exits (checked once a day).\n"
            "before_costs = no spread and options priced at fair volatility, i.e. the signal alone. A signal\n"
            "with no skill scores about 0% before costs; the gap to after_costs is what trading costs you:")

    r.h("4. DIRECTION CAPS: replaying the bot's rules")
    orders = [rank_order(ev)] + [rank_order(ev, np.random.default_rng(k)) for k in range(shuffles)]
    rows, years, curves = [], {}, {}
    for p in POLICIES:
        print(f"  replaying: {p.name}", flush=True)
        runs = [replay(ev, cost, marks, exit_day, byday, len(cal), p, o) for o in orders]
        st = pd.DataFrame([stats(x["curve"]) for x in runs])
        live, rest = st.iloc[0], st.iloc[1:] if shuffles else st
        rows.append({"policy": p.name, "trades": len(runs[0]["trades"]), "return": f"{live['total_return']:+.0%}",
                     "worst_fall": f"{live['max_drawdown']:.0%}", "worst_5_days": f"{live['worst_5_days']:.1%}",
                     "shuffled_return": f"{rest['total_return'].median():+.0%}",
                     "shuffled_range": f"{rest['total_return'].quantile(.1):+.0%} to {rest['total_return'].quantile(.9):+.0%}",
                     "shuffled_fall": f"{rest['max_drawdown'].median():.0%}"})
        c = pd.Series(np.median([x["curve"] for x in runs], axis=0), index=[cal[d] for d in runs[0]["days"]])
        curves[p.name] = c
        ends = c.groupby(c.index.str[:4]).last()
        years[p.name] = (ends / ends.shift(1).fillna(70_000.0) - 1).map("{:+.0%}".format)
    r.table("caps", pd.DataFrame(rows),
            "return / worst_fall use the bot's ranking. The shuffled columns repeat the replay with\n"
            f"each day's candidates in random order ({shuffles} times): if two policies differ by less than the\n"
            "shuffled range, the difference is luck.")
    r.table("caps_by_year", pd.DataFrame(years).T.rename_axis("policy").reset_index(), "\nReturn by year (median replay):")
    pol = pd.DataFrame([{"policy": p.name, "established (with/against)": f"{p.established[0]:.0%} / {p.established[1]:.0%}",
                         "early (with/against)": f"{p.early[0]:.0%} / {p.early[1]:.0%}", "flux (each way)": f"{p.flux:.0%}",
                         "halve above SPY vol": f"{p.high_vol:.0%}" if p.high_vol else "-"} for p in POLICIES])
    r.table("policies", pol, "\nWhat each policy allows, as a share of the 10% options budget:")
    if r.save is not None:
        pd.DataFrame(curves).to_csv(r.save / "equity_curves.csv", index_label="date")

    r.h("CAVEATS")
    r.out("""  * Option prices are modelled, not real. Volatility is held fixed, so the model misses it
    rising in sell-offs (helps puts) and falling in rallies (hurts them).
  * Only stocks that exist and have options TODAY are included. Companies that failed or were
    bought are missing, which flatters calls and hurts puts.
  * The live bot buys mid-morning using that day's price so far. Here it buys at the next open.
  * The policies were fixed before seeing any results. Picking the best of many after the fact
    is how backtests mislead: prefer a policy that is decent in every year over the top one.""")
    r.finish()
    return r


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m optionsbot backtest", description=__doc__.split("\n")[0])
    p.add_argument("--years", type=float, default=5)
    p.add_argument("--sample", type=int, help="use this many random stocks instead of all of them")
    p.add_argument("--no-fetch", action="store_true", help="use only the history already downloaded")
    p.add_argument("--spread", type=float, default=0.05, help="option bid/ask spread assumed (0.05 = 5%%)")
    p.add_argument("--history", default=os.environ.get("OPTIONSBOT_HISTORY", "data/history.db"))
    p.add_argument("--save", help="folder to write report.txt and CSV tables to")
    a = p.parse_args(argv)
    pd.set_option("display.width", 200)
    conn = open_history(a.history)
    if a.no_fetch:
        symbols = [r[0] for r in conn.execute("SELECT symbol FROM fetched ORDER BY symbol")]
    else:
        from .config import Credentials
        from .data import Clients
        from .universe import resolve_universe
        clients = Clients(Credentials.from_env())
        symbols, source = resolve_universe(clients, SETTINGS)
        print(f"Universe: {source}")
    if a.sample and a.sample < len(symbols):
        symbols = sorted(np.random.default_rng(0).choice(symbols, a.sample, replace=False).tolist())
    if not a.no_fetch:
        fetch_history(clients, conn, sorted(set(symbols) | {MARKET}), a.years)
    run(conn, symbols, a.save, a.spread)


if __name__ == "__main__":
    main()
