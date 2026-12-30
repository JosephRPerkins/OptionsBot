"""Compare signals and holding styles on the history downloaded by `backtest`. Read-only.

    python -m optionsbot compare --save reports/compare
    python -m optionsbot compare --sample 500

The rules below were fixed BEFORE seeing any results. Each one is judged on the earlier years.
Only those that look promising there are then checked on the most recent 18 months, which are
held back: a rule that was lucky in the early years usually falls apart there.

Option prices are modelled (Black-Scholes, at-the-money, volatility fixed at entry), as in
backtest.py: use them to compare rules, not to predict profit.
"""
import argparse
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .backtest import CAL, CLIP, MARKET, block_ci, load_bars, norm_cdf, open_history
from .config import SETTINGS, Settings
from .report import Report

HOLD = 60                 # longest hold, trading days
HOLDOUT = 378             # last 18 months of trading days, held back
COOLDOWN = 20             # one trade per stock per rule in this many days
REBALANCE = 21            # momentum and the no-signal baseline pick stocks once a month
RATE = 0.03               # interest rate: matters for long-dated calls


@dataclass(frozen=True)
class Style:
    dte: int                      # days to expiry when bought
    max_days: int                 # sell after this many trading days
    take: Optional[float] = None  # profit target and stop, as a share of the cost
    stop: Optional[float] = None
    vol_days: int = 20            # days of past volatility used to price the option


SHORT = Style(45, 28, 0.5, 0.5, 20)
LONG = Style(150, HOLD, vol_days=120)


@dataclass(frozen=True)
class Rule:
    name: str
    signal: str
    style: Style
    trend_exit: Optional[int] = None    # sell once the stock closes below this moving average
    puts: bool = False
    about: str = ""


RULES = (
    Rule("1 today's bot", "breakout", SHORT, None, True, "20-day breakout, calls and puts, 45-day options, sell at +/-50%"),
    Rule("2 breakout, long hold", "breakout", LONG, 50, about="the same breakout, calls only, 5-month options"),
    Rule("3 heavy volume, long hold", "heavy", LONG, 50, about="as 2, but only on 3x normal volume or more"),
    Rule("4 momentum, long hold", "momentum", LONG, 50, about="top 10% of stocks by 12-month return (skipping the last month), above their 50-day"),
    Rule("5 dip in uptrend, long hold", "dip", LONG, 200, about="stock in a long uptrend with RSI under 35"),
    Rule("0 no signal, long hold", "any", LONG, None, about="any stock the bot could trade: the baseline to beat"),
)


def option_price(spot, strike, years, vol, call, rate=RATE):
    t = np.maximum(years, 1e-9)
    sd, pv = vol * np.sqrt(t), strike * np.exp(-rate * t)
    d1 = np.log(spot / pv) / sd + sd / 2
    c = spot * norm_cdf(d1) - pv * norm_cdf(d1 - sd)
    return np.where(call, c, c - spot + pv)


def option_trades(paths, call, vol, style: Style, trend_day, spread, iv_rv=1.1):
    """Returns (cost per $1 of stock, return, days held). NaN return = still open when the data ends."""
    n = style.max_days
    p, call, vol = paths[:, :n], call[:, None], np.clip(vol * iv_rv, 0.12, 2.5)[:, None]
    cost = option_price(1.0, 1.0, style.dte / 365, vol, call)[:, 0] * (1 + spread / 2)
    left = np.maximum(style.dte - CAL * np.arange(n), 0)[None, :]
    marks = option_price(p, 1.0, left / 365, vol, call) * (1 - spread / 2) / cost[:, None]
    ok = np.isfinite(marks)
    hit = np.zeros_like(ok)
    if style.take is not None:
        hit |= marks >= 1 + style.take
    if style.stop is not None:
        hit |= marks <= 1 - style.stop
    hit |= np.arange(n)[None, :] >= trend_day[:, None]
    hit[:, -1] = True
    hit &= ok
    day = hit.argmax(1)
    return cost, np.where(hit.any(1), marks[np.arange(len(marks)), day] - 1, np.nan), day + 1


def spaced(idx: np.ndarray, gap: int = COOLDOWN) -> np.ndarray:
    """Keep the first signal, then ignore repeats for `gap` days."""
    out, last = [], -10**9
    for i in idx:
        if i - last >= gap:
            out.append(i)
            last = i
    return np.array(out, dtype=int)


def stock_trades(sym: str, df: pd.DataFrame, day: np.ndarray, s: Settings, spread: float):
    """All rules on one stock. Returns (list of trade frames, liquid mask, forward returns)."""
    from .research import indicators
    ind = indicators(df)
    o, c, n = df["open"].to_numpy(float), df["close"].to_numpy(float), len(df)
    entry = np.append(o[1:], np.nan)
    entry[entry <= 0] = np.nan
    pad = np.append(c, np.full(HOLD + 1, np.nan))
    fwd = np.stack([pad[np.arange(n) + h] / entry - 1 for h in (5, HOLD)], axis=1)
    close = ind["close"]
    logret = np.log(close / close.shift(1))
    vols = {d: (logret.rolling(d).std() * np.sqrt(252)).to_numpy() for d in (20, 120)}
    mom = (close.shift(21) / close.shift(252) - 1).to_numpy()
    liquid = ((ind["bars"] >= 253) & (close >= s.min_price) & (ind["avg_dollar_volume"] >= s.min_dollar_volume)).to_numpy()
    liquid = liquid & np.isfinite(entry) & np.isfinite(vols[120]) & np.isfinite(vols[20])
    side = ind["breakout_side"].to_numpy(object)
    up = (side == "call")
    signals = {
        "breakout": up, "heavy": up & (ind["rel_volume"] >= 3).to_numpy(),
        "dip": ((close > ind["sma200"]) & (ind["sma50"] > ind["sma200"]) & (ind["rsi14"] < 35)).to_numpy(),
        "any": day % REBALANCE == 0, "momentum": (day % REBALANCE == 0) & np.isfinite(mom),   # above its 50-day too: see collect
    }
    below = {k: (close < ind[f"sma{k}"]).to_numpy() for k in (50, 200)}
    out = []
    for j, rule in enumerate(RULES):
        parts = [(signals[rule.signal], True)] + ([(side == "put", False)] if rule.puts else [])
        for mask, call in parts:
            i = spaced(np.flatnonzero(mask & liquid))
            if not len(i):
                continue
            paths = np.stack([pad[i + 1 + k] / entry[i] for k in range(HOLD)], axis=1)
            trend = np.full(len(i), 10**6)
            if rule.trend_exit:                      # seen at one close, sold at the next
                brk = np.append(below[rule.trend_exit], np.zeros(HOLD + 1, bool))
                w = np.stack([brk[i + 1 + k] for k in range(HOLD)], axis=1)
                trend = np.where(w.any(1), w.argmax(1) + 1, 10**6)
            is_call = np.full(len(i), call)
            v = vols[rule.style.vol_days][i]
            cost, ret, held = option_trades(paths, is_call, v, rule.style, trend, spread)
            free = option_trades(paths, is_call, v, rule.style, trend, 0.0, 1.0)[1]
            sign = 1 if call else -1
            out.append(pd.DataFrame({
                "rule": np.int8(j), "day": day[i].astype(np.int32), "sign": np.int8(sign),
                "mom": mom[i].astype(np.float32), "above": ~below[50][i], "contract": (cost * entry[i] * 100).astype(np.float32),
                "ret": ret.astype(np.float32), "free": free.astype(np.float32), "held": held.astype(np.int16),
                "s5": np.clip(fwd[i, 0], *CLIP).astype(np.float32), "s60": np.clip(fwd[i, 1], *CLIP).astype(np.float32)}))
    return out, liquid, fwd


def collect(conn, symbols: List[str], cal: pd.Index, s: Settings, spread: float, chunk: int = 50):
    pos = pd.Series(np.arange(len(cal)), index=cal)
    total, count, frames = np.zeros((len(cal), 2)), np.zeros((len(cal), 2)), []
    for i in range(0, len(symbols), chunk):
        for sym, df in load_bars(conn, symbols[i:i + chunk]).groupby("symbol", sort=False):
            df = df[df["date"].isin(pos.index)].set_index("date")
            if len(df) < 260:
                continue
            day = pos[df.index].to_numpy()
            rows, liquid, fwd = stock_trades(sym, df, day, s, spread)
            use = np.isfinite(fwd) & liquid[:, None]
            total[day] += np.where(use, np.clip(np.nan_to_num(fwd), *CLIP), 0)
            count[day] += use
            frames += rows
    if not frames:
        return pd.DataFrame()
    t = pd.concat(frames, ignore_index=True)
    k = next(j for j, r in enumerate(RULES) if r.signal == "momentum")
    m = t["rule"] == k                                # momentum: keep each month's top 10%
    # (ranked among all tradable stocks), if the stock is also above its own trend average:
    # otherwise the trend exit would sell it the next day
    top = t["mom"].where(m).groupby(t["day"]).rank(pct=True) > 0.9
    t = t[~m | (top & t["above"])].reset_index(drop=True)
    avg = total / np.maximum(count, 1)
    d = t["day"].to_numpy()
    t["edge5"], t["edge60"] = t["sign"] * (t["s5"] - avg[d, 0]), t["sign"] * (t["s60"] - avg[d, 1])
    return t


def summarise(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for j, rule in enumerate(RULES):
        g = t[(t["rule"] == j) & t["ret"].notna()]
        if g.empty:
            continue
        d, block = g["day"].to_numpy(), 20 if rule.style is SHORT else HOLD
        n, blocks, m, lo, hi = block_ci(d, g["ret"].to_numpy(float), block)
        edge = block_ci(d, g["edge5" if rule.style is SHORT else "edge60"].to_numpy(float), block)
        verdict = ("baseline" if rule.signal == "any" else "PASS" if lo > 0 and edge[3] > 0 else
                   "promising" if m > 0 and edge[2] > 0 else "fail")
        rows.append({"rule": rule.name, "trades": n, "blocks": blocks, "before_costs": g["free"].mean(), "after_costs": m,
                     "ci_low": lo, "ci_high": hi, "win_rate": (g["ret"] > 0).mean(), "median_trade": g["ret"].median(),
                     "stock_edge": edge[2], "edge_low": edge[3], "edge_high": edge[4], "days_held": g["held"].mean(),
                     "contract_$": g["contract"].median(), "verdict": verdict})
    return pd.DataFrame(rows)


def pretty(t: pd.DataFrame) -> pd.DataFrame:
    d = t.copy()
    for c in ("before_costs", "after_costs", "ci_low", "ci_high", "median_trade"):
        d[c] = d[c].map("{:+.1%}".format)
    for c in ("stock_edge", "edge_low", "edge_high"):
        d[c] = d[c].map("{:+.2%}".format)
    d["win_rate"] = d["win_rate"].map("{:.0%}".format)
    d["days_held"], d["contract_$"] = d["days_held"].map("{:.0f}".format), d["contract_$"].map("{:,.0f}".format)
    return d


def run(conn, symbols, save=None, spread: float = 0.05, s: Settings = SETTINGS) -> Report:
    spy = load_bars(conn, [MARKET]).set_index("date")["close"]
    if len(spy) < 260 + HOLDOUT + HOLD:
        raise SystemExit("Not enough history stored. Run `python -m optionsbot backtest` first.")
    cal, r = spy.index, Report(save)
    split = len(cal) - HOLDOUT
    print(f"Testing {len(RULES)} rules on {len(symbols):,} stocks...", flush=True)
    t = collect(conn, symbols, cal, s, spread)
    if t.empty:
        r.out("No trades found.")
        return r
    # a trade opened just before the split would finish inside the held-back period: leave it out
    early, late = t[t["day"] < split - HOLD - 1], t[t["day"] >= split]
    r.out(f"Signal comparison: {len(symbols):,} stocks, options modelled with a {spread:.0%} spread")
    for rule in RULES:
        r.out(f"  {rule.name:<28} {rule.about}")
    r.out(f"  'long hold' = 150-day calls, sold when the stock closes below its trend average (50-day, or\n"
          f"  200-day for dips) or after {HOLD} trading days.")

    r.h(f"1. EARLIER YEARS: {cal[int(early['day'].min())]} to {cal[split - HOLD - 2]}")
    a = summarise(early)
    r.table("early", pretty(a),
            "after_costs = average return per option trade; ci = its 95% range.\n"
            "stock_edge = how much the stock beat the average tradable stock (5 days for rule 1, 60 for the rest).\n"
            "PASS = both ranges above zero. promising = both averages above zero, but it could be luck.\n")
    r.h(f"2. HELD-BACK CHECK: {cal[split]} to {cal[-1]}")
    go = a.loc[a["verdict"].isin(["PASS", "promising"]), "rule"].tolist()
    if go:
        b = summarise(late)
        b = b[b["rule"].isin(go) | (b["verdict"] == "baseline")]
        r.table("held_back", pretty(b), "Only rules that got through part 1, plus the baseline:\n")
        good = b.loc[b["verdict"].isin(["PASS", "promising"]), "rule"].tolist()
        r.out(f"\n  Held up in both periods: {', '.join(good) if good else 'none'}")
    else:
        r.out("  Nothing got through part 1, so the held-back period stays unused for the next idea.")

    r.h("3. YEAR BY YEAR (earlier period only): average option return after costs")
    e = early[early["ret"].notna()].copy()
    e["year"], e["name"] = [cal[d][:4] for d in e["day"]], [RULES[j].name for j in e["rule"]]
    y = e.pivot_table(index="name", columns="year", values="ret", aggfunc="mean", observed=True)
    r.table("by_year", y.map(lambda v: "" if pd.isna(v) else f"{v:+.0%}").rename_axis("rule").reset_index())

    r.h("CAVEATS")
    r.out("""  * Option prices are modelled, with volatility fixed at entry and a 3% interest rate.
  * Only stocks that exist TODAY are included. That flatters every rule that buys calls, and
    momentum most of all. The no-signal baseline has the same bias, so compare against it.
  * A few big winners drive long-hold results: compare median_trade with after_costs.
  * Breakout results for the held-back months were already partly seen in `backtest`.
  * Results are per trade. Anything that holds up still needs a full account replay.""")
    r.finish()
    return r


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m optionsbot compare", description=__doc__.split("\n")[0])
    p.add_argument("--sample", type=int, help="use this many random stocks instead of all of them")
    p.add_argument("--spread", type=float, default=0.05, help="option bid/ask spread assumed (0.05 = 5%%)")
    p.add_argument("--history", default=os.environ.get("OPTIONSBOT_HISTORY", "data/history.db"))
    p.add_argument("--save", help="folder to write report.txt and CSV tables to")
    a = p.parse_args(argv)
    pd.set_option("display.width", 250)
    conn = open_history(a.history)
    symbols = [r[0] for r in conn.execute("SELECT symbol FROM fetched ORDER BY symbol")]
    if a.sample and a.sample < len(symbols):
        symbols = sorted(np.random.default_rng(0).choice(symbols, a.sample, replace=False).tolist())
    run(conn, symbols, a.save, a.spread)


if __name__ == "__main__":
    main()
