"""Builds a realistic FAKE logbook so the analysis code can be tested, and the notebook
previewed, before any real paper-trading data exists.

It drives the real screener pieces (signals, contract filters, risk rules, exit rules and
the Logbook itself) over simulated prices, so the data has exactly the shape a real run
produces. Nothing here touches Alpaca.

    python -m tests.synthetic_logbook data/demo.db      # from the repo root
    OPTIONSBOT_DB=data/demo.db jupyter lab analysis/logbook_analysis.ipynb
"""
import contextlib
import io
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

from optionsbot.config import EXITS, SETTINGS
from optionsbot.contracts import evaluate_contracts
from optionsbot.exits import evaluate_exit
from optionsbot.followup import run_followup
from optionsbot.logbook import TABLES, Logbook, settings_snapshot
from optionsbot.orders import plan_trades
from optionsbot.risk import Exposure, underlying_of
from optionsbot.screener import log_plans
from optionsbot.signals import analyse_stock_detailed

UNIVERSE = ("AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "AMD", "SPY")
TOTAL_BARS = 330


def _make_bars(rng, end: pd.Timestamp) -> pd.DataFrame:
    """Random walk with drift that changes every ~60 days, so real trends and breakouts occur."""
    n = TOTAL_BARS
    drift = np.repeat(rng.normal(0.0008, 0.004, n // 60 + 1), 60)[:n]
    rets = rng.normal(drift, 0.015)
    close = rng.uniform(60, 400) * np.exp(np.cumsum(rets))
    idx = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({
        "open": close, "high": close * 1.005, "low": close * 0.995, "close": close,
        "volume": rng.uniform(3e6, 8e6, n), "vwap": close, "trade_count": 1000.0,
    }, index=idx)


def _occ(sym: str, expiry: date, side: str, strike: float) -> str:
    return f"{sym}{expiry:%y%m%d}{'C' if side == 'call' else 'P'}{int(round(strike * 1000)):08d}"


def _fake_chain(rng, sym, side, spot, rvol, day, dte=40):
    expiry = day + timedelta(days=dte)
    contracts, snaps = [], {}
    for k in np.linspace(0.98, 1.03, 6):
        strike = round(spot * k, 0)
        symbol = _occ(sym, expiry, side, strike)
        iv = float(rvol * rng.uniform(0.8, 1.6))
        mid = max(0.3, spot * iv * np.sqrt(dte / 365) * 0.18 * (1 - abs(k - 1)))
        half = mid * rng.uniform(0.005, 0.12)
        contracts.append(NS(symbol=symbol, strike_price=str(strike), expiration_date=expiry,
                            open_interest=str(int(rng.integers(20, 2000))), close_price=str(round(mid, 2))))
        snaps[symbol] = NS(
            latest_quote=NS(bid_price=round(mid - half, 2), ask_price=round(mid + half, 2),
                            bid_size=int(rng.integers(1, 40)), ask_size=int(rng.integers(1, 40))),
            latest_trade=NS(price=round(mid, 2), size=int(rng.integers(1, 10))),
            implied_volatility=iv,
            greeks=NS(delta=float(0.5 + (1 - k) * 4), gamma=0.04, theta=-0.05, vega=0.1, rho=0.01))
    return contracts, snaps


def _followup_clients(bars, i, day, rng, seen):
    """Fake Alpaca clients for the end-of-day follow-up: prices each contract with the same crude
    model used for held positions, from the quote it had when first seen."""
    spot_now = {s: float(bars[s]["close"].iloc[i]) for s in UNIVERSE}
    stock_df = pd.concat({s: bars[s].iloc[: i + 1].tz_localize("UTC") for s in UNIVERSE},
                         names=["symbol", "timestamp"])

    def snapshots(req):
        out = {}
        for sym in req.symbol_or_symbols:
            s = seen.get(sym)
            if s is None:
                continue
            ret = (1 if s["side"] == "call" else -1) * (spot_now[underlying_of(sym)] / s["spot"] - 1)
            held = (day - s["day"]).days
            spot_s = spot_now[underlying_of(sym)]
            intrinsic = max(spot_s - s["strike"], 0.0) if s["side"] == "call" else max(s["strike"] - spot_s, 0.0)
            model = max(0.05, s["mid"] * (1 + 10 * ret) - s["mid"] * 0.012 * held)
            price = max(model, intrinsic) * float(rng.uniform(0.97, 1.03))   # never below intrinsic value
            out[sym] = NS(
                latest_quote=NS(bid_price=round(price * 0.97, 2), ask_price=round(price * 1.03, 2),
                                bid_size=int(rng.integers(1, 40)), ask_size=int(rng.integers(1, 40))),
                latest_trade=NS(price=round(price, 2), size=int(rng.integers(1, 10))),
                implied_volatility=float(rng.uniform(0.2, 0.6)),
                greeks=NS(delta=0.5, gamma=0.04, theta=-0.05, vega=0.1, rho=0.01))
        return out

    return NS(trading=NS(get_calendar=lambda req: [NS(date=req.start)]),
              stock=NS(get_stock_bars=lambda req: NS(df=stock_df)),
              option=NS(get_option_snapshots=snapshots))


def _stamp(path: str, run_id: str, when: datetime) -> None:
    """Move a run (and everything logged under it) to a simulated time."""
    iso = when.isoformat(timespec="seconds")
    conn = sqlite3.connect(path)
    conn.execute("UPDATE runs SET run_date=?, started_at=?, finished_at=? WHERE run_id=?",
                 (when.date().isoformat(), iso, iso, run_id))
    for table in TABLES:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
        if table != "runs" and "ts" in cols:
            conn.execute(f"UPDATE {table} SET ts=? WHERE run_id=?", (iso, run_id))
    conn.commit()
    conn.close()


def _position_price(p: dict, spot_now: float, day: date) -> float:
    """Crude option price model: leveraged exposure to the underlying, minus time decay."""
    ret = p["dir"] * (spot_now / p["spot"] - 1)
    held = (day - p["opened"]).days
    return max(0.05, p["entry"] * (1 + 10 * ret) - p["entry"] * 0.012 * held)


def build(path: str, days: int = 60, seed: int = 7) -> str:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(date.today()).normalize()
    bars = {s: _make_bars(rng, end) for s in UNIVERSE}
    sim_idx = list(range(TOTAL_BARS - days, TOTAL_BARS))

    positions, unfilled, seen = {}, [], {}

    for i in sim_idx:
        day = bars[UNIVERSE[0]].index[i].date()
        spot_now = {s: float(bars[s]["close"].iloc[i]) for s in UNIVERSE}

        # ---- manage run -----------------------------------------------------------
        log = Logbook(command="manage", submit=True, paper=True, settings=settings_snapshot(), path=path)
        log.account({"equity": "100000", "cash": "90000", "buying_power": "180000",
                     "portfolio_value": "100000", "status": "ACTIVE"})

        if unfilled:
            log.orders([NS(id=u["id"], symbol=u["contract"], side="buy", qty=str(u["qty"]),
                           filled_qty="0", limit_price=str(u["limit"]), status="new",
                           submitted_at=datetime.now(timezone.utc)) for u in unfilled])
            for u in unfilled:
                log.decision("CANCEL", f"unfilled for over {EXITS.stale_order_minutes} min",
                             symbol=u["symbol"], contract=u["contract"], qty=u["qty"],
                             limit_price=u["limit"], submitted=True, order_id=u["id"])
            unfilled = []

        snaps, quotes = [], {}
        for contract, p in list(positions.items()):
            price = _position_price(p, spot_now[p["symbol"]], day)
            bid, ask = round(price * 0.98, 2), round(price * 1.02, 2)
            quotes[contract] = (bid, ask)
            pl = (price - p["entry"]) * p["qty"] * 100
            snaps.append(NS(symbol=contract, qty=str(p["qty"]), avg_entry_price=str(p["entry"]),
                            current_price=str(round(price, 2)), market_value=str(round(price * p["qty"] * 100, 2)),
                            unrealized_pl=str(round(pl, 2)), unrealized_plpc=str(round(price / p["entry"] - 1, 4))))
            d = evaluate_exit(contract, p["entry"], bid, ask, day, EXITS)
            if d.sell:
                log.decision("SELL", d.reason, symbol=p["symbol"], contract=contract, qty=p["qty"],
                             limit_price=d.limit_price, submitted=True, order_id=f"sell-{contract}-{day}")
                del positions[contract]
            else:
                log.decision("KEEP", d.reason, symbol=p["symbol"], contract=contract, qty=p["qty"])
        log.positions(snaps, quotes, day)
        log.finish("ok")
        log.conn.close()
        _stamp(path, log.run_id, datetime(day.year, day.month, day.day, 14, 0, tzinfo=timezone.utc))

        # ---- trade run ------------------------------------------------------------
        log = Logbook(command="trade", submit=True, paper=True, settings=settings_snapshot(), path=path)
        log.account({"equity": "100000", "cash": "90000", "buying_power": "180000",
                     "portfolio_value": "100000", "status": "ACTIVE"})
        candidates = []
        for sym in UNIVERSE:
            df = bars[sym].iloc[: i + 1]
            log.bars(sym, df)
            signal, rec = analyse_stock_detailed(df, SETTINGS)
            if signal is None:
                rec["contract_result"] = "not attempted (no signal)"
                log.underlying_scan({"symbol": sym, **rec})
                continue
            contracts, snaps_ = _fake_chain(rng, sym, signal.side, signal.price, signal.realised_vol, day)
            rows = evaluate_contracts(contracts, snaps_, sym, signal.side, signal.price,
                                      signal.realised_vol, SETTINGS, day)
            for r in rows:
                log.contract(r)
                if r["status"] != "rejected":
                    seen.setdefault(r["contract"], {"mid": r["mid"], "spot": signal.price,
                                                    "side": signal.side, "day": day, "strike": r["strike"]})
            sel = [r for r in rows if r["status"] == "selected"]
            if sel:
                rec["contract_result"] = f"selected {sel[0]['contract']} of {len(rows)} contracts"
                best = {k: v for k, v in sel[0].items() if k != "raw_json"}
                candidates.append({"symbol": sym, "side": signal.side, "spot": round(signal.price, 2), **best})
            else:
                rec["contract_result"] = f"none of {len(rows)} contracts passed filters"
                rec["reject_reason"] = rec["contract_result"]
            log.underlying_scan({"symbol": sym, **rec})

        if candidates:
            exposure = Exposure(len(positions),
                                sum(p["entry"] * p["qty"] * 100 for p in positions.values()),
                                frozenset(p["symbol"] for p in positions.values()))
            plans = plan_trades(pd.DataFrame(candidates), exposure)
            order_ids = {}
            for p in plans:
                d = p["decision"]
                if not d.approved:
                    continue
                order_ids[p["contract"]] = f"buy-{p['contract']}-{day}"
                row = next(c for c in candidates if c["contract"] == p["contract"])
                if rng.random() < 0.85:
                    positions[p["contract"]] = {
                        "symbol": p["symbol"], "qty": d.qty, "entry": d.limit_price, "opened": day,
                        "spot": spot_now[p["symbol"]], "dir": 1 if row["side"] == "call" else -1}
                else:
                    unfilled.append({"id": order_ids[p["contract"]], "symbol": p["symbol"],
                                     "contract": p["contract"], "qty": d.qty, "limit": d.limit_price})
            log_plans(log, plans, order_ids, True)
        log.finish("ok")
        log.conn.close()
        _stamp(path, log.run_id, datetime(day.year, day.month, day.day, 15, 0, tzinfo=timezone.utc))

        # ---- end-of-day follow-up (the real code, fake market data) ------------------
        log = Logbook(command="followup", submit=False, paper=True, settings=settings_snapshot(), path=path)
        with contextlib.redirect_stdout(io.StringIO()):
            run_followup(_followup_clients(bars, i, day, rng, seen), log, today=day)
        log.finish("ok")
        log.conn.close()
        _stamp(path, log.run_id, datetime(day.year, day.month, day.day, 21, 20, tzinfo=timezone.utc))

    # one failed run, so run-health charts have something to show
    bad = Logbook(command="trade", submit=False, paper=True, settings=settings_snapshot(), path=path)
    bad.finish("error", "RuntimeError: simulated data feed outage")
    bad.conn.close()
    _stamp(path, bad.run_id, datetime(end.year, end.month, end.day, 16, 0, tzinfo=timezone.utc))
    return path


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/demo.db"
    import os
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    if os.path.exists(target):
        sys.exit(f"{target} already exists; delete it first so fake data never mixes with real data.")
    print(f"Built fake logbook at {build(target)}")
