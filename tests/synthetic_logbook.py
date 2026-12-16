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
from optionsbot import research
from optionsbot.fills import sync_fills
from optionsbot.intraday import run_intraday
from optionsbot.followup import run_followup
from optionsbot.logbook import TABLES, Logbook, settings_snapshot
from optionsbot.orders import plan_trades
from optionsbot.ranking import breakout_atr, rank_candidates
from optionsbot.risk import Exposure, underlying_of
from optionsbot.screener import log_plans
from optionsbot.signals import analyse_stock_detailed

UNIVERSE = ("AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "AMD", "SPY")
TOTAL_BARS = 330
# Extra stocks seen only by the research collection: every price band, some thinly traded
EXTRA = tuple(f"R{a}{b}" for a in "ABC" for b in "ABCDEFGHIJKL")
EXTRA_PRICES = (2, 4, 7, 9, 15, 20, 35, 45, 70, 90, 150, 250) * 3
CONTEXT = ("QQQ", "IWM", "VIXY")
ALL = UNIVERSE + EXTRA + CONTEXT


def _make_bars(rng, end: pd.Timestamp, start_price=None, volume=(3e6, 8e6), vol=0.015) -> pd.DataFrame:
    """Random walk with drift that changes every ~60 days, so real trends and breakouts occur."""
    n = TOTAL_BARS
    drift = np.repeat(rng.normal(0.0008, 0.004, n // 60 + 1), 60)[:n]
    rets = rng.normal(drift, vol)
    close = (start_price or rng.uniform(60, 400)) * np.exp(np.cumsum(rets))
    gaps = rng.normal(0, vol / 2, n)
    idx = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({
        "open": close * (1 + gaps), "high": close * (1.005 + np.abs(gaps)), "low": close * (0.995 - np.abs(gaps)),
        "close": close, "volume": rng.uniform(*volume, n) * rng.lognormal(0, 0.4, n), "vwap": close,
        "trade_count": 1000.0,
    }, index=idx)


def _occ(sym: str, expiry: date, side: str, strike: float) -> str:
    return f"{sym}{expiry:%y%m%d}{'C' if side == 'call' else 'P'}{int(round(strike * 1000)):08d}"


def _fake_chain(rng, sym, side, spot, rvol, day, dte=40):
    expiry = day + timedelta(days=dte)
    contracts, snaps = [], {}
    for k in np.linspace(0.98, 1.03, 6):
        strike = round(spot * k, 0 if spot >= 25 else 1)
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
    spot_now = {s: float(bars[s]["close"].iloc[i]) for s in bars}
    stock_df = pd.concat({s: bars[s].iloc[: i + 1].tz_localize("America/New_York").tz_convert("UTC") for s in bars},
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

    def stock_bars(req):
        """Bars for the requested symbols, as many days back from the SIMULATED day as the request
        asks back from the real today (so the research collector's incremental logic works)."""
        back = (date.today() - pd.Timestamp(req.start).date()).days
        lo = pd.Timestamp(day - timedelta(days=back)).tz_localize("America/New_York")
        want = [x for x in req.symbol_or_symbols if x in bars]
        df = stock_df[stock_df.index.get_level_values(0).isin(want)]
        return NS(df=df[df.index.get_level_values(1) >= lo])

    chains = {}

    def option_contracts(req):
        sym = req.underlying_symbols[0]
        side = "call" if "call" in str(req.type).lower() else "put"
        spot = spot_now[sym]
        rvol = float(np.log(bars[sym]["close"].iloc[i - 20:i + 1]).diff().std() * np.sqrt(252))
        contracts, snaps_ = _fake_chain(rng, sym, side, spot, rvol, day)
        chains.update(snaps_)
        for c in contracts:
            seen.setdefault(c.symbol, {"mid": (snaps_[c.symbol].latest_quote.bid_price
                                               + snaps_[c.symbol].latest_quote.ask_price) / 2,
                                       "spot": spot, "side": side, "day": day, "strike": float(c.strike_price)})
        return NS(option_contracts=contracts)

    def snapshot(req):
        fresh = {x: chains[x] for x in req.symbol_or_symbols if x in chains}
        rest = [x for x in req.symbol_or_symbols if x not in chains]
        return {**fresh, **(snapshots(NS(symbol_or_symbols=rest)) if rest else {})}

    return NS(trading=NS(get_calendar=lambda req: [NS(date=req.start)],
                         get_option_contracts=option_contracts,
                         get_orders=lambda req: list(SIM_ORDERS), get=lambda path, params: []),
              stock=NS(get_stock_bars=stock_bars),
              option=NS(get_option_snapshot=snapshot))


SIM_ORDERS = []


def _order(oid, contract, side, qty, limit, fill, when):
    t = datetime(when.year, when.month, when.day, 15, 0, tzinfo=timezone.utc)
    return NS(id=oid, client_order_id=oid, symbol=contract, asset_class="us_option", side=side,
              order_type="limit", type="limit", time_in_force="day", qty=str(qty),
              filled_qty=str(qty if fill is not None else 0), limit_price=str(limit),
              filled_avg_price=None if fill is None else str(fill),
              status="filled" if fill is not None else "canceled", created_at=t, submitted_at=t,
              filled_at=t if fill is not None else None, canceled_at=None if fill is not None else t,
              expired_at=None, failed_at=None, updated_at=t, position_intent=None)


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
    for k, sym in enumerate(EXTRA):
        thin = k % 5 == 4
        bars[sym] = _make_bars(rng, end, EXTRA_PRICES[k], volume=(2e4, 8e4) if thin else (2e6, 3e7),
                               vol=0.03 if EXTRA_PRICES[k] < 10 else 0.02)
    bars["QQQ"] = _make_bars(rng, end, 450, (2e7, 4e7), 0.01)
    bars["IWM"] = _make_bars(rng, end, 200, (1e7, 3e7), 0.012)
    bars["VIXY"] = _make_bars(rng, end, 15, (2e6, 6e6), 0.04)
    SIM_ORDERS.clear()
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
                SIM_ORDERS.append(_order(f"sell-{contract}-{day}", contract, "sell", p["qty"], d.limit_price,
                                         round(d.limit_price * float(rng.uniform(0.98, 1.0)), 2), day))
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
                candidates.append({"symbol": sym, "side": signal.side, "spot": round(signal.price, 2), **best,
                                   "rel_volume": rec.get("rel_volume"),
                                   "breakout_atr": breakout_atr(signal.side, rec.get("price"), rec.get("prior_high"),
                                                                rec.get("prior_low"), rec.get("atr_pct"))})
            else:
                rec["contract_result"] = f"none of {len(rows)} contracts passed filters"
                rec["reject_reason"] = rec["contract_result"]
            log.underlying_scan({"symbol": sym, **rec})

        if candidates:
            exposure = Exposure(len(positions),
                                sum(p["entry"] * p["qty"] * 100 for p in positions.values()),
                                frozenset(p["symbol"] for p in positions.values()))
            plans = plan_trades(rank_candidates(pd.DataFrame(candidates)), exposure)
            order_ids = {}
            for p in plans:
                d = p["decision"]
                if not d.approved:
                    continue
                order_ids[p["contract"]] = f"buy-{p['contract']}-{day}"
                row = next(c for c in candidates if c["contract"] == p["contract"])
                filled = rng.random() < 0.85
                SIM_ORDERS.append(_order(order_ids[p["contract"]], p["contract"], "buy", d.qty, d.limit_price,
                                         round(d.limit_price * float(rng.uniform(0.99, 1.0)), 2) if filled else None, day))
                if filled:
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
        clients = _followup_clients(bars, i, day, rng, seen)
        with contextlib.redirect_stdout(io.StringIO()):
            symbols = list(UNIVERSE + EXTRA)
            research.collect_prices(clients, log, symbols + list(CONTEXT), day)
            shadow, ctx = research.shadow_scan(log, symbols, day)
            research.market_context(log, shadow, ctx)
            research.sample_options(clients, log, shadow, day, pause=0)
            sync_fills(clients, log, day)
            run_intraday(clients, log, day, force=True)
            run_followup(clients, log, today=day)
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
