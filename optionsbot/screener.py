"""Screener, trade planner, exit manager and data export. Paper trading only.

    python -m optionsbot                  # scan only, prints candidates
    python -m optionsbot trade            # scan + risk check, prints planned orders (dry run)
    python -m optionsbot trade --submit   # also sends approved orders to the PAPER account
    python -m optionsbot manage           # show stale orders and exits (dry run)
    python -m optionsbot manage --submit  # cancel/sell on the PAPER account
    python -m optionsbot followup         # end of day: re-price every contract looked at (read-only)
    python -m optionsbot export [--date YYYY-MM-DD]   # dump the logbook to CSV files

Every run writes everything it reads and decides to the SQLite logbook (see logbook.py).
"""
import argparse

import pandas as pd

from .config import RESEARCH, RISK, SETTINGS, Credentials, Settings
from .contracts import pick_contract
from .data import Clients, get_daily_bars
from .ranking import breakout_atr, rank_candidates
from .intraday import run_intraday
from .research import rebuild_prices, run_research
from .universe import prefilter, resolve_universe
from .alerts import Notifier, send_daily_summary, send_error, send_run_alert, send_test
from .followup import is_trading_day, market_today, run_followup
from .logbook import Logbook, export_csv, settings_snapshot
from .manage import manage
from .orders import load_exposure, plan_trades, require_paper, submit
from .signals import analyse_stock_detailed

DISPLAY_COLS = ["rank", "score", "symbol", "side", "spot", "contract", "strike", "expiry", "dte", "bid", "ask",
                "mid", "spread_pct", "open_interest", "iv", "iv_rv", "delta"]


def scan(clients: Clients, log: Logbook, s: Settings = SETTINGS) -> pd.DataFrame:
    """Scan the universe. Every symbol and every contract considered is logged."""
    universe, source = resolve_universe(clients, s)
    print(f"Universe: {source}")
    if s.universe_mode == "all_options":
        universe, dropped = prefilter(clients, universe, s)
        for symbol, rec in dropped.items():
            log.underlying_scan({"symbol": symbol, "contract_result": "not attempted (pre-screen)", **rec})
        print(f"Pre-screen: {len(universe)} liquid enough for a full scan, {len(dropped)} dropped")
    candidates = []
    for i in range(0, len(universe), s.bar_batch):   # one batch of full histories in memory at a time
        chunk = universe[i:i + s.bar_batch]
        bars = get_daily_bars(clients, chunk, s)
        available = set(bars.index.get_level_values(0)) if len(bars) else set()
        for symbol in chunk:
            if symbol not in available:
                log.underlying_scan({"symbol": symbol, "reject_reason": "no data returned"})
                continue

            df = bars.loc[symbol]
            log.bars(symbol, df)
            signal, rec = analyse_stock_detailed(df, s)

            if signal is None:
                rec["contract_result"] = "not attempted (no signal)"
                log.underlying_scan({"symbol": symbol, **rec})
                continue

            contract, result = pick_contract(
                clients, symbol, signal.side, signal.price, signal.realised_vol, s, log
            )
            rec["contract_result"] = result
            if contract is None:
                rec["reject_reason"] = result
            log.underlying_scan({"symbol": symbol, **rec})
            if contract is None:
                continue

            candidates.append({
                "symbol": symbol,
                "side": signal.side,
                "spot": round(signal.price, 2),
                **contract.to_dict(),
                "rel_volume": rec.get("rel_volume"),
                "breakout_atr": breakout_atr(signal.side, rec.get("price"), rec.get("prior_high"),
                                             rec.get("prior_low"), rec.get("atr_pct")),
            })
        del bars
    return rank_candidates(pd.DataFrame(candidates))


def log_plans(log: Logbook, plans, order_ids=None, submitted: bool = False) -> None:
    """Record every trade decision: BUY for approved plans, IGNORE for risk rejections."""
    order_ids = order_ids or {}
    for p in plans:
        d = p["decision"]
        if d.approved:
            err = p.get("submit_error")
            log.decision(
                "BUY", d.reason if not err else f"{d.reason}; submit failed: {err}",
                symbol=p["symbol"], contract=p["contract"], qty=d.qty,
                limit_price=d.limit_price, premium=d.premium,
                submitted=p["contract"] in order_ids, order_id=order_ids.get(p["contract"]),
                **_rank_fields(p),
            )
        else:
            log.decision("IGNORE", d.reason, symbol=p["symbol"], contract=p["contract"],
                         limit_price=d.limit_price, **_rank_fields(p))


def _rk(p) -> str:
    f = _rank_fields(p)
    return f"{f['rank']} (score {f['score']:.2f})" if f["rank"] is not None and f["score"] is not None else "-"


def _rank_fields(p) -> dict:
    rank, score = p.get("rank"), p.get("score")
    return {"rank": None if rank is None or pd.isna(rank) else int(rank),
            "score": None if score is None or pd.isna(score) else float(score),
            "score_detail": p.get("score_detail")}


def run_trade(clients: Clients, log: Logbook, candidates: pd.DataFrame, do_submit: bool) -> None:
    exposure = load_exposure(clients, log)
    per_trade, total = RISK.limits(exposure.equity)
    basis = f"equity ${exposure.equity:,.0f}" if exposure.equity else "equity unknown, fixed limits"
    print(f"\nLimits ({basis}): ${per_trade:,.0f} per trade, ${total:,.0f} total premium, "
          f"${exposure.committed_premium:,.0f} already committed")
    plans = plan_trades(candidates, exposure)
    print("Risk check:")
    for p in plans:
        d = p["decision"]
        if d.approved:
            print(f"  BUY  #{_rk(p)} {p['contract']} x{d.qty} @ {d.limit_price} (premium {d.premium})")
        else:
            print(f"  SKIP #{_rk(p)} {p['contract']}: {d.reason}")

    order_ids = submit(clients, plans) if do_submit else {}
    log_plans(log, plans, order_ids, do_submit)
    if not do_submit:
        print("\nDry run only. Re-run with --submit to place these on the paper account.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="optionsbot")
    sub = parser.add_subparsers(dest="cmd")
    trade = sub.add_parser("trade", help="plan (and optionally place) orders")
    trade.add_argument("--submit", action="store_true",
                       help="send approved orders to the paper account (default: dry run)")
    manage_cmd = sub.add_parser(
        "manage", help="cancel stale buy orders and sell positions that hit exit rules")
    manage_cmd.add_argument("--submit", action="store_true",
                            help="actually cancel/sell on the paper account (default: dry run)")
    followup = sub.add_parser(
        "followup", help="end of day: record what every contract the bot looked at is worth now")
    followup.add_argument("--force", action="store_true",
                          help="run even if the market was closed today")
    sub.add_parser("alert-test", help="send a test message to Telegram")
    intra = sub.add_parser("intraday", help="mid-session quote for every followed contract (read-only)")
    intra.add_argument("--force", action="store_true", help="run even if the market is closed")
    collect = sub.add_parser("collect", help="research data only: prices, shadow signals, market context, "
                                             "earnings, option samples, fills (read-only)")
    collect.add_argument("--force", action="store_true", help="run even if the market was closed today")
    collect.add_argument("--rebuild-prices", action="store_true",
                         help="one-off: re-fetch all stored prices split-adjusted and re-score past days")
    export = sub.add_parser("export", help="write the logbook to CSV files for analysis")
    export.add_argument("--date", help="only this run date, YYYY-MM-DD (default: everything)")
    export.add_argument("--out", help="output folder (default: data/exports/<date or all>)")
    args = parser.parse_args()

    if args.cmd == "export":
        print(f"Exported to {export_csv(out_dir=args.out, on_date=args.date)}")
        return

    notifier = Notifier.from_env()
    if args.cmd == "alert-test":
        raise SystemExit(0 if send_test(notifier) else 1)

    creds = Credentials.from_env()
    require_paper(creds)
    clients = Clients(creds)

    do_submit = bool(getattr(args, "submit", False))
    log = Logbook(command=args.cmd or "scan", submit=do_submit, paper=creds.paper,
                  settings=settings_snapshot())
    print(f"Logging to {log.path} (run {log.run_id})")
    if not notifier.enabled and args.cmd in ("trade", "manage", "followup"):
        print("Telegram alerts are off (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to turn them on).")

    try:
        if args.cmd == "manage":
            manage(clients, submit=do_submit, log=log)
        elif args.cmd == "intraday":
            run_intraday(clients, log, market_today(), force=args.force)
        elif args.cmd in ("followup", "collect"):
            try:   # end-of-day account snapshot, so the daily summary shows closing equity and cash
                log.account(clients.trading.get_account())
            except Exception as e:
                print(f"WARNING: could not read the account: {type(e).__name__}: {e}")
            day = market_today()
            open_day = args.force or is_trading_day(clients, day)
            if args.cmd == "followup":   # first, so the follow-ups are saved even if research fails
                counts = run_followup(clients, log, force=args.force)
            if args.cmd == "collect" and getattr(args, "rebuild_prices", False):
                rebuild_prices(clients, log, day)
            elif (args.cmd == "collect" or RESEARCH.enabled) and open_day:
                run_research(clients, log, day)
            elif not open_day:
                print(f"{day} was not a trading day: no research collection. (Use --force to run anyway.)")
        else:
            df = scan(clients, log)
            if df.empty:
                print("No candidates today.")
            else:
                cols = [c for c in DISPLAY_COLS if c in df.columns]
                print(df[cols].to_string(index=False))
                if args.cmd == "trade":
                    run_trade(clients, log, df, do_submit)
        log.finish("ok")
    except Exception as e:
        log.finish("error", f"{type(e).__name__}: {e}")
        send_error(notifier, args.cmd or "scan", e, log.run_id, creds.paper)
        raise

    if args.cmd in ("trade", "manage"):
        send_run_alert(notifier, log.path, log.run_id, args.cmd, do_submit, creds.paper)
    elif args.cmd == "followup":
        if open_day:
            send_daily_summary(notifier, log.path, day, creds.paper, counts)


if __name__ == "__main__":
    main()
