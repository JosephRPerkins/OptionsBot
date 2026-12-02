"""Screener and trade planner.

    python -m optionsbot              # scan only, prints candidates
    python -m optionsbot trade        # scan + risk check, prints planned orders (dry run)
    python -m optionsbot trade --submit   # also sends approved orders to the PAPER account
    python -m optionsbot manage       # show stale orders and exits (dry run)
    python -m optionsbot manage --submit  # cancel/sell on the PAPER account
"""
import argparse

import pandas as pd

from .config import SETTINGS, Credentials
from .contracts import pick_contract
from .data import Clients, get_daily_bars
from .manage import manage
from .orders import load_exposure, plan_trades, require_paper, submit
from .signals import analyse_stock


def scan(clients: Clients) -> pd.DataFrame:
    s = SETTINGS
    bars = get_daily_bars(clients, s.universe, s)
    available = set(bars.index.get_level_values(0))

    candidates = []
    for symbol in s.universe:
        if symbol not in available:
            continue
        signal = analyse_stock(bars.loc[symbol], s)
        if signal is None:
            continue
        contract = pick_contract(
            clients, symbol, signal.side, signal.price, signal.realised_vol, s
        )
        if contract is None:
            continue
        candidates.append({
            "symbol": symbol,
            "side": signal.side,
            "spot": round(signal.price, 2),
            **contract.to_dict(),
        })
    return pd.DataFrame(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(prog="optionsbot")
    sub = parser.add_subparsers(dest="cmd")
    trade = sub.add_parser("trade", help="plan (and optionally place) orders")
    trade.add_argument(
        "--submit", action="store_true",
        help="actually send approved orders to the paper account (default: dry run)",
    )
    manage_cmd = sub.add_parser(
        "manage", help="cancel stale buy orders and sell positions that hit exit rules"
    )
    manage_cmd.add_argument(
        "--submit", action="store_true",
        help="actually cancel/sell on the paper account (default: dry run)",
    )
    args = parser.parse_args()

    creds = Credentials.from_env()
    require_paper(creds)
    clients = Clients(creds)

    if args.cmd == "manage":
        manage(clients, submit=args.submit)
        return

    df = scan(clients)
    if df.empty:
        print("No candidates today.")
        return
    print(df.to_string(index=False))

    if args.cmd != "trade":
        return

    plans = plan_trades(df, load_exposure(clients))
    print("\nRisk check:")
    for p in plans:
        d = p["decision"]
        if d.approved:
            print(f"  BUY  {p['contract']} x{d.qty} @ {d.limit_price} (premium {d.premium})")
        else:
            print(f"  SKIP {p['contract']}: {d.reason}")

    if args.submit:
        submit(clients, plans)
    else:
        print("\nDry run only. Re-run with --submit to place these on the paper account.")


if __name__ == "__main__":
    main()
