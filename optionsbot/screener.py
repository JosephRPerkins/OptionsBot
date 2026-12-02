"""Dry-run screener: prints candidate contracts, places no orders."""
import pandas as pd

from .config import SETTINGS, Credentials
from .contracts import pick_contract
from .data import Clients, get_daily_bars
from .signals import analyse_stock


def run() -> pd.DataFrame:
    s = SETTINGS
    clients = Clients(Credentials.from_env())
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
    df = run()
    print("No candidates today." if df.empty else df.to_string(index=False))


if __name__ == "__main__":
    main()
