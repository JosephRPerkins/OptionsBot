"""Central configuration. Secrets come from environment variables only."""
import os
from dataclasses import dataclass, field


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing environment variable {name}. Copy .env.example to .env, "
            "fill in your paper-trading keys, and export them."
        )
    return value


@dataclass(frozen=True)
class Credentials:
    key: str
    secret: str
    paper: bool = True

    @classmethod
    def from_env(cls) -> "Credentials":
        return cls(key=_env("ALPACA_KEY"), secret=_env("ALPACA_SECRET"))


@dataclass(frozen=True)
class Settings:
    # Universe of underlyings to scan
    universe: tuple = ("AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "AMD", "SPY", "QQQ")

    # Stage 1: liquidity filter on the underlying
    min_price: float = 10.0
    min_dollar_volume: float = 50_000_000

    # Stage 2: breakout signal
    breakout_days: int = 20
    history_days: int = 400
    min_bars: int = 210

    # Stage 3: contract selection
    dte_min: int = 30
    dte_max: int = 60
    strike_band: float = 0.03
    max_spread_pct: float = 0.10
    min_open_interest: int = 100
    max_iv_rv_ratio: float = 1.3


SETTINGS = Settings()
