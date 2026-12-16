"""Central configuration. Secrets come from environment variables only."""
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple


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
    # Which stocks to scan. "all_options" = every active US stock that Alpaca says has options
    # (thousands, refreshed from Alpaca each run); "static" = only the list below.
    universe_mode: str = "all_options"
    max_universe: int = 0            # 0 = no limit; set e.g. 300 to try a small slice first
    prefilter_days: int = 14         # calendar days of bars for the quick liquidity pre-screen
    prefilter_slack: float = 0.5     # pre-screen keeps stocks at half the dollar-volume minimum,
                                     # because it averages fewer days; the full check is exact
    bar_batch: int = 200             # symbols per market-data request
    # Daily bars are split-adjusted, so a stock split or reverse split doesn't look like a
    # 50% crash or a 1,000% jump (which would create fake breakouts)
    bar_adjustment: str = "split"
    # The static list: used when universe_mode is "static", and as the fallback if Alpaca's
    # asset list can't be fetched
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


@dataclass(frozen=True)
class RiskSettings:
    """Hard limits. Because the bot only buys options, premium paid is the max loss.

    The premium limits scale with the account: a percentage of equity (cash plus everything held)
    read from Alpaca on each run. If equity can't be read, the fixed dollar limits are used instead,
    so a failed lookup makes the bot more cautious rather than less."""
    # Max premium for one trade, and across all open positions and open orders, as a share of equity
    max_premium_pct_per_trade: float = 0.015
    max_total_premium_pct: float = 0.10
    # Fixed dollar fallbacks (also used when the percentage is set to 0). One contract covers
    # 100 shares, so a 2.50 option costs 250.
    max_premium_per_trade: float = 300.0
    max_total_premium: float = 1000.0
    # No fixed contract count: quantity is whatever fits the per-trade limit. Set a number > 0
    # here only if you want a hard ceiling on contracts as well.
    max_contracts_per_trade: int = 0
    # No fixed position count: the total premium limit decides how many fit. Set a number > 0
    # here only if you want a hard ceiling on positions as well.
    max_open_positions: int = 0
    # Max new trades placed in a single run
    max_new_trades_per_run: int = 4

    def limits(self, equity: Optional[float] = None) -> Tuple[float, float]:
        """(per-trade premium limit, total premium limit) in dollars."""
        if equity is not None and equity > 0:
            per_trade = self.max_premium_pct_per_trade * equity if self.max_premium_pct_per_trade > 0 \
                else self.max_premium_per_trade
            total = self.max_total_premium_pct * equity if self.max_total_premium_pct > 0 \
                else self.max_total_premium
            return round(per_trade, 2), round(total, 2)
        return self.max_premium_per_trade, self.max_total_premium


@dataclass(frozen=True)
class RankSettings:
    """How candidates are ordered when more qualify than the limits allow. A simple, explainable
    score to be tested against outcomes (the notebook compares top-ranked picks with the rest),
    not a fitted model. Each part is scored 0-1 by its rank among that run's candidates, so the
    units don't matter; the weights say how much each part counts."""
    w_breakout: float = 0.35     # how far past the 20-day high/low, in ATRs (further = stronger)
    w_rel_volume: float = 0.25   # today's volume against its 20-day average (higher = more conviction)
    w_spread: float = 0.20       # option bid/ask spread as % of mid (tighter = cheaper to trade)
    w_iv_rv: float = 0.20        # implied vs realised volatility (lower = paying less for volatility)


@dataclass(frozen=True)
class ExitSettings:
    """When to sell what we hold. Profit and loss are measured on the bid, i.e. what
    we could actually sell for, versus the average entry price."""
    take_profit_pct: float = 0.50    # sell once up 50%
    stop_loss_pct: float = 0.50      # sell once down 50%
    min_dte: int = 7                 # sell when this close to expiry (time decay accelerates)
    stale_order_minutes: int = 60    # cancel unfilled buy orders older than this


@dataclass(frozen=True)
class FollowupSettings:
    """End-of-day follow-up: record what each contract the bot looked at is worth now."""
    include_passed: bool = True   # also follow contracts that passed the filters but weren't selected
    include_samples: bool = True  # also follow the research option samples (see ResearchSettings)
    max_track_days: int = 75      # stop following a contract this many days after first seen
    snapshot_batch: int = 100     # option symbols per market-data request


@dataclass(frozen=True)
class AlertSettings:
    """What gets sent to Telegram. Alerts are one-way and only switch on when TELEGRAM_BOT_TOKEN
    and TELEGRAM_CHAT_ID are set in the environment."""
    notify_orders: bool = True          # buys and sells sent, orders cancelled, and any order that failed
    notify_dry_run: bool = False        # also say what a dry run (no --submit) WOULD have done
    notify_daily_summary: bool = True   # one message after the end-of-day follow-up
    notify_errors: bool = True          # a run that crashed


@dataclass(frozen=True)
class ResearchSettings:
    """End-of-day data collection for later analysis. Read-only: none of it places orders or
    changes what the bot trades. Runs as part of `followup`, or on its own with `collect`."""
    enabled: bool = True
    backfill_days: int = 400          # history fetched the first time a stock is seen
    lookback_days: int = 450          # calendar days of stored history used for the indicators
    chunk_size: int = 100             # stocks processed at a time: keeps memory low on small VMs
    # Always collected, for market context (trend and a volatility proxy)
    context_symbols: tuple = ("SPY", "QQQ", "IWM", "DIA", "VIXY")
    # Price bands used to group stocks in the analysis
    price_bands: tuple = (5.0, 10.0, 25.0, 50.0, 100.0)
    # Option sampling: for stocks with a shadow breakout (any price), log the near-the-money
    # option chain so we learn what a small account could actually have bought, and follow it
    sample_options: bool = True
    max_option_samples: int = 150     # per day, highest relative volume first
    sample_strike_band: float = 0.15  # wider than trading's 3%, so cheap stocks have strikes
    # Fills and account activity
    orders_lookback_days: int = 14    # re-read orders from this far back each day (catches late fills)
    # Earnings dates (only if FINNHUB_API_KEY is set)
    earnings_days_back: int = 7
    earnings_days_ahead: int = 60


SETTINGS = Settings()
RISK = RiskSettings()
RANK = RankSettings()
EXITS = ExitSettings()
FOLLOWUP = FollowupSettings()
ALERTS = AlertSettings()
RESEARCH = ResearchSettings()
