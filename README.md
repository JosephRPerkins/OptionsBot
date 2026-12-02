# OptionsBot
Alpaca-based options trading bot. Buy-only (long calls and puts), paper trading first.

## Status
Screener, risk-checked order planner and exit manager. Orders are only sent or cancelled with an explicit `--submit` flag, and only on the Alpaca paper account.

## How the screener works
1. **Liquidity:** drops underlyings with low price or low average dollar volume.
2. **Signal:** a 20-day breakout above the 50- and 200-day averages gives a call candidate; a breakdown below both gives a put candidate.
3. **Contract:** looks 30-60 days out within 3% of the stock price, removes wide-spread or low open-interest contracts, and drops contracts whose implied volatility is far above recent realised volatility. The tightest-spread contract is chosen.

All thresholds live in `optionsbot/config.py`.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env      # then fill in your PAPER keys
export $(grep -v '^#' .env | xargs)
python -m optionsbot                  # scan only
python -m optionsbot trade            # scan + risk check, prints planned orders (dry run)
python -m optionsbot trade --submit   # also places approved orders on the PAPER account
python -m optionsbot manage           # show stale orders and exits (dry run)
python -m optionsbot manage --submit  # cancel/sell on the PAPER account
```

## Risk rules
Defined in `optionsbot/config.py` (`RiskSettings`) and enforced in `optionsbot/risk.py`. Since the bot only buys options, the premium paid is the maximum loss.
- Max premium per trade and max contracts per trade
- Max total premium across open positions and open orders
- Max open positions, and max new trades per run
- No second position in an underlying you already hold
- Orders are day limit buys at the mid price (never above the ask)
- The bot refuses to run if the account is not paper

## Exit rules
Defined in `optionsbot/config.py` (`ExitSettings`) and enforced in `optionsbot/exits.py`. Profit and loss are measured on the bid (what you could actually sell for) against your average entry price.
- Take profit at +50%, sold at the mid price
- Stop loss at -50%, sold at the bid so it fills
- Time exit at 7 days to expiry or less, sold at the bid (time decay accelerates near expiry)
- Unfilled buy orders older than 60 minutes are cancelled
- Positions that already have an open sell order are left alone
- If a position near expiry has no usable quote, it is flagged for manual closing rather than guessed at

Run `manage` on a schedule (or by hand) during market hours. All of these numbers are starting guesses to tune on paper.

## Tests
```bash
pip install pytest
python -m pytest tests -q
```

## Security
- API keys are read from environment variables only.
- `.env` is git-ignored. Only `.env.example` (placeholders) is committed.
- The bot is configured for Alpaca paper trading.

## Roadmap
- Signal-based exits (e.g. close a call if the underlying loses its breakout)
- Scheduling `trade` and `manage` as background jobs with Telegram alerts
- Daily logging of candidates and IV snapshots
- Backtesting the underlying signal
