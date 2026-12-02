# OptionsBot
Alpaca-based options trading bot. Buy-only (long calls and puts), paper trading first.

## Status
Dry-run screener only. It prints candidate contracts and places no orders.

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
python -m optionsbot
```

## Security
- API keys are read from environment variables only.
- `.env` is git-ignored. Only `.env.example` (placeholders) is committed.
- The bot is configured for Alpaca paper trading.

## Roadmap
- Order placement (limit orders at mid, with risk caps)
- Daily logging of candidates and IV snapshots
- Backtesting the underlying signal
