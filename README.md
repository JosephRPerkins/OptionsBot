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
python -m optionsbot export           # dump the logbook to CSV files for analysis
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

## Logbook
Every run records everything it reads and decides to one SQLite file (`data/optionsbot.db`, override with `OPTIONSBOT_DB`). The `data/` folder and `*.db` files are git-ignored because they hold account balances and positions. Each run gets a `run_id`, and every row links back to it. A logging failure prints a warning and never stops a run.

| Table | What it holds |
|---|---|
| `runs` | command, dry-run or submit, paper flag, status, and the exact settings in force |
| `account_snapshots` | equity, cash, buying power at the time of the run |
| `underlying_bars` | daily open/high/low/close/volume/vwap for every symbol scanned |
| `underlying_scans` | for every symbol: price, SMA50/200, 20-day high/low, 5- and 20-day returns, RSI, realised vol, liquidity pass/fail, signal, and the reason it was rejected |
| `contract_candidates` | every option contract considered: bid/ask and sizes, last trade, open interest, IV, IV/RV, delta, gamma, theta, vega, rho, status (`selected`, `passed_not_selected`, `rejected`) and why |
| `decisions` | every `BUY`, `IGNORE`, `SELL`, `KEEP`, `CANCEL` and `SKIP`, with reason, quantity, price, premium, whether an order was really sent, and the order id |
| `position_snapshots` | option positions held, marked to the bid/ask, with days to expiry |
| `order_snapshots` | open orders at the time of the run |

Dry runs are logged too (`submitted = 0`), so you can see what the bot would have done before turning on `--submit`. `python -m optionsbot export` writes each table to CSV (add `--date YYYY-MM-DD` for one day).

## Analysis notebook
`analysis/logbook_analysis.ipynb` reads the logbook and answers: is the bot healthy, where do candidates drop out and why, what do the contracts look like, would different filter settings find more, **does the breakout signal beat just being long or short on any day**, what did it buy versus ignore, and how did the trades turn out. Every section copes with an empty logbook.

```bash
pip install -r requirements-analysis.txt
jupyter lab analysis/logbook_analysis.ipynb
```

To preview it on fake data before any real runs exist (the generator refuses to overwrite an existing file, so fake data never mixes with real data):
```bash
python -m tests.synthetic_logbook data/demo.db
OPTIONSBOT_DB=data/demo.db jupyter lab analysis/logbook_analysis.ipynb
```

The signal check judges the **stock's** direction after each breakout, not option profit, because premium, implied volatility and time decay are not in the logged history. Treat small samples as hypotheses.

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
- Record later prices of selected and ignored contracts, so option profit (not just stock direction) can be analysed
- Forward outcomes: log what each ignored and bought contract was worth N days later
- Backtesting the underlying signal
