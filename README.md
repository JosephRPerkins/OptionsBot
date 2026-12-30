# OptionsBot
Alpaca-based options trading bot. Buy-only (long calls and puts), paper trading first.

## Status
Screener, risk-checked order planner and exit manager. Orders are only sent or cancelled with an explicit `--submit` flag, and only on the Alpaca paper account.

## How the screener works
**Universe:** by default every active US stock that Alpaca lists as option-enabled (thousands, fetched fresh each run). A quick pre-screen on two weeks of bars drops cheap and thinly traded stocks, and only the survivors get the full 400-day history. Every stock is still logged with the reason it was dropped. Set `universe_mode = "static"` in `config.py` to scan only the short list in `Settings.universe`, or `max_universe` to try a small slice first. If Alpaca's stock list can't be fetched, the static list is used and a warning is printed.

1. **Liquidity:** drops underlyings with low price or low average dollar volume.
2. **Signal:** a 20-day breakout above the 50- and 200-day averages gives a call candidate; a breakdown below both gives a put candidate.
3. **Contract:** looks 30-60 days out within 3% of the stock price, removes wide-spread or low open-interest contracts, and drops contracts whose implied volatility is far above recent realised volatility. The tightest-spread contract is chosen.

4. **Ranking:** when more candidates qualify than the limits allow, they are taken best-first by a simple score (`optionsbot/ranking.py`, weights in `RankSettings`): how far the stock broke through its 20-day high or low in ATRs (35%), relative volume (25%), option spread (20%, tighter is better) and implied vs realised volatility (20%, lower is better). Each part is scored by its rank among that run's candidates. Every candidate's rank and score are logged with its decision, bought or not, and the notebook checks whether high-scored picks actually did better.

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
python -m optionsbot followup         # end of day: re-price every contract looked at (read-only)
python -m optionsbot collect          # research data only (normally runs inside followup)
python -m optionsbot intraday         # mid-session quote for every followed contract (read-only)
python -m optionsbot alert-test       # send a test message to Telegram
python -m optionsbot report --days 7   # performance report in the terminal (no keys needed)
python -m optionsbot export           # dump the logbook to CSV files for analysis
```

## Risk rules
Defined in `optionsbot/config.py` (`RiskSettings`) and enforced in `optionsbot/risk.py`. Since the bot only buys options, the premium paid is the maximum loss.
- **Scaled to the account:** max premium per trade is 1.5% of equity and max total premium across open positions and open orders is 10% of equity (`max_premium_pct_per_trade`, `max_total_premium_pct`). Equity is read from Alpaca on every `trade` run and printed, e.g. `Limits (equity $71,000): $1,065 per trade, $7,100 total premium`.
- If equity can't be read, or a percentage is set to 0, the fixed dollar limits (`max_premium_per_trade` $300, `max_total_premium` $1,000) are used, so a failed lookup makes the bot more cautious, not less
- No fixed contract count: the bot buys as many contracts as fit the per-trade limit (set `max_contracts_per_trade` above 0 for a hard ceiling)
- No fixed position count: positions are limited by the 10% total (set `max_open_positions` above 0 for a hard ceiling). Max 4 new trades per run
- No second position in an underlying you already hold
- Orders are day limit buys at the mid price (never above the ask)
- The bot refuses to run if the account is not paper

## Exit rules
Defined in `optionsbot/config.py` (`ExitSettings`) and enforced in `optionsbot/exits.py`. Profit and loss are measured on the bid (what you could actually sell for) against your average entry price.
- Take profit at +50%, sold at the mid price
- Stop loss at -50%, sold at the bid so it fills
- Time exit at 7 days to expiry or less, sold at the bid (time decay accelerates near expiry)
- Unfilled buy orders older than 60 minutes are cancelled
- Unfilled sell orders are re-priced to the current bid on every `manage` run, so a missed fill can't block the stop-loss for the rest of the day. A take-profit goes in at the mid first, then moves to the bid; if it drops out of profit before filling, the order is cancelled and the position is held with its stop active
- Sell orders you place yourself are never touched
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
| `contract_followups` | one row per contract per day after it was first selected: bid/ask, IV, greeks, the stock price, return since first seen (at the mid, and buy-ask/sell-bid), and the settlement value when it expires |

Dry runs are logged too (`submitted = 0`), so you can see what the bot would have done before turning on `--submit`. `python -m optionsbot export` writes each table to CSV (add `--date YYYY-MM-DD` for one day).

## End-of-day follow-up
`python -m optionsbot followup` records what every contract the bot looked at is worth now, so you can later tell whether the *option* made money, not just whether the stock moved. It is **read-only**: it only reads market data and never places or cancels an order.

- **What is followed:** every contract the screener selected, plus (by default) those that passed the filters but weren't selected, from the day it was first selected until it expires. Each carries a role: `bought`, `would_buy` (approved in a dry run), `ignored` (the risk rules said no), `selected`, or `passed` (an alternative that wasn't chosen).
- **What is recorded daily:** bid, ask, mid, last trade, implied volatility and greeks, the stock's price, and the return since first seen, both at the mid and in the pessimistic buy-at-ask / sell-at-bid case.
- **At expiry:** the settlement value (intrinsic value at that day's close) is recorded once, then the contract is dropped.
- **Safe to repeat:** a contract that already has a row for today is skipped, so running it twice does no harm. It skips weekends and market holidays on its own (use `--force` to override).
- **If a day is missed:** nothing is lost except that day's snapshot. The analysis picks the first observation near each horizon.
- **If the quote request fails:** nothing misleading is written for those contracts; they are picked up on the next run.

Schedule it for shortly after the US close (16:00 New York time), so the day's price bars are final. Ubuntu's standard cron ignores `CRON_TZ`, so write the times in the server's own time zone (usually UTC). 21:20 UTC is 16:20 New York in winter and 17:20 in summer, both after the close:
```cron
20 21 * * 1-5  cd /path/to/OptionsBot && set -a && . ./.env && set +a && .venv/bin/python -m optionsbot followup >> logs/followup.log 2>&1
```
`trade` and `manage` must run while the market is open: 14:30-21:00 UTC in winter, 13:30-20:00 UTC once US clocks change in March. `logs/` is git-ignored. The keys come from your local `.env`, which is never committed.

## Research data (end of day)
The `followup` job also collects data for future analysis. It's read-only and never changes what the bot trades. Each step runs independently, so one failing doesn't stop the others. Run it on its own with `python -m optionsbot collect` (add `--force` on a weekend). Settings live in `ResearchSettings` in `config.py`.

| What | Table | Why |
|---|---|---|
| Daily prices for **every** option-enabled stock (only new days are fetched; the first run backfills ~400 days) | `underlying_bars` | your own price history to test ideas against |
| Indicators and the breakout signal for every stock, cheap and thin ones included: returns, gap, relative volume, ATR, realised vol, RSI, 20/50/200-day averages, 52-week high/low distance, price band, and whether the bot could have traded it | `shadow_signals` | do breakouts work in cheap stocks, on heavy volume, after gaps? |
| SPY, QQQ, IWM, DIA trend, VIXY as a volatility proxy, and breadth (share of stocks above their 50/200-day, new highs/lows, advancers/decliners) | `market_context` | do results depend on the market? |
| For up to 150 breakout stocks a day (highest relative volume first), the near-the-money option chain 30-60 days out. The nearest quoted contract is followed daily until expiry | `contract_candidates` (`source = 'sample'`), `contract_followups` (`role = 'sampled'`) | what would a small account have bought, and did it pay? |
| Every order with fill price and time, account activity (fees, expiries, exercises), and option round trips rebuilt with P&L, fees and slippage against the limit price | `order_history`, `account_activities`, `closed_trades` | the real result, not an estimate |
| Upcoming earnings dates (optional) | `earnings`, plus `days_to_earnings` / `earnings_before_expiry` | options lose value after earnings |

The daily Telegram summary gains lines for closed trades, the research scan and the market. Sections 10 to 14 of the analysis notebook use all of this.

**Split-adjusted prices:** daily prices are requested split-adjusted, so a split or reverse split doesn't look like a crash or a 1,000% jump (which creates fake breakouts). When a stock splits after its history was stored, the daily update notices the mismatch and re-fetches that stock's history. Logbooks created before this change should be rebuilt once with `python -m optionsbot collect --rebuild-prices` (a few minutes; it also re-scores the days already recorded).

**Mid-session quotes:** the end-of-day job prices options after the close, when spreads are widest. Schedule `intraday` once during the session so the report can compare spreads while the market is open with spreads after the close. 19:30 UTC is 14:30 New York in winter and 15:30 in summer, both during the session:
```cron
30 19 * * 1-5  cd ~/OptionsBot && set -a && . ./.env && set +a && .venv/bin/python -m optionsbot intraday >> logs/intraday.log 2>&1
```

**First run:** the price backfill for several thousand stocks takes a few minutes and adds about 150 MB to the logbook. After that each day adds a few MB. Stocks are processed `chunk_size` (100) at a time, so memory stays low: in a test with 5,000 stocks the whole collection peaked at about 135 MB, which fits on a 1 GB VM. Lower `chunk_size` if memory is tight.

**Earnings (optional):** get a free API key at finnhub.io and add `FINNHUB_API_KEY=...` to your local `.env`. Without it the step is skipped. The key is never printed or logged.

## Telegram alerts
One-way and optional: the bot only sends you messages and never reads any. Without the two settings below, alerts are off and nothing else changes.

**Set up (about two minutes)**
1. In Telegram, message **@BotFather**, send `/newbot`, and follow the prompts. It gives you a **token**.
2. Open a chat with your new bot and send it any message (e.g. "hi"). Bots can't message you first.
3. Visit `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and find `"chat":{"id":123456789,...}`. That number is your **chat id**.
4. Put both in your local `.env` (never committed):
   ```
   TELEGRAM_BOT_TOKEN=...
   TELEGRAM_CHAT_ID=...
   ```
5. `python -m optionsbot alert-test` should make your phone buzz.

Treat the token like a password: anyone with it can send messages as your bot. It is never printed or logged, and is masked in any warning. If it leaks, use `/revoke` in BotFather.

**What you get** (change in `AlertSettings` in `optionsbot/config.py`)
- `trade --submit`: each order sent, with days to expiry, delta, IV and spread, plus any order that failed
- `manage --submit`: each sell or cancel and the reason (take profit, stop loss, expiry), plus anything that couldn't be sent
- `followup`: one daily summary (symbols scanned, orders, open positions with unrealised P&L, contracts re-priced, closed trades and realised P&L, the research scan and market breadth, and equity, cash and buying power). It doubles as a "the bot ran" signal; if it doesn't arrive, check the job.
- Any run that crashes
- Dry runs are silent by default (`notify_dry_run = False`). Holds and skips never alert.

A failed send prints a warning and never stops a run. Messages are built from the logbook, so they say what was recorded. In cron, `.env` is loaded as in the follow-up example, so alerts work there too.

## Performance report
`python -m optionsbot report` prints a report in the terminal straight from the logbook. It needs no Alpaca keys, makes no API calls and uses under 100 MB, so it's safe to run on the VM next to the bots.

```bash
python -m optionsbot report                     # since the first run
python -m optionsbot report --days 7            # the last week
python -m optionsbot report --since 2026-12-09 --save reports/week1   # also writes report.txt and CSVs
```

Sections: run health, account, trading (orders, fill rate, exits, open positions, real P&L), option results by what the bot did with them (bought / ignored / passed over / sampled), whether higher-ranked candidates did better, a signal test across every optionable stock (each breakout's move against the average stock that day, by price band, volume and tradability, with 95% intervals), option cost and results for cheap stocks, and the market. A week of data is a first look, not proof: the caveats at the end explain why.

## Backtest
`python -m optionsbot backtest` tests the breakout signal on years of past prices, and replays the bot's sizing rules under different limits on how much may point the same way. It never places an order. History goes in its own file (`data/history.db`); if the download is interrupted, run it again and it carries on.

```bash
python -m optionsbot backtest --sample 500 --save reports/backtest-quick   # quick look first
nohup nice python -m optionsbot backtest --save reports/backtest > logs/backtest.log 2>&1 &   # everything
python -m optionsbot backtest --no-fetch --spread 0.10                     # re-run with other costs
```

`python -m optionsbot compare --save reports/compare` then tests other signals and longer holds (`optionsbot/compare.py`) on the same history: rules are judged on the earlier years, and only promising ones are checked on the last 18 months.

Past option prices aren't available, so option returns are **modelled** (at-the-money, 45 days, fixed volatility). Use them to compare policies, not to predict profit. The other limits are listed at the end of the report.

## Analysis notebook
`analysis/logbook_analysis.ipynb` reads the logbook and answers: is the bot healthy, where do candidates drop out and why, what do the contracts look like, would different filter settings find more, **does the breakout signal beat just being long or short on any day**, what did it buy versus ignore, **did the options it picked make more than the alternatives it passed over**, and how did the trades turn out. Every section copes with an empty logbook.

```bash
pip install -r requirements-analysis.txt
jupyter lab analysis/logbook_analysis.ipynb
```

To preview it on fake data before any real runs exist (the generator refuses to overwrite an existing file, so fake data never mixes with real data):
```bash
python -m tests.synthetic_logbook data/demo.db
OPTIONSBOT_DB=data/demo.db jupyter lab analysis/logbook_analysis.ipynb
```

The signal check judges the **stock's** direction after each breakout. Option profit comes from the follow-up section, which needs the daily `followup` job to have been running. Treat small samples as hypotheses.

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
- Scheduling `trade` and `manage` as background jobs
