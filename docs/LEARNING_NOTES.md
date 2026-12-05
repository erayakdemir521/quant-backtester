# Learning notes

These notes explain the project module by module, in plain language: what each part does,
why it exists, which designs were chosen and which were rejected, and the finance ideas
behind it. The last section lists questions an interviewer is likely to ask, with short
answers.

## Suggested reading order

1. `engine/events.py`: the four message types. Short and central.
2. `engine/data_handler.py`: how "no peeking at the future" is enforced.
3. `engine/backtest.py`: the main loop. Read `run()` and `_on_market()` slowly.
4. `execution/broker.py` and `execution/costs.py`: how orders become fills.
5. `portfolio/portfolio.py`, then `sizing.py` and `risk.py`: the accounting.
6. `strategies/sma_crossover.py`: the simplest strategy. Then `momentum.py`,
   `mean_reversion.py` and finally `ml_strategy.py`.
7. `analytics/metrics.py`: every formula, with comments.
8. `analytics/walkforward.py`: how parameters are tuned honestly.
9. `api.py` and `cli.py`: how everything is wired together for users.
10. The tests, starting with `tests/test_engine.py` and `tests/test_lookahead.py`.

A good exercise: run `python -m backtester run -s sma_crossover -t SPY --source synthetic`
under the debugger, put a breakpoint in `Backtest._drain`, and step through one bar.

---

## 1. `data/`: where prices come from

**What it does.** It downloads daily OHLCV bars (open, high, low, close, volume) from Yahoo
Finance, saves them to parquet files and loads them back. It also has a synthetic source
that generates fake prices, for tests and offline demos.

**Why it exists.** The rest of the code should not care where prices come from.

**Key decisions.**
- **An abstract `DataSource` class** with a single method, `fetch(ticker, start, end)`.
  Yahoo, synthetic and in-memory sources all implement it, so tests can use small
  hand-made DataFrames and never touch the internet.
- **The cache is a wrapper (the decorator pattern).** `CachedDataSource` *is* a
  `DataSource` and *contains* one, so it can wrap any source.
- **A JSON "sidecar" file records which date range was requested.** Rejected alternative:
  checking the first and last date in the file. That breaks for a stock that started
  trading after the requested start date: the cache would think data is missing and
  download it again every time.
- **Strict validation** (`validate_ohlcv`): sorted dates, no duplicates, no negative
  prices. Silent bad data is the worst kind of bug in a backtest.

**Finance concepts.**
- **Adjusted prices.** When a stock splits 2-for-1, its price halves overnight but nobody
  lost money. When it pays a dividend, the price drops by about the dividend amount.
  Adjusted prices rescale history so these events don't look like losses. We use
  `auto_adjust=True`, which adjusts *all* of open, high, low and close. That matters
  because we fill orders at the open.
- **Survivorship bias.** Our "tech" list contains companies that are big *today*. In 2015
  nobody knew NVDA would grow so much. Testing on today's winners overstates past returns.

## 2. `engine/`: the event-driven core

**What it does.** It walks through history one day at a time and passes messages
(events) between components.

**Why event-driven, and not vectorised?** A vectorised backtest computes everything at
once with pandas, for example `returns * signal.shift(1)`. It is fast, but a missing
`shift` silently uses the future, and realistic details (cash limits, stop-losses,
position sizing, partial rebalances) become awkward to express. An event-driven loop is
slower, but each step only knows what has happened so far, just like a live trading
system. The same strategy class could later be connected to a real broker.

**Key decisions.**
- **Frozen dataclasses for events.** Something that happened cannot be changed later.
- **The cursor-based `DataHandler`.** It holds all the data, but only the slice up to
  the cursor is ever handed out.
- **`MarketDataView` is the only thing strategies receive.** It stores the handler in a
  name-mangled attribute (`__handler`) and uses `__slots__`, so a strategy cannot
  accidentally reach the full dataset. A determined programmer could still get around it
  (Python has no real privacy), but honest mistakes are prevented, and those are the
  realistic risk.
- **NumPy arrays inside, DataFrames outside.** Slicing an array is much faster than
  slicing a DataFrame, and that happens thousands of times per backtest.
- **The union calendar.** Every ticker is aligned to all dates that any ticker traded.
  A stock before its listing date has NaN values and simply cannot be traded.
- **The warm-up window.** A 200-day moving average needs 200 days of history before it
  means anything. The API loads extra history before your start date. The strategy runs
  during warm-up, but its signals are ignored and no equity is recorded.

**Finance concept: look-ahead bias.** This means using information that would not have
been known at that moment, for example deciding to buy at today's close based on today's
close. It is the number one reason backtests look great and then fail with real money.

## 3. `execution/`: the simulated broker

**What it does.** It turns orders into fills at a realistic price and charges costs.

**The fill rule.** An order created on day *t* fills at the **open of day t+1**. You only
know day *t*'s close after the market has closed, so the next open is the first price you
could actually trade at.

**Key decisions.**
- **Sells before buys** on each bar, so money from a sale can pay for a purchase made on
  the same rebalance.
- **Buys are scaled down to available cash.** We size orders using yesterday's close, but
  the fill happens at today's open, which may be higher. Without this check, cash could go
  negative, which means borrowing money by accident.
- **Pluggable cost models (the strategy pattern).** The broker holds "a commission model"
  and "a slippage model" and does not care which ones.

**Finance concepts.**
- **Commission.** The broker's fee. *Per-share* pricing, e.g. $0.005/share with a $1
  minimum, is typical of Interactive Brokers. *Percentage* pricing, e.g. 5 bps of the
  trade value, is common elsewhere.
- **Basis point (bp).** 0.01%. 10 bps = 0.1%.
- **Slippage.** You rarely trade at the price you see. You buy at the *ask* (slightly
  higher) and sell at the *bid* (slightly lower), and big orders move the price. We model
  this by making the fill price worse by some bps.
- **Volatility-based slippage.** Spreads widen when markets are turbulent, so slippage =
  k × daily volatility. A fixed-bps model under-charges exactly in crashes, when it
  matters most.

## 4. `portfolio/`: cash, positions, sizing, risk

**What it does.** It keeps the books. It turns signals ("go long AAPL") into orders ("buy
57 shares"), applies fills to cash and positions, and records equity every day.

**Key decisions.**
- **Signals vs orders.** Strategies say *what* they want, and the portfolio decides *how
  much*. You can then change sizing without touching strategy code.
- **Target-based orders.** The order quantity is `target − (current + pending)`. This
  handles opening, resizing (momentum rebalances), closing and flipping with one formula.
  Counting pending orders prevents double-ordering on the same day.
- **Trades are round trips.** A trade opens when a position goes from 0 to non-zero and
  closes when it returns to 0. Win rate and profit factor are computed from these.
  Rejected alternative: FIFO lot matching, which is more precise for taxes but much more
  complex.
- **Risk rules live in the portfolio, not in strategies,** so they apply the same way to
  every strategy.
- **Stop-loss cooldown.** Without it, a bullish strategy would buy back the day after
  being stopped out, and the stop would be pointless.

**Finance concepts.**
- **Equity** = cash + market value of positions. Shorts have negative market value.
- **Long / short.** Long means you own the stock and profit if it rises. Short means you
  borrowed and sold it and profit if it falls. When shorting, the sale proceeds increase
  your cash, and the negative position balances that out in equity.
- **Mark-to-market.** Valuing positions at today's price, whether or not you sold them.
- **Position sizing:**
  - *Fixed dollar*: $10,000 per position. Simple, but doesn't compound.
  - *Percent of equity*: e.g. 95%. Grows with the account.
  - *Volatility targeting*: weight = target vol / stock vol. Risky stocks get smaller
    positions, so each position contributes similar *risk* rather than similar dollars.
- **Stop-loss.** Exit automatically when the loss on a position reaches X%. With daily
  data, the exit happens at the next open, which may be below the stop level (a "gap").

## 5. `strategies/`: the trading logic

All strategies inherit from `Strategy` and implement `on_bar(data, portfolio)`, which
returns a list of signals. They are *state-based*: they compare what they want with what
the portfolio holds and only send a signal when the two differ.

| Strategy | Idea | Finance concept |
|---|---|---|
| **SMA crossover** | Long when the 50-day average is above the 200-day average | *Trend following*: prices that are rising tend to keep rising for a while. Usually sits out long bear markets, but reacts late at turning points |
| **Cross-sectional momentum** | Every month, rank stocks by their past ~6-month return (skipping the last month) and hold the top 5 equally weighted | *Momentum anomaly* (Jegadeesh & Titman, 1993). "Cross-sectional" means stocks are compared with each other. The last month is skipped because very short-term returns tend to *reverse* |
| **Mean reversion (RSI/Bollinger)** | Buy when the price is stretched far below normal and sell when it returns | *Mean reversion*: short-term extremes tend to snap back. RSI measures how one-sided recent moves were (0-100). Bollinger Bands sit 2 standard deviations around a moving average |
| **ML (gradient boosting)** | Predict "will the price be higher in 5 days?" from past-only features | *Supervised classification on financial time series*, with walk-forward retraining and label purging |
| **Buy & hold** | Buy on day one and never sell | The *benchmark*. If you cannot beat this after costs, the strategy is not worth running |

**ML strategy in detail.** This is the module most worth understanding deeply.
- **Features** (inputs): past returns over 1, 5, 10 and 21 days; rolling volatility; RSI;
  distance from moving averages; unusual volume; intraday range. Each one only looks
  backwards. A test proves this by computing features on truncated data and on full data
  and checking that they agree.
- **Label** (what we predict): 1 if `close[t+5] > close[t]`. The label *does* look
  forward. That is fine, because it is the answer we train on, but it creates a trap: on
  day *t* we only know the labels of days up to *t−5*. Training on day *t−2*'s label
  would use prices from *t+3*, which is the future. So we **purge** the last `horizon`
  rows before training. This is called *label leakage*, and it is the most common bug in
  ML trading research.
- **Walk-forward retraining**: refit every 21 days on the most recent 504 labelled days,
  and only ever predict days after the training date.
- **Why gradient boosting?** It handles nonlinear interactions, needs no feature scaling,
  and works well on small tabular datasets. Shallow trees (`max_depth=3`) and few
  estimators limit overfitting. Rejected alternatives: deep neural nets (too little data,
  easy to overfit) and logistic regression (too simple to find interactions, though a
  good baseline).
- **The honest result.** On real SPY data the model barely helps, and costs on its high
  turnover remove what is left. On synthetic random-walk data it shows no edge at all,
  which is exactly what we want: a leaky model would look brilliant even on noise.

## 6. `analytics/`: measuring performance

Conventions: daily returns, 252 trading days per year, and undefined values return
`NaN` instead of a misleading 0.

| Metric | Formula | Meaning |
|---|---|---|
| Total return | Π(1 + rₜ) − 1 | Overall growth |
| CAGR | (1 + total)^(252/n) − 1 | Average yearly growth, compounded |
| Volatility | std(r) × √252 | How much returns wobble. Volatility grows with the *square root* of time |
| Sharpe | mean(r − r_f) / std(r − r_f) × √252 | Return per unit of risk. ~1 is good, above 2 on daily equity data is suspicious |
| Sortino | mean(r − r_f) × 252 / downside deviation | Like Sharpe, but only penalises *downside* moves |
| Max drawdown | min(equity / running peak − 1) | Worst fall from a peak |
| Drawdown duration | Longest time spent below a previous peak | How long you would have waited to "get back to even" |
| Calmar | CAGR / \|max drawdown\| | Growth per unit of worst pain |
| Win rate | Share of trades with P&L > 0 | Not useful on its own: a 30% win rate can be very profitable if the winners are big |
| Profit factor | Gross profit / gross loss | Above 1 means net profitable |
| Turnover | Traded value / 2 / average equity / years | How much of the portfolio is replaced each year. Drives costs |
| Exposure | Share of days invested; average gross exposure / equity | How much capital is actually at work |
| Beta | cov(r_s, r_b) / var(r_b) | How much of the market's moves you inherit |
| Alpha | (mean(r_s) − β·mean(r_b)) × 252 | Return *not* explained by market exposure |
| Information ratio | mean(r_s − r_b) × 252 / tracking error | Like Sharpe, but relative to the benchmark |

**Walk-forward optimisation.**
1. Split history into windows: train on 2 years, test on the next 6 months.
2. Try every parameter combination on the training window and keep the best (by Sharpe).
3. Run those parameters on the test window, which the optimiser has never seen.
4. Move both windows forward by 6 months and repeat.
5. Chain the test-window returns together. That curve estimates how the *whole
   procedure* would have done live.

Why it matters: trying 50 parameter sets and reporting the best is **overfitting**, also
called *data snooping*. The best set mostly fits noise. In our results, the 2022 windows
picked parameters with in-sample Sharpe above 1.4 that then lost money out of sample.

Design note: each test window starts with fresh cash and no positions. That keeps the
windows independent and easy to test, at the cost of a little realism.

## 7. `reporting/`, `cli.py`, `app/`

- **Charts** use matplotlib's `Agg` backend so they render without a screen (CI,
  Docker). Colours follow a fixed, colour-blind-checked order. The monthly heatmap uses a
  *diverging* colour scale (red for losses, grey for zero, blue for gains), because the
  sign of a return matters more than its exact size.
- **The HTML report** embeds images as base64, so it is a single file you can email.
- **The CLI** (Typer) and **the dashboard** (Streamlit) are thin layers: both build a
  `BacktestConfig` and call `api.run_backtest`. Rejected alternative: duplicating the
  wiring in each interface, which leads to the two behaving differently over time.
- **Config uses dataclasses, not YAML:** they are typed, autocompleted and validated when
  they are created, with no parser needed.

## 8. Tests and DevOps

- **No network in tests.** Small, hand-built price series make the expected results
  something you can calculate yourself.
- **Invariant tests** (equity = cash + positions), rebuilt independently from the fill
  log while a random strategy trades, are stronger than checking one example.
- **The divergent-futures test**: two price histories that are identical up to day T and
  different afterwards. Every strategy must make exactly the same decisions up to T.
  This catches look-ahead bugs anywhere in the engine, not only in one strategy.
- **CI** runs ruff and pytest on every push, builds the Docker image, and checks that
  the app inside it reports healthy.

---

## Questions an interviewer might ask

**Q: Why build an event-driven backtester instead of a vectorised one?**
A: Realism and safety. Each component only reacts to events that have already
happened, so look-ahead bugs are much harder to write, and cash limits, stop-losses and
next-open fills are natural to model. The trade-off is speed: vectorised code is 10-100×
faster, which matters when scanning thousands of parameter sets.

**Q: How do you prevent look-ahead bias?**
A: Strategies only get a view whose methods slice data up to the current bar and return
copies, and future dates raise an error. Fills happen at the next open. Slippage
volatility excludes the fill bar's close. ML labels are purged. A test runs every
strategy on two datasets that share the past but differ in the future and checks that the
past decisions are identical.

**Q: Why fill at the next open, not at today's close?**
A: Today's close is only known after the market closes, so you cannot trade at it with a
signal computed from it. (Market-on-close orders exist, but the signal would have to be
computed before the close, from slightly older data.)

**Q: What is the Sharpe ratio, and what are its weaknesses?**
A: Mean excess return divided by its standard deviation, annualised with √252. Its
weaknesses: it treats upside and downside volatility the same (Sortino fixes this), it
assumes roughly normal returns (it misses tail risk), and it can be inflated by
illiquid, smoothed returns or by strategies that sell options-like risk.

**Q: What is overfitting, and how does walk-forward help?**
A: Overfitting is fitting the noise in one historical sample. Walk-forward chooses
parameters on past data only and scores them on unseen later data, again and again. The
stitched out-of-sample result estimates live performance, and the gap between in-sample
and out-of-sample results shows how much was overfitted.

**Q: Your momentum strategy made 33% a year. Is it real?**
A: Probably not as much as it looks. The universe is today's large tech companies, which
is survivorship bias. It also has a beta of 1.29 to SPY and a -43% drawdown. A fair test
needs point-in-time constituents, a broader universe and walk-forward evaluation.

**Q: What is label leakage in ML for trading?**
A: Training on labels that are not yet known at training time. If the label is the 5-day
forward return, the last 5 days before the training date have unresolved labels and must
be dropped (purged). Related ideas: *embargo* (also skipping samples just after the test
period in cross-validation) and avoiding normal shuffled k-fold, which mixes past and
future.

**Q: How are transaction costs modelled? What is missing?**
A: Commission (per-share with a minimum, or percentage) plus slippage (fixed bps or k ×
volatility), and every fill is moved against the trader. Missing: market impact that
grows with order size relative to volume, borrow fees for shorts, and the variation of
spreads during the day.

**Q: How do you know the accounting is correct?**
A: A property-style test runs a random strategy with costs and shorting, rebuilds cash
and positions independently from the fill log, and asserts that cash + market value
equals equity on every bar. Separate tests check exact cost amounts on flat prices. On
real data, SPY buy-and-hold over 2015-2024 comes out at about 13.0% CAGR with a -33.6%
max drawdown, which matches published SPY figures.

**Q: What are alpha and beta?**
A: Regress strategy returns on benchmark returns: beta is the slope (market
sensitivity), and alpha is the intercept (return the market does not explain),
annualised. A strategy with high returns but beta 1.3 may just be a leveraged market bet.

**Q: What would you add next?**
A: Point-in-time universes (to remove survivorship bias), a volume-based market-impact
model, intraday data for stops, purged k-fold cross-validation for the ML model,
multiple-testing corrections such as the *deflated Sharpe ratio*, portfolio-level
optimisation (risk parity, mean-variance), and performance work such as numba or a
vectorised fast path for large parameter sweeps.

**Q: Why are stop-losses checked on closes and not intraday?**
A: With daily bars, we don't know the order in which the high and low happened within
the day. Assuming the stop filled exactly at its level would be optimistic. Checking the
close and exiting at the next open is conservative and has no look-ahead.

**Q: What design patterns did you use?**
A: The *strategy pattern* (pluggable cost models, sizers and strategies), the *decorator
pattern* (the cache wrapping a data source), the *observer/event-queue* style for the
engine, a *registry* for looking up strategies by name, and immutable value objects for
events and configs.

**Q: How would this change for live trading?**
A: Replace `DataHandler` with a market-data feed that emits the same `MarketEvent`, and
replace `SimulatedBroker` with an adapter to a broker API that turns fills from the
broker into `FillEvent`. Strategies and the portfolio would stay the same. That is the
main payoff of the event-driven design.
