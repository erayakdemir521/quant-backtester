# quant-backtester

[![CI](https://github.com/erayakdemir521/quant-backtester/actions/workflows/ci.yml/badge.svg)](https://github.com/erayakdemir521/quant-backtester/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An **event-driven backtesting engine for US equities**, written in Python. Strategies are
simulated bar by bar: orders fill at the next open, transaction costs are on by default,
and strategies can only read data up to the current bar. The engine enforces these rules
in code and the test suite checks them.

It ships with four strategies (trend, cross-sectional momentum, mean reversion, and a
walk-forward-retrained gradient-boosting model), walk-forward parameter optimisation,
benchmark-relative analytics, self-contained HTML reports, a CLI and a Streamlit dashboard.

![Strategy comparison](docs/images/comparison.png)

---

## Features

| Area | What you get |
|---|---|
| **Engine** | Event queue with `MarketEvent → SignalEvent → OrderEvent → FillEvent`; bar-by-bar loop; warm-up window so indicators are fully formed on day one |
| **No look-ahead** | Strategies receive a read-only `MarketDataView` bounded by a cursor; future dates raise `LookAheadError` |
| **Execution** | Orders from bar *t* fill at the **open of bar t+1**; sells before buys; buys scaled to available cash |
| **Costs** | Commission: per-share (with minimum) or percentage. Slippage: fixed bps or volatility-scaled |
| **Portfolio** | Cash, positions, equity curve, round-trip trade log; multi-asset; long-only by default, shorting optional |
| **Sizing** | Fixed dollar, percent of equity, volatility targeting |
| **Risk rules** | Stop-loss (with re-entry cooldown), max position size, max number of positions |
| **Strategies** | SMA crossover, cross-sectional momentum (monthly rebalance), RSI/Bollinger mean reversion, gradient-boosting classifier, buy & hold |
| **Analytics** | Total return, CAGR, volatility, Sharpe, Sortino, max drawdown and duration, Calmar, win rate, profit factor, turnover, exposure, alpha/beta, information ratio |
| **Walk-forward** | Rolling or anchored train/test windows, grid search in-sample, stitched out-of-sample equity |
| **Reporting** | Equity vs benchmark, drawdown, monthly heatmap, trade markers; single-file HTML report |
| **Interfaces** | Typer CLI (`run`, `compare`, `walkforward`, `download`, `strategies`) and a Streamlit dashboard |
| **Data** | Yahoo Finance (adjusted OHLCV) behind an abstract `DataSource`, parquet cache, offline synthetic source |
| **Quality** | 96 tests (no network), ~96% coverage, ruff, GitHub Actions CI, Docker image |

## Architecture

```mermaid
flowchart LR
    subgraph data["data/"]
        YF[YahooDataSource] --> CACHE[CachedDataSource<br/>parquet]
        SYN[SyntheticDataSource]
    end
    CACHE --> DH
    SYN --> DH
    subgraph engine["engine/"]
        DH[DataHandler<br/>cursor-bounded] -->|MarketDataView| STRAT
        LOOP((Backtest loop<br/>event queue))
    end
    subgraph strategies["strategies/"]
        STRAT[Strategy.on_bar]
    end
    subgraph portfolio["portfolio/"]
        PF[Portfolio<br/>sizing + risk]
    end
    subgraph execution["execution/"]
        BRK[SimulatedBroker<br/>next-open fills, costs]
    end
    STRAT -->|SignalEvent| PF
    PF -->|OrderEvent| BRK
    BRK -->|FillEvent| PF
    PF -->|equity, trades, fills| AN[analytics/<br/>metrics, benchmark,<br/>walk-forward]
    AN --> REP[reporting/<br/>charts + HTML]
    REP --> CLI[cli.py]
    REP --> APP[Streamlit app]
```

Each bar runs in a fixed order: fill yesterday's orders at today's open, mark positions to
market at today's close, check stop-losses, let the strategy see data up to today, then
queue its orders for tomorrow's open. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) walks
through one event step by step, with a sequence diagram.

```
src/backtester/
├── data/          DataSource interface, Yahoo + parquet cache, synthetic data, universes
├── engine/        events, look-ahead-safe DataHandler, Backtest loop
├── execution/     SimulatedBroker, commission & slippage models
├── portfolio/     Portfolio accounting, position sizers, RiskManager
├── strategies/    SMA crossover, momentum, mean reversion, ML (GBM), buy & hold, registry
├── analytics/     metrics, benchmark stats, walk-forward optimiser
├── reporting/     matplotlib charts, Jinja2 HTML report
├── config.py      typed BacktestConfig / CostConfig dataclasses
├── api.py         run_backtest(): the single code path used by CLI, app and walk-forward
└── cli.py         Typer CLI
app/streamlit_app.py   dashboard
scripts/generate_results.py   reproduces every number and chart in this README
```

## Quickstart

**Windows (PowerShell)**

```powershell
git clone https://github.com/erayakdemir521/quant-backtester.git
cd quant-backtester
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m backtester run --strategy sma_crossover --tickers SPY
```

**Linux / macOS**

```bash
git clone https://github.com/erayakdemir521/quant-backtester.git
cd quant-backtester
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m backtester run --strategy sma_crossover --tickers SPY
```

No internet connection? Add `--source synthetic` to any command to run on generated prices.

**Dashboard**

```bash
streamlit run app/streamlit_app.py
# or with Docker
docker build -t quant-backtester .
docker run --rm -p 8501:8501 quant-backtester    # open http://localhost:8501
```

**Tests and lint**

```bash
pytest --cov=backtester
ruff check . && ruff format --check .
```

## CLI examples

```bash
# Single strategy with an HTML report in ./reports
python -m backtester run --strategy sma_crossover --tickers AAPL --start 2015-01-01 --end 2024-12-31

# Momentum on a named universe, hold the top 5, monthly rebalance
python -m backtester run --strategy momentum --universe tech --top-n 5

# Override parameters, add risk rules, use volatility targeting and volatility-based slippage
python -m backtester run -s sma_crossover -t SPY -p fast=20 -p slow=100 \
    --stop-loss 0.1 --sizer vol_target --sizer-value 0.15 --slippage volatility

# Same thing without any costs (compare the two to see what costs do)
python -m backtester run -s mean_reversion -t SPY --no-costs

# Walk-forward optimisation: 2-year train / 6-month test windows by default
python -m backtester walkforward --strategy sma_crossover --tickers SPY
python -m backtester walkforward -s mean_reversion -t SPY -g rsi_period=7,14 -g oversold=25,30

# Several strategies on the same data, side by side
python -m backtester compare --strategies sma_crossover,mean_reversion,ml_gbm --tickers SPY

python -m backtester strategies          # list strategies and default parameters
python -m backtester download --universe tech   # pre-fill the parquet cache
```

## Screenshots

| Streamlit dashboard | HTML report |
|---|---|
| ![Dashboard](docs/images/dashboard.png) | ![Report](docs/images/report.png) |

<details>
<summary>More charts (equity, drawdown, monthly heatmap, trade markers)</summary>

![Equity](docs/images/equity_sma_spy.png)
![Drawdown](docs/images/drawdown_sma_spy.png)
![Monthly heatmap](docs/images/heatmap_momentum.png)
![Trades](docs/images/trades_sma_spy.png)

</details>

## Example results (2015-2024, $100k, daily data)

Produced by `python scripts/generate_results.py` (full tables, including the per-window
walk-forward parameters, are in [docs/RESULTS.md](docs/RESULTS.md)). Costs are
$0.005/share with a $1 minimum, plus 5 bps slippage. The benchmark is SPY buy-and-hold,
run through the same engine.

**With transaction costs**

| Strategy | CAGR | Vol | Sharpe | Max DD | Trades | Turnover | Alpha | Beta |
|---|---|---|---|---|---|---|---|---|
| SMA crossover 50/200 (SPY) | 7.93% | 13.95% | 0.62 | -32.33% | 5 | 0.44 | -0.52% | 0.66 |
| Momentum top-5 (tech universe)* | 32.98% | 28.21% | 1.15 | -42.78% | 139 | 2.94 | 14.74% | 1.29 |
| Mean reversion RSI(14) (SPY) | 2.01% | 10.04% | 0.25 | -27.79% | 12 | 1.15 | -2.23% | 0.34 |
| ML gradient boosting (SPY) | 5.39% | 14.18% | 0.44 | -31.95% | 198 | 18.92 | -3.24% | 0.69 |
| **Buy & hold SPY** | 13.03% | 17.53% | 0.79 | -33.59% | 0 | 0.03 | 0.00% | 1.00 |

**Without transaction costs**

| Strategy | CAGR | Sharpe | Max DD | Cost drag (CAGR) |
|---|---|---|---|---|
| SMA crossover 50/200 (SPY) | 7.98% | 0.62 | -32.30% | 0.05 pp |
| Momentum top-5 (tech universe)* | 33.52% | 1.17 | -42.58% | 0.54 pp |
| Mean reversion RSI(14) (SPY) | 2.13% | 0.26 | -27.72% | 0.12 pp |
| ML gradient boosting (SPY) | 7.47% | 0.58 | -30.61% | **2.08 pp** |

**Walk-forward (out-of-sample 2017-2024):** re-optimising the SMA crossover every 6 months
gave an out-of-sample Sharpe of 0.82 (CAGR 8.97%, max DD -25.2%). Over the same period,
fixed 50/200 parameters scored 0.76 and SPY 0.84.

What the numbers say:

- **Buy-and-hold SPY was hard to beat.** No unbiased strategy here beat it on CAGR or
  Sharpe. The trend and mean-reversion rules mainly cut volatility and beta: the
  50/200 crossover had lower volatility (14% vs 18%) and a slightly smaller drawdown,
  but about 5 percentage points less CAGR.
- **Costs matter in proportion to turnover.** The ML strategy turns its portfolio over
  about 19 times a year, so costs take 2.1 percentage points of CAGR from it, roughly 40× the
  drag on the 50/200 crossover.
- **\*The momentum result is inflated by survivorship bias.** The "tech" universe is a
  list of companies that are large *today* (NVDA, META, AMD...), chosen in hindsight. See
  *Limitations* below.
- **In-sample Sharpe overstates out-of-sample Sharpe.** In the two 2022 windows, parameters
  chosen with in-sample Sharpe ratios of 1.40 and 1.53 delivered -3.22 and -2.07 out of
  sample. The "best" parameters changed 7 times across 16 windows, and out-of-sample
  Sharpe ranged from -3.2 to +3.5, so much of what the optimiser picks up is noise. A
  single optimised backtest would have hidden this.

## Pitfalls this engine prevents

**Look-ahead bias.** This means using information that was not available yet, such as
trading at today's close on a signal computed from today's close.
- Strategies never touch the full dataset. They get a `MarketDataView` that slices data up
  to a cursor and returns copies, and asking for a future date raises `LookAheadError`.
- Fills happen at the *next* bar's open. Volatility-based slippage is estimated from
  closes *before* the fill bar.
- The ML strategy *purges* training labels: a sample whose label depends on prices after
  the training date is never used for training.
- Tests: `test_lookahead.py` runs every registered strategy in two worlds that share the
  same past but have different futures. The decisions made before the split must be
  identical, and they are.

**Overfitting.** This means tuning parameters until they fit the noise in one historical
sample.
- Walk-forward optimisation picks parameters on a training window and scores them only on
  the following unseen window, then rolls both windows forward.
- The report shows the stitched out-of-sample results. Tests check that training runs
  never receive bars from their test windows.

**Ignoring costs.** Every run pays commission and slippage unless you pass `--no-costs`.
The benchmark runs through the same engine, so the comparison is fair. Turnover and total
costs paid appear in every report.

Accounting is tested as well: the books are rebuilt independently from the fill log, and
`cash + market value == equity` is asserted at every bar, with costs and shorting enabled.

## Limitations

- **Survivorship bias in ticker universes.** The universes in `data/universes.py` are
  today's large caps. A historical backtest on them ignores companies that shrank, were
  acquired or went bankrupt, which inflates returns (most of all for momentum). Fixing
  this needs point-in-time index membership data, which is not freely available.
- **Daily data only.** There is no intraday simulation. Stop-losses are checked on closes
  and executed at the next open, so gaps can make losses larger than the stop level.
- **Corporate actions.** These are handled only through Yahoo's split- and
  dividend-adjusted prices. Delistings, spin-offs, ticker changes and special dividends
  get no special treatment, and Yahoo can revise adjusted history.
- **Simplified market model.** Market orders only. There is no partial-fill or volume
  model, no market impact beyond the slippage model, no short-borrow fees or margin
  requirements, and no taxes.
- **Walk-forward segments start flat.** Each out-of-sample window starts from cash, and
  positions still open at the end of a window are dropped from the trade log (their
  mark-to-market P&L stays in the equity curve).
- **Small universes.** The engine processes about 10 years × 15 tickers in roughly 2 seconds.
  It favours clarity over speed and is not built for thousands of symbols.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how an event flows through the system,
  step by step, with a sequence diagram
- [docs/LEARNING_NOTES.md](docs/LEARNING_NOTES.md): module-by-module notes, the finance
  concepts behind them, design trade-offs, and likely interview questions
- [docs/RESULTS.md](docs/RESULTS.md): full result tables

## License

MIT. For education and research only; not investment advice.
