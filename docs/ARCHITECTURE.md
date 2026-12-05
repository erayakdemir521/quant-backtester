# Architecture

This document traces how one trading day moves through the engine, from loading bars to
filling an order and recording equity. File paths are relative to `src/backtester/`.

## Components and ownership

| Component | File | Owns | May read |
|---|---|---|---|
| `DataHandler` | `engine/data_handler.py` | All OHLCV arrays and the **cursor** | Everything up to the cursor |
| `MarketDataView` | `engine/data_handler.py` | Nothing (a window onto the handler) | History up to the cursor, as copies |
| `Strategy` | `strategies/*.py` | Its own state (e.g. a trained model) | `MarketDataView`, `PortfolioView` |
| `Portfolio` | `portfolio/portfolio.py` | Cash, positions, equity curve, trade log, pending-order book | `DataHandler` (prices up to cursor) |
| `PositionSizer` | `portfolio/sizing.py` | Nothing | Price, equity, history up to cursor |
| `RiskManager` | `portfolio/risk.py` | Stop-loss cooldowns, rejection log | Signal, positions, prices |
| `SimulatedBroker` | `execution/broker.py` | Pending orders, rejected orders | Current bar's open, history before it |
| `Backtest` | `engine/backtest.py` | The event queue and the loop | Wires everything together |

The arrows only point one way: strategies cannot reach the portfolio's internals, and
nothing can move the cursor except the `Backtest` loop.

## The events

All four are frozen dataclasses in `engine/events.py`:

| Event | Created by | Consumed by | Meaning |
|---|---|---|---|
| `MarketEvent(timestamp)` | `Backtest` | Portfolio, RiskManager, Strategy | Bar *t* has closed |
| `SignalEvent(ticker, direction, strength)` | Strategy, RiskManager (stops) | Portfolio | "I want to be LONG / SHORT / flat" |
| `OrderEvent(ticker, side, quantity, opening)` | Portfolio | Broker | A concrete number of shares |
| `FillEvent(ticker, side, quantity, price, commission, slippage)` | Broker | Portfolio | What actually happened |

Signals express **intent**; orders express **quantity**. Because of that split, the same
strategy code can run under different sizing and risk settings.

## One bar, step by step

Assume we are moving from bar *t-1* to bar *t*, and the strategy sent a LONG signal on
bar *t-1*.

1. **Advance the clock.** `Backtest.run()` calls `DataHandler.advance()`. The cursor now
   points at bar *t*, and every data access from here on is bounded by it.

2. **Market open: fill yesterday's orders.** `SimulatedBroker.execute_pending()` runs
   before anything sees bar *t*'s close:
   - Pending orders are sorted **sells first**, so cash freed by sells can pay for buys.
   - The reference price is `open[t]`. The slippage model moves it against the trader
     (`price × (1 ± slippage)`). Volatility-based slippage estimates volatility from closes
     **up to t-1**, because `close[t]` is still in the future at the open.
   - Opening buys are scaled down to the cash the portfolio actually has, including
     commission. An order with no price (halt, not yet listed) or no cash is rejected and
     logged.
   - Each executed order becomes a `FillEvent` and goes onto the queue.

3. **Market close.** `Backtest` puts `MarketEvent(t)` on the queue, then **drains** the
   queue in FIFO order:

   a. `FillEvent` → `Portfolio.on_fill()`: `cash -= signed_qty × price + commission`. The
      `Position` updates its average price, realised P&L and round-trip bookkeeping, and
      returns a `Trade` when the position goes back to flat.

   b. `MarketEvent` → `Portfolio.update_market()`: values every position at `close[t]`
      (or at its last known close if the ticker has no bar today) and records
      `equity = cash + Σ qty × close`. This identity is the accounting invariant the
      tests check. The pending-order book is cleared here, since every order has been
      filled or rejected by now.

   c. `MarketEvent` → `RiskManager.check_stops()`: positions whose close has crossed the
      stop level produce `SignalEvent(EXIT, reason="stop_loss")` and start a re-entry
      cooldown.

   d. `MarketEvent` → `Strategy.on_bar(MarketDataView, PortfolioView)`: the strategy sees
      history up to and including bar *t* and returns signals. During the warm-up period
      (before `trade_start`) it is still called, so stateful strategies can learn, but
      its signals are thrown away and no equity is recorded.

   e. `SignalEvent` → `Portfolio.on_signal()`:
      - `RiskManager.allows()` can reject the signal (shorting disabled, cooldown, max
        positions). Exits are always allowed.
      - The sizer turns the signal into a **target** share count from `close[t]` and
        current equity; `RiskManager.cap_quantity()` applies the max-position cap.
      - The order is `target − (current position + pending orders)`. A long→short flip
        becomes two orders: a closing order (never cash-capped) and an opening order.

   f. `OrderEvent` → `SimulatedBroker.submit()`: queued until the **next** loop iteration,
      that is, the open of bar *t+1*.

4. Repeat until the data runs out. Orders submitted on the last bar never fill.

## Sequence diagram

```mermaid
sequenceDiagram
    autonumber
    participant L as Backtest loop
    participant D as DataHandler
    participant B as SimulatedBroker
    participant P as Portfolio
    participant R as RiskManager
    participant S as Strategy

    L->>D: advance()  (cursor = t)
    Note over L,B: Market open of bar t
    L->>B: execute_pending(cash)
    B->>D: open[t], closes up to t-1 (for vol slippage)
    B-->>L: FillEvent(s) at open[t] ± slippage
    L->>P: on_fill(fill)  (cash, positions, trade log)
    Note over L,S: Market close of bar t
    L->>P: update_market(t)
    P->>D: close[t] for every position
    P-->>P: record equity = cash + market value
    L->>R: check_stops(positions, closes)
    R-->>L: SignalEvent(EXIT) for breached stops
    L->>S: on_bar(MarketDataView, PortfolioView)
    S->>D: history(...) bounded at t
    S-->>L: SignalEvent(s)
    L->>P: on_signal(signal)
    P->>R: allows(signal)? cap_quantity()
    P-->>L: OrderEvent(s)
    L->>B: submit(order)  (waits for open of t+1)
```

## Why the timing is right

| Decision | Uses information from | Executes at | Look-ahead? |
|---|---|---|---|
| Strategy signal | Closes up to *t* | Open of *t+1* | No: the close is known before the next open |
| Position size | `close[t]`, equity at *t* | Open of *t+1* | No. The fill price differs from the sizing price, as in reality, and the cash check absorbs the gap |
| Stop-loss | `close[t]` | Open of *t+1* | No. Gaps can make the loss larger than the stop level (a real effect) |
| Vol-based slippage | Closes up to *t-1* | Open of *t* | No: today's close is excluded explicitly |
| ML training | Samples whose label resolves at or before *t* | Prediction at *t* | No: labels are purged |

## How the pieces are tested

| Property | Test |
|---|---|
| Strategies cannot read the future | `tests/test_lookahead.py` (history bounds, `LookAheadError`, `shift(-1)` gives NaN, divergent-futures invariance for every strategy) |
| Signal on *t* fills at open of *t+1* | `tests/test_engine.py::test_signal_on_bar_t_fills_at_open_of_bar_t_plus_1` |
| `cash + positions == equity` at every bar | `tests/test_portfolio.py::test_cash_plus_positions_equals_equity_at_every_bar` (books rebuilt independently from fills) |
| Costs reduce equity by exactly the right amount | `tests/test_portfolio.py::test_round_trip_costs_reduce_equity_exactly` |
| Metrics match hand calculations | `tests/test_metrics.py` |
| Walk-forward training never sees test data | `tests/test_walkforward.py` |
| ML never trains on unresolved labels | `tests/test_ml_strategy.py` |

## Around the engine

- **`api.run_backtest(config)`** is the single entry point used by the CLI, the Streamlit
  app and the results script. It loads data with extra history for warm-up, runs the
  strategy and the benchmark through the same engine, and computes metrics.
- **`analytics/walkforward.py`** calls the engine many times: once per parameter
  combination on each training window (bars sliced to end at the training end), then once
  on the following test window with the winning parameters. It then chains the
  test-window returns together.
- **`reporting/`** only reads `BacktestResult` objects. It never touches the engine.
