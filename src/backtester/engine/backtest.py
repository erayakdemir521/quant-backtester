"""The event loop that drives a backtest bar by bar.

For every bar *t* the engine does exactly this, in this order::

    1. advance the data handler to bar t           (bar t becomes "now")
    2. broker fills orders from bar t-1 at open[t]  -> FillEvents
    3. emit MarketEvent(t) (bar t has closed)
         a. portfolio marks to market at close[t] and records equity
         b. risk manager checks stop-losses       -> SignalEvents (EXIT)
         c. strategy sees data up to t            -> SignalEvents
    4. drain the queue:
         SignalEvent -> portfolio -> OrderEvents
         OrderEvent  -> broker (queued for open[t+1])
         FillEvent   -> portfolio (cash/positions)

The ordering encodes the timeline of a real trading day: you can only trade
at the open on information from the previous close, and you only learn
today's close after the market has closed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from backtester.engine.data_handler import DataHandler
from backtester.engine.events import Event, EventType, MarketEvent
from backtester.execution.broker import SimulatedBroker
from backtester.execution.costs import CommissionModel, SlippageModel
from backtester.portfolio.portfolio import Portfolio
from backtester.portfolio.risk import RiskManager
from backtester.portfolio.sizing import PositionSizer
from backtester.strategies.base import Strategy


@dataclass
class BacktestResult:
    """Everything a backtest produced, ready for analytics and reporting.

    Attributes:
        equity: Daily DataFrame with ``cash, positions_value, gross_exposure,
            equity, n_positions`` (trading window only, warm-up excluded).
        fills: Every executed fill.
        trades: Completed round trips.
        strategy: Strategy description, e.g. ``"sma_crossover(fast=20, slow=50)"``.
        tickers: Universe traded.
        initial_capital: Starting cash.
        rejected_orders: Orders the broker could not fill.
        rejected_signals: Signals the risk manager refused.
        meta: Free-form extra information (costs, sizer, ...).
    """

    equity: pd.DataFrame
    fills: pd.DataFrame
    trades: pd.DataFrame
    strategy: str
    tickers: list[str]
    initial_capital: float
    rejected_orders: int = 0
    rejected_signals: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def equity_curve(self) -> pd.Series:
        """Equity as a Series indexed by date."""
        return self.equity["equity"]

    @property
    def returns(self) -> pd.Series:
        """Daily simple returns of the equity curve (first day measured vs initial capital)."""
        eq = self.equity_curve
        prev = eq.shift(1)
        prev.iloc[0] = self.initial_capital
        return eq / prev - 1.0


class Backtest:
    """Wires data, strategy, portfolio and broker together and runs the loop.

    Args:
        bars: ``ticker -> OHLCV DataFrame``. May start before ``trade_start``
            to provide indicator warm-up history.
        strategy: The strategy instance to run.
        initial_capital: Starting cash in dollars.
        sizer: Position sizer (default: 95% of equity).
        risk: Risk manager (default: no extra rules, long-only).
        commission: Commission model (default: none).
        slippage: Slippage model (default: none).
        trade_start: First date on which the strategy may trade and equity is
            recorded. Earlier bars are only used as history.
    """

    def __init__(
        self,
        bars: dict[str, pd.DataFrame],
        strategy: Strategy,
        initial_capital: float = 100_000.0,
        sizer: PositionSizer | None = None,
        risk: RiskManager | None = None,
        commission: CommissionModel | None = None,
        slippage: SlippageModel | None = None,
        trade_start: str | pd.Timestamp | None = None,
    ) -> None:
        self.data = DataHandler(bars)
        self.strategy = strategy
        self.portfolio = Portfolio(self.data, initial_capital, sizer, risk)
        self.broker = SimulatedBroker(self.data, commission, slippage)
        self.trade_start = (
            pd.Timestamp(trade_start) if trade_start is not None else self.data.dates[0]
        )
        if self.trade_start > self.data.dates[-1]:
            raise ValueError("trade_start is after the last available bar")
        self._queue: deque[Event] = deque()

    def run(self) -> BacktestResult:
        """Run the event loop over every bar and return the results."""
        data, broker, portfolio = self.data, self.broker, self.portfolio
        while data.has_next():
            date = data.advance()
            trading = date >= self.trade_start

            # (2) Market open: orders created on the previous bar fill at today's open.
            self._queue.extend(broker.execute_pending(lambda: portfolio.cash))
            # (3) Market close: today's bar is complete.
            self._queue.append(MarketEvent(date))
            # (4) Process everything that follows from it.
            self._drain(trading)

        return BacktestResult(
            equity=portfolio.equity_frame(),
            fills=portfolio.fills_frame(),
            trades=portfolio.trades_frame(),
            strategy=self.strategy.describe(),
            tickers=self.data.tickers,
            initial_capital=portfolio.initial_cash,
            rejected_orders=len(broker.rejected),
            rejected_signals=len(portfolio.risk.rejections),
            meta={
                "sizer": repr(portfolio.sizer),
                "commission": repr(broker.commission),
                "slippage": repr(broker.slippage),
                "risk": repr(portfolio.risk.config),
            },
        )

    def _drain(self, trading: bool) -> None:
        """Dispatch queued events until the queue is empty (FIFO order)."""
        while self._queue:
            event = self._queue.popleft()
            if event.type is EventType.MARKET:
                self._on_market(event, trading)
            elif event.type is EventType.SIGNAL:
                self._queue.extend(self.portfolio.on_signal(event))
            elif event.type is EventType.ORDER:
                self.broker.submit(event)
            elif event.type is EventType.FILL:
                self.portfolio.on_fill(event)

    def _on_market(self, event: MarketEvent, trading: bool) -> None:
        portfolio, data = self.portfolio, self.data
        # (3a) Value the book at today's close and record the equity point.
        portfolio.update_market(event.timestamp, record=trading)
        # The strategy is called during warm-up too, so stateful strategies
        # (e.g. the ML model) can learn, but warm-up signals are discarded.
        signals = self.strategy.on_bar(data.view(), portfolio.view())
        if not trading:
            return
        # (3b) Stop-losses go first so they take precedence over new signals.
        prices = {t: data.last_close(t) for t in portfolio.open_positions()}
        self._queue.extend(
            portfolio.risk.check_stops(
                event.timestamp, portfolio.open_positions(), prices, data.cursor
            )
        )
        # (3c) Then the strategy's own signals.
        self._queue.extend(signals)
