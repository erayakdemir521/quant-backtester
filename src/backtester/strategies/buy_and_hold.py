"""Baseline: buy on the first tradable bar and hold forever."""

from __future__ import annotations

import math

from backtester.engine.data_handler import MarketDataView
from backtester.engine.events import Direction, SignalEvent
from backtester.portfolio.portfolio import PortfolioView
from backtester.strategies.base import Strategy


class BuyAndHold(Strategy):
    """Equal-weight buy-and-hold. Used as the benchmark (e.g. SPY).

    Running the benchmark *through the same engine* means it pays the same
    costs and fills at the same next-open prices as the strategies, so the
    comparison is apples to apples.
    """

    name = "buy_and_hold"

    def on_bar(self, data: MarketDataView, portfolio: PortfolioView) -> list[SignalEvent]:
        """Signal LONG for any ticker not yet held (in practice: only once)."""
        strength = 1.0 / len(self.tickers)
        return [
            self.signal(data, t, Direction.LONG, strength)
            for t in self.tickers
            if portfolio.is_flat(t) and not math.isnan(data.latest(t))
        ]
