"""Strategy 2: cross-sectional momentum with monthly rebalancing."""

from __future__ import annotations

from typing import Any, ClassVar

import pandas as pd

from backtester.engine.data_handler import MarketDataView
from backtester.engine.events import Direction, SignalEvent
from backtester.portfolio.portfolio import PortfolioView
from backtester.strategies.base import Strategy


class CrossSectionalMomentum(Strategy):
    """Each month, rank the universe by past return and hold the top N equally weighted.

    "Momentum" is one of the most robust anomalies in finance (Jegadeesh &
    Titman, 1993): stocks that did well over the past 3-12 months tend to keep
    outperforming for a while. *Cross-sectional* means we compare stocks with
    each other (relative strength) rather than with their own past.

    The score skips the most recent ``skip`` bars (default ~1 month) because
    very short-term returns tend to *reverse* - the standard "12-1" momentum
    construction.

    Score for ticker i at bar t::

        momentum_i = close[t - skip] / close[t - skip - lookback] - 1

    Args:
        tickers: The universe to rank.
        lookback: Formation period in bars (126 ~ 6 months).
        top_n: Number of winners to hold.
        skip: Most recent bars excluded from the score.
    """

    name = "momentum"
    param_grid: ClassVar[dict[str, list[Any]]] = {
        "lookback": [63, 126, 252],
        "top_n": [3, 5],
        "skip": [0, 21],
    }

    def __init__(
        self, tickers: list[str], lookback: int = 126, top_n: int = 5, skip: int = 21
    ) -> None:
        if lookback <= 0 or top_n <= 0 or skip < 0:
            raise ValueError("lookback and top_n must be positive, skip non-negative")
        super().__init__(tickers, lookback=lookback, top_n=top_n, skip=skip)
        self.lookback, self.top_n, self.skip = lookback, top_n, skip
        self._last_rebalance: pd.Period | None = None

    @property
    def warmup(self) -> int:
        """Need ``lookback + skip`` bars to compute the first score."""
        return self.lookback + self.skip + 1

    def scores(self, data: MarketDataView) -> pd.Series:
        """Momentum score per ticker (NaN-free; tickers lacking history are dropped)."""
        panel = data.close_panel(self.lookback + self.skip + 1)
        if len(panel) < self.lookback + self.skip + 1:
            return pd.Series(dtype=float)
        # iloc[0] is t-skip-lookback, iloc[-1-skip] is t-skip.
        past, recent = panel.iloc[0], panel.iloc[-1 - self.skip]
        return (recent / past - 1.0).dropna()

    def on_bar(self, data: MarketDataView, portfolio: PortfolioView) -> list[SignalEvent]:
        """Rebalance on the first bar of each month (or whenever we hold nothing)."""
        month = data.current_date.to_period("M")
        if month == self._last_rebalance and portfolio.held_tickers:
            return []
        scores = self.scores(data)
        if scores.empty:
            return []
        self._last_rebalance = month

        winners = list(scores.sort_values(ascending=False).index[: self.top_n])
        signals = [
            self.signal(data, t, Direction.EXIT, reason="momentum_rebalance")
            for t in portfolio.held_tickers
            if t not in winners
        ]
        # Equal weight: each winner gets 1/top_n of the sizer's budget. Existing
        # winners are re-sized to the new target (the portfolio trades the delta).
        signals += [
            self.signal(data, t, Direction.LONG, 1.0 / self.top_n, reason="momentum_rebalance")
            for t in winners
        ]
        return signals
