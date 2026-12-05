"""Strategy 1: simple-moving-average crossover (trend following)."""

from __future__ import annotations

from typing import Any, ClassVar

from backtester.engine.data_handler import MarketDataView
from backtester.engine.events import Direction, SignalEvent
from backtester.portfolio.portfolio import PortfolioView
from backtester.strategies.base import Strategy


class SMACrossover(Strategy):
    """Go long when the fast SMA is above the slow SMA, exit (or short) when below.

    The idea: a short-term average above a long-term one indicates an uptrend.
    The classic "golden cross" is 50/200 days. It is a simple trend-following
    rule that tends to sit out long bear markets (lower drawdowns) at the cost
    of lagging at turning points.

    Signals are *state-based*: the strategy compares the desired state with
    what the portfolio holds and only signals when they differ. This makes it
    robust to warm-up windows and to positions closed by a stop-loss.

    With several tickers, each gets an equal ``1/n`` share of the sizer's budget.

    Args:
        tickers: Symbols to trade (typically one).
        fast: Fast SMA window in bars.
        slow: Slow SMA window in bars (must exceed ``fast``).
        allow_short: Short instead of going flat when fast < slow.
    """

    name = "sma_crossover"
    param_grid: ClassVar[dict[str, list[Any]]] = {"fast": [10, 20, 50], "slow": [50, 100, 200]}

    def __init__(
        self, tickers: list[str], fast: int = 50, slow: int = 200, allow_short: bool = False
    ) -> None:
        if not 0 < fast < slow:
            raise ValueError(f"need 0 < fast < slow, got fast={fast}, slow={slow}")
        super().__init__(tickers, fast=fast, slow=slow, allow_short=allow_short)
        self.fast, self.slow, self.allow_short = fast, slow, allow_short

    @classmethod
    def is_valid_params(cls, params: dict[str, Any]) -> bool:
        """Grid search helper: only combinations with fast < slow make sense."""
        return params.get("fast", 50) < params.get("slow", 200)

    @property
    def warmup(self) -> int:
        """The slow SMA needs ``slow`` bars."""
        return self.slow

    def on_bar(self, data: MarketDataView, portfolio: PortfolioView) -> list[SignalEvent]:
        """Compare SMAs on each ticker and signal when the desired state changes."""
        signals: list[SignalEvent] = []
        strength = 1.0 / len(self.tickers)
        for ticker in self.tickers:
            close = data.history(ticker, self.slow)["close"]
            if len(close) < self.slow:
                continue  # not enough history yet
            fast_ma = close.iloc[-self.fast :].mean()
            slow_ma = close.mean()  # exactly `slow` bars were requested
            held = portfolio.position(ticker)

            if fast_ma > slow_ma and held <= 0:
                signals.append(self.signal(data, ticker, Direction.LONG, strength))
            elif fast_ma < slow_ma:
                if self.allow_short and held >= 0:
                    signals.append(self.signal(data, ticker, Direction.SHORT, strength))
                elif not self.allow_short and held > 0:
                    signals.append(self.signal(data, ticker, Direction.EXIT))
        return signals
