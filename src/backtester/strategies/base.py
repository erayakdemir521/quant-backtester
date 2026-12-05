"""The abstract ``Strategy`` base class.

A strategy is deliberately small: it receives a :class:`MarketDataView`
(prices up to the current bar only) and a read-only :class:`PortfolioView`,
and returns a list of :class:`SignalEvent`. It never places orders, never
sizes positions and never sees future data. That separation is what lets the
engine guarantee realistic fills and lets the same strategy run under
different sizing, cost and risk settings.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from backtester.engine.data_handler import MarketDataView
from backtester.engine.events import Direction, SignalEvent
from backtester.portfolio.portfolio import PortfolioView


class Strategy(ABC):
    """Base class for all strategies.

    Subclasses implement :meth:`on_bar` and declare their tunable parameters
    in ``param_grid`` (used by walk-forward optimisation). Parameters are plain
    constructor arguments, stored in :attr:`params` for reporting.

    Attributes:
        name: Registry name, e.g. ``"sma_crossover"``.
        param_grid: Default search space for optimisation.
    """

    name: ClassVar[str] = "base"
    param_grid: ClassVar[dict[str, list[Any]]] = {}

    def __init__(self, tickers: list[str], **params: Any) -> None:
        if not tickers:
            raise ValueError("a strategy needs at least one ticker")
        self.tickers = [t.upper() for t in tickers]
        self.params: dict[str, Any] = dict(params)

    @classmethod
    def is_valid_params(cls, params: dict[str, Any]) -> bool:
        """Whether a parameter combination is meaningful (used to prune grid searches)."""
        return True

    @property
    def warmup(self) -> int:
        """Bars of history needed before the first meaningful signal.

        The engine uses this to load extra history *before* the trading
        window, so indicators are fully formed on day one of trading.
        """
        return 0

    @abstractmethod
    def on_bar(self, data: MarketDataView, portfolio: PortfolioView) -> list[SignalEvent]:
        """React to a newly closed bar and return zero or more signals."""

    # ------------------------------------------------------------------ helpers
    def signal(
        self,
        data: MarketDataView,
        ticker: str,
        direction: Direction,
        strength: float = 1.0,
        reason: str | None = None,
    ) -> SignalEvent:
        """Convenience constructor stamping the current bar's date and strategy name."""
        return SignalEvent(data.current_date, ticker, direction, strength, reason or self.name)

    def describe(self) -> str:
        """Human-readable ``name(param=value, ...)`` string for reports."""
        args = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({args})"
