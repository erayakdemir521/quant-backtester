"""Test-only strategies with fully scripted behaviour."""

from __future__ import annotations

import numpy as np

from backtester.engine.data_handler import MarketDataView
from backtester.engine.events import Direction, SignalEvent
from backtester.portfolio.portfolio import PortfolioView
from backtester.strategies.base import Strategy


class ScriptedStrategy(Strategy):
    """Emit pre-defined signals on given bar indices.

    ``script`` maps ``bar_index -> [(ticker, Direction, strength), ...]``.
    """

    name = "scripted"

    def __init__(self, tickers, script):
        super().__init__(tickers)
        self.script = script

    def on_bar(self, data: MarketDataView, portfolio: PortfolioView) -> list[SignalEvent]:
        return [self.signal(data, t, d, s) for t, d, s in self.script.get(data.bar_index, [])]


class RandomStrategy(Strategy):
    """Random long/exit/short decisions: a fuzzer for accounting invariants."""

    name = "random"

    def __init__(self, tickers, seed=0, allow_short=False):
        super().__init__(tickers)
        self.rng = np.random.default_rng(seed)
        self.allow_short = allow_short

    def on_bar(self, data, portfolio):
        choices = [Direction.LONG, Direction.EXIT] + ([Direction.SHORT] if self.allow_short else [])
        out = []
        for t in self.tickers:
            if self.rng.random() < 0.15:
                d = choices[self.rng.integers(len(choices))]
                out.append(self.signal(data, t, d, float(self.rng.uniform(0.2, 1.0))))
        return out
