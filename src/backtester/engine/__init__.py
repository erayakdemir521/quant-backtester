"""Event-driven core: events, the look-ahead-safe data handler and the main loop.

``Backtest`` / ``BacktestResult`` are imported lazily (see ``__getattr__``)
because ``engine.backtest`` depends on the portfolio and strategy packages,
which themselves import ``engine.events``; eager import would be circular.
"""

from backtester.engine.data_handler import DataHandler, LookAheadError, MarketDataView
from backtester.engine.events import (
    Direction,
    EventType,
    FillEvent,
    MarketEvent,
    OrderEvent,
    Side,
    SignalEvent,
)

__all__ = [
    "Backtest",
    "BacktestResult",
    "DataHandler",
    "Direction",
    "EventType",
    "FillEvent",
    "LookAheadError",
    "MarketDataView",
    "MarketEvent",
    "OrderEvent",
    "Side",
    "SignalEvent",
]


def __getattr__(name: str):
    if name in {"Backtest", "BacktestResult"}:
        from backtester.engine import backtest

        return getattr(backtest, name)
    raise AttributeError(name)
