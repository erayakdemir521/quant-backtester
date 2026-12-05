"""Event types that flow through the backtest's event queue.

An event-driven backtester mimics a live trading system: components never call
each other directly, they *communicate through events*:

    MarketEvent  (a new bar closed)        -> Portfolio marks to market, Strategy reacts
    SignalEvent  (strategy wants exposure) -> Portfolio sizes it and applies risk rules
    OrderEvent   (concrete share quantity) -> Broker queues it for the next open
    FillEvent    (order executed)          -> Portfolio updates cash and positions

Why bother, instead of a vectorised ``signal.shift(1) * returns`` one-liner?
Because the event loop makes the *timing* of information explicit. Each
component only ever reacts to things that have already happened, which is the
structural defence against look-ahead bias, and the same strategy code could
later be pointed at a live broker.

All events are frozen dataclasses: once something happened it cannot be
changed, which prevents a whole class of accidental-mutation bugs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from itertools import count

import pandas as pd

_order_ids = count(1)  # process-wide monotonically increasing order ids


class EventType(Enum):
    """Discriminator used by the engine to dispatch events."""

    MARKET = "MARKET"
    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"


class Direction(Enum):
    """What exposure a strategy wants in a ticker.

    ``EXIT`` means "go flat". Signals express *intent*; the portfolio decides
    the actual number of shares.
    """

    LONG = 1
    SHORT = -1
    EXIT = 0


class Side(Enum):
    """Order side. The integer value is the sign applied to share quantities."""

    BUY = 1
    SELL = -1


@dataclass(frozen=True)
class MarketEvent:
    """A new daily bar has closed for every ticker at ``timestamp``."""

    timestamp: pd.Timestamp
    type: EventType = field(default=EventType.MARKET, init=False)


@dataclass(frozen=True)
class SignalEvent:
    """A strategy's desired exposure in one ticker.

    Attributes:
        timestamp: Bar on which the signal was generated (its close is known).
        ticker: Symbol the signal refers to.
        direction: LONG, SHORT or EXIT.
        strength: Scales the position size, in ``(0, 1]``. E.g. a momentum
            strategy could use it to weight by rank. 1.0 means "full size".
        reason: Free-text tag for the trade log (e.g. ``"stop_loss"``).
    """

    timestamp: pd.Timestamp
    ticker: str
    direction: Direction
    strength: float = 1.0
    reason: str = "signal"
    type: EventType = field(default=EventType.SIGNAL, init=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.strength <= 1.0:
            raise ValueError(f"strength must be in (0, 1], got {self.strength}")


@dataclass(frozen=True)
class OrderEvent:
    """A market order for a concrete, positive number of shares.

    Orders created on bar *t* are executed by the broker at the **open of bar
    t+1**: the earliest moment a real trader could act on a signal computed
    from bar *t*'s close.
    """

    timestamp: pd.Timestamp
    ticker: str
    side: Side
    quantity: int
    reason: str = "signal"
    #: True when the order increases |position| (an entry); used for cash checks.
    opening: bool = True
    order_id: int = field(default_factory=lambda: next(_order_ids))
    type: EventType = field(default=EventType.ORDER, init=False)

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError(f"order quantity must be positive, got {self.quantity}")

    @property
    def signed_quantity(self) -> int:
        """Quantity with sign (+ for buy, - for sell)."""
        return self.side.value * self.quantity


@dataclass(frozen=True)
class FillEvent:
    """An executed order, including the costs it incurred.

    Attributes:
        timestamp: Bar on which the fill happened (the bar *after* the order).
        price: Execution price *including* slippage (worse than the raw open).
        commission: Broker fee in dollars, deducted from cash.
        slippage: Dollar cost of slippage, ``|price - open| * quantity``.
            Already included in ``price``; recorded separately for reporting.
        order_timestamp: When the order was created (for timing audits/tests).
    """

    timestamp: pd.Timestamp
    ticker: str
    side: Side
    quantity: int
    price: float
    commission: float
    slippage: float
    order_timestamp: pd.Timestamp
    order_id: int
    reason: str = "signal"
    type: EventType = field(default=EventType.FILL, init=False)

    @property
    def signed_quantity(self) -> int:
        """Quantity with sign (+ for buy, - for sell)."""
        return self.side.value * self.quantity

    @property
    def notional(self) -> float:
        """Absolute dollar value traded (used for turnover)."""
        return abs(self.quantity * self.price)


Event = MarketEvent | SignalEvent | OrderEvent | FillEvent
