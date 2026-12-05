"""Position sizing: how many shares to hold when a strategy says "go long".

Separating sizing from signal generation is a deliberate design choice: the
*same* SMA-crossover logic can be run with $10k per trade, 20% of equity, or a
volatility target, and you can compare them without touching strategy code.

All sizers return a non-negative whole number of shares; the portfolio applies
the sign (long/short). We round **down** so a position never exceeds its
dollar budget.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from backtester.engine.data_handler import DataHandler

TRADING_DAYS = 252


class PositionSizer(ABC):
    """Strategy interface for position sizing."""

    @abstractmethod
    def target_quantity(
        self, ticker: str, price: float, equity: float, data: DataHandler, strength: float = 1.0
    ) -> int:
        """Number of shares (>= 0) to hold for a full-strength signal scaled by ``strength``.

        Args:
            ticker: Symbol being sized.
            price: Latest known price (the current bar's close).
            equity: Current portfolio equity (cash + positions at market).
            data: Data handler (bounded at the current bar) for sizers that
                need history, e.g. volatility targeting.
            strength: Signal strength in ``(0, 1]``.
        """


def _shares(dollars: float, price: float) -> int:
    """Whole shares purchasable with ``dollars`` (never negative)."""
    if price <= 0 or math.isnan(price) or dollars <= 0:
        return 0
    return int(np.floor(dollars / price))


@dataclass(frozen=True)
class FixedDollarSizer(PositionSizer):
    """Allocate a fixed dollar amount per position (e.g. $10,000)."""

    amount: float = 10_000.0

    def target_quantity(self, ticker, price, equity, data, strength=1.0) -> int:
        """``floor(amount * strength / price)``."""
        return _shares(self.amount * strength, price)


@dataclass(frozen=True)
class PercentEquitySizer(PositionSizer):
    """Allocate a fixed fraction of current equity per position.

    Position sizes grow as the account grows (compounding) and shrink after
    losses - the standard choice for most strategies.
    """

    pct: float = 0.95

    def target_quantity(self, ticker, price, equity, data, strength=1.0) -> int:
        """``floor(pct * equity * strength / price)``."""
        return _shares(self.pct * equity * strength, price)


@dataclass(frozen=True)
class VolatilityTargetSizer(PositionSizer):
    """Size each position so its *annualised volatility* hits a target.

    weight = target_vol / realised_vol, capped at ``max_weight``.

    With a 15% target, a wild stock (60% vol) gets 15/60 = 25% of equity,
    while a calm one (10% vol) would get 150%, which ``max_weight`` caps
    (no leverage by default). This equalises *risk* contribution instead of
    dollar contribution, which is how many professional managers size.

    Realised vol uses close-to-close returns up to and including the current
    bar - all known at sizing time.
    """

    target_vol: float = 0.15
    lookback: int = 20
    max_weight: float = 1.0

    def target_quantity(self, ticker, price, equity, data, strength=1.0) -> int:
        """Shares such that ``weight * equity`` has the target annualised vol."""
        closes = data.history(ticker, self.lookback + 1)["close"]
        rets = closes.pct_change().dropna()
        if len(rets) < 2:
            return 0  # not enough history to estimate risk: don't trade blind
        ann_vol = float(rets.std(ddof=1)) * math.sqrt(TRADING_DAYS)
        if ann_vol <= 0:
            return 0
        weight = min(self.target_vol / ann_vol, self.max_weight)
        return _shares(weight * equity * strength, price)
