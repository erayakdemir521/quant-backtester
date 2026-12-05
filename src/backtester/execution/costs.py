"""Transaction-cost models: commissions and slippage.

Ignoring costs is one of the classic ways backtests lie. A strategy that
trades daily with a 0.05% edge per trade looks great at zero cost and loses
money once you pay ~0.1% per round trip. These models make costs explicit
and pluggable (the *strategy pattern*: the broker holds "some" commission
model and "some" slippage model and doesn't care which).

* **Commission** - the explicit fee your broker charges.
* **Slippage** - the implicit cost of trading: you buy a bit above and sell a
  bit below the quoted price because of the bid-ask spread and market impact.
  We model it by moving the fill price *against* the trader.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from backtester.engine.events import Side

# ======================================================================= commission


class CommissionModel(ABC):
    """Computes the dollar commission for a fill."""

    @abstractmethod
    def compute(self, quantity: int, price: float) -> float:
        """Commission in dollars for trading ``quantity`` shares at ``price``."""


@dataclass(frozen=True)
class NoCommission(CommissionModel):
    """Zero commission (useful as a baseline and in tests)."""

    def compute(self, quantity: int, price: float) -> float:
        """Always zero."""
        return 0.0


@dataclass(frozen=True)
class PerShareCommission(CommissionModel):
    """Fixed fee per share with a per-order minimum (Interactive-Brokers style).

    Args:
        per_share: Dollars per share, e.g. ``0.005``.
        minimum: Minimum dollars per order, e.g. ``1.0``.
    """

    per_share: float = 0.005
    minimum: float = 1.0

    def compute(self, quantity: int, price: float) -> float:
        """``max(minimum, per_share * |quantity|)``; zero for an empty order."""
        if quantity == 0:
            return 0.0
        return max(self.minimum, self.per_share * abs(quantity))


@dataclass(frozen=True)
class PercentageCommission(CommissionModel):
    """Fee proportional to traded notional.

    Args:
        rate: Fraction of notional, e.g. ``0.0005`` = 5 basis points.
    """

    rate: float = 0.0005

    def compute(self, quantity: int, price: float) -> float:
        """``rate * |quantity * price|``."""
        return self.rate * abs(quantity * price)


# ======================================================================= slippage


class SlippageModel(ABC):
    """Turns a reference price (the open) into a realistic, worse fill price."""

    @abstractmethod
    def slippage_fraction(self, daily_volatility: float) -> float:
        """Price impact as a fraction of price (e.g. 0.001 = 10 bps)."""

    def fill_price(self, side: Side, reference_price: float, daily_volatility: float) -> float:
        """Move the price against the trader: buys pay more, sells receive less.

        ``side.value`` is +1 for BUY and -1 for SELL, so one formula covers both.
        """
        frac = self.slippage_fraction(daily_volatility)
        return reference_price * (1.0 + side.value * frac)


@dataclass(frozen=True)
class NoSlippage(SlippageModel):
    """Fill exactly at the reference price."""

    def slippage_fraction(self, daily_volatility: float) -> float:
        """Always zero."""
        return 0.0


@dataclass(frozen=True)
class FixedBpsSlippage(SlippageModel):
    """Constant slippage in basis points (1 bp = 0.01%).

    Simple and transparent; a reasonable proxy for half the bid-ask spread of
    liquid large caps (a few bps).
    """

    bps: float = 5.0

    def slippage_fraction(self, daily_volatility: float) -> float:
        """``bps / 10_000``."""
        return self.bps / 10_000.0


@dataclass(frozen=True)
class VolatilitySlippage(SlippageModel):
    """Slippage proportional to recent daily volatility.

    Rationale: spreads widen and impact grows when markets are turbulent, so
    a fixed-bps model under-charges exactly when it matters (crashes).

    ``fraction = k * daily_vol``, floored at ``min_bps``. If volatility cannot
    be estimated yet (too little history) the floor is used.

    Args:
        k: Fraction of one daily standard deviation paid per trade.
        min_bps: Lower bound in basis points.
    """

    k: float = 0.1
    min_bps: float = 1.0

    def slippage_fraction(self, daily_volatility: float) -> float:
        """``max(k * daily_vol, min_bps / 10_000)``."""
        floor = self.min_bps / 10_000.0
        if daily_volatility is None or math.isnan(daily_volatility):
            return floor
        return max(self.k * daily_volatility, floor)
