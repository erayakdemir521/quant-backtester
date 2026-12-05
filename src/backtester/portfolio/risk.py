"""Portfolio-level risk rules applied on top of strategy signals.

Risk management lives in the portfolio, not in each strategy, so that rules
like "never hold more than 5 names" or "cut any loser at -10%" apply
uniformly to every strategy and can be switched on or off from the CLI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtester.engine.events import Direction, SignalEvent


@dataclass(frozen=True)
class RiskConfig:
    """Typed configuration for :class:`RiskManager`. ``None`` disables a rule.

    Attributes:
        max_position_pct: Cap on a single position's notional as a fraction
            of equity (e.g. 0.25 => at most 25% in any one stock).
        max_positions: Maximum number of simultaneously open positions.
        stop_loss_pct: Exit when the close moves this fraction against the
            average entry price (e.g. 0.10 = -10%). Checked on each close; the
            exit fills at the next open, like every other order.
        stop_cooldown_bars: After a stop-out, block re-entry in that ticker for
            this many bars (otherwise a still-bullish strategy re-buys the very
            next day and the stop is pointless).
        allow_short: Long-only by default; set True to accept SHORT signals.
    """

    max_position_pct: float | None = None
    max_positions: int | None = None
    stop_loss_pct: float | None = None
    stop_cooldown_bars: int = 5
    allow_short: bool = False


class RiskManager:
    """Applies :class:`RiskConfig` rules to signals, sizes and open positions."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self._cooldown_until: dict[str, int] = {}  # ticker -> first bar index allowed
        #: (timestamp, ticker, reason) for every rejected signal, for auditing.
        self.rejections: list[tuple[pd.Timestamp, str, str]] = []

    def _reject(self, signal: SignalEvent, why: str) -> bool:
        self.rejections.append((signal.timestamp, signal.ticker, why))
        return False

    def allows(
        self, signal: SignalEvent, current_qty: int, open_positions: int, bar_index: int
    ) -> bool:
        """Decide whether a signal may be acted on.

        Exits are always allowed (reducing risk must never be blocked).

        Args:
            signal: Incoming signal.
            current_qty: Position plus pending orders in this ticker.
            open_positions: Number of tickers with non-zero (position + pending).
            bar_index: Current bar number, for cooldowns.
        """
        if signal.direction is Direction.EXIT:
            return True
        if signal.direction is Direction.SHORT and not self.config.allow_short:
            return self._reject(signal, "shorting disabled")
        if bar_index < self._cooldown_until.get(signal.ticker, -1):
            return self._reject(signal, "stop-loss cooldown")
        is_new_position = current_qty == 0
        max_pos = self.config.max_positions
        if is_new_position and max_pos is not None and open_positions >= max_pos:
            return self._reject(signal, "max positions reached")
        return True

    def cap_quantity(self, quantity: int, price: float, equity: float) -> int:
        """Shrink ``quantity`` so the position is at most ``max_position_pct`` of equity."""
        cap = self.config.max_position_pct
        if cap is None or price <= 0 or math.isnan(price):
            return quantity
        max_qty = int(np.floor(cap * max(equity, 0.0) / price))
        return min(quantity, max_qty)

    def check_stops(
        self,
        timestamp: pd.Timestamp,
        positions: dict[str, tuple[int, float]],
        prices: dict[str, float],
        bar_index: int,
    ) -> list[SignalEvent]:
        """Return EXIT signals for positions that breached their stop-loss.

        Args:
            timestamp: Current bar.
            positions: ``ticker -> (signed quantity, average entry price)``.
            prices: ``ticker -> current close``.
            bar_index: Current bar number (used to start the cooldown).
        """
        stop = self.config.stop_loss_pct
        if stop is None:
            return []
        exits: list[SignalEvent] = []
        for ticker, (qty, avg_price) in positions.items():
            price = prices.get(ticker, float("nan"))
            if qty == 0 or math.isnan(price):
                continue
            # Long loses when price falls; short loses when price rises.
            breached = (
                price <= avg_price * (1 - stop) if qty > 0 else price >= avg_price * (1 + stop)
            )
            if breached:
                exits.append(SignalEvent(timestamp, ticker, Direction.EXIT, reason="stop_loss"))
                self._cooldown_until[ticker] = bar_index + 1 + self.config.stop_cooldown_bars
        return exits
