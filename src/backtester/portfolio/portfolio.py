"""The portfolio: cash, positions, equity curve and trade log.

Responsibilities:

1. **Turn signals into orders** - apply risk rules, ask the sizer for a target
   share count and emit an order for the *difference* to the current holding.
2. **Apply fills** - update cash and positions using the actual fill price and
   commission reported by the broker.
3. **Mark to market** - at every close, value positions at the closing price
   and record ``equity = cash + market value of positions``. This identity is
   the core accounting invariant and is asserted in the tests.
4. **Keep a trade log** - a "trade" (round trip) opens when a position goes
   from flat to non-zero and closes when it returns to flat. The log feeds
   win rate and profit factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType

import pandas as pd

from backtester.engine.data_handler import DataHandler
from backtester.engine.events import Direction, FillEvent, OrderEvent, Side, SignalEvent
from backtester.portfolio.risk import RiskManager
from backtester.portfolio.sizing import PercentEquitySizer, PositionSizer


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


@dataclass
class Trade:
    """A completed round trip (flat -> position -> flat)."""

    ticker: str
    direction: str  # "LONG" or "SHORT"
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    quantity: int  # largest absolute size held during the trade
    entry_price: float  # volume-weighted average entry price
    exit_price: float  # volume-weighted average exit price
    pnl: float  # net of commissions (slippage is already inside the prices)
    return_pct: float  # pnl / total entry notional
    commission: float


@dataclass
class Position:
    """An open position plus the bookkeeping for its current round trip."""

    ticker: str
    quantity: int = 0
    avg_price: float = 0.0
    entry_date: pd.Timestamp | None = None
    realized_pnl: float = 0.0  # gross price P&L realised so far in this trip
    commission: float = 0.0
    entry_qty: int = 0
    entry_notional: float = 0.0
    exit_qty: int = 0
    exit_notional: float = 0.0
    max_qty: int = 0

    def apply(self, fill: FillEvent) -> list[Trade]:
        """Update the position with a fill; return any trades it completed.

        A fill that flips the position (e.g. long 10 -> short 5) is split into
        a closing part and an opening part, with commission split pro rata.
        """
        q, p = fill.signed_quantity, fill.price
        old = self.quantity
        if old != 0 and _sign(old) != _sign(q) and abs(q) > abs(old):
            close_part = abs(old)
            ratio = close_part / abs(q)
            trades = self._apply(-old, p, fill.commission * ratio, fill.timestamp)
            trades += self._apply(q + old, p, fill.commission * (1 - ratio), fill.timestamp)
            return trades
        return self._apply(q, p, fill.commission, fill.timestamp)

    def _apply(self, q: int, p: float, commission: float, ts: pd.Timestamp) -> list[Trade]:
        old = self.quantity
        if old == 0:  # a new round trip starts
            self.entry_date = ts
        self.commission += commission
        if old == 0 or _sign(old) == _sign(q):
            # Opening / adding: the average price is the quantity-weighted mean.
            new = old + q
            self.avg_price = (abs(old) * self.avg_price + abs(q) * p) / abs(new)
            self.entry_qty += abs(q)
            self.entry_notional += abs(q) * p
            self.quantity = new
            self.max_qty = max(self.max_qty, abs(new))
            return []
        # Reducing: realise P&L on the closed shares relative to the average price.
        closed = abs(q)
        self.realized_pnl += closed * (p - self.avg_price) * _sign(old)
        self.exit_qty += closed
        self.exit_notional += closed * p
        self.quantity = old + q
        if self.quantity != 0:
            return []
        trade = Trade(
            ticker=self.ticker,
            direction="LONG" if old > 0 else "SHORT",
            entry_date=self.entry_date,
            exit_date=ts,
            quantity=self.max_qty,
            entry_price=self.entry_notional / self.entry_qty,
            exit_price=self.exit_notional / self.exit_qty,
            pnl=self.realized_pnl - self.commission,
            return_pct=(self.realized_pnl - self.commission) / self.entry_notional,
            commission=self.commission,
        )
        self._reset()
        return [trade]

    def _reset(self) -> None:
        """Return to a flat state, ready for the next round trip."""
        self.__dict__.update(Position(self.ticker).__dict__)


@dataclass(frozen=True)
class PortfolioView:
    """Read-only snapshot of the portfolio handed to strategies each bar.

    Strategies may need to know *what they hold* (e.g. "only buy if flat"),
    but they must not be able to change cash or positions directly.
    """

    cash: float
    equity: float
    positions: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))

    def position(self, ticker: str) -> int:
        """Signed share count held in ``ticker`` (0 if flat)."""
        return int(self.positions.get(ticker, 0))

    def is_flat(self, ticker: str) -> bool:
        """True if no position is held in ``ticker``."""
        return self.position(ticker) == 0

    @property
    def held_tickers(self) -> list[str]:
        """Tickers with a non-zero position."""
        return [t for t, q in self.positions.items() if q != 0]


class Portfolio:
    """Tracks cash and positions and converts signals into orders.

    Args:
        data: Data handler (prices up to the current bar only).
        initial_cash: Starting capital in dollars.
        sizer: Position sizer; defaults to 95% of equity per position.
        risk: Risk manager; defaults to no extra rules (long-only).
    """

    def __init__(
        self,
        data: DataHandler,
        initial_cash: float = 100_000.0,
        sizer: PositionSizer | None = None,
        risk: RiskManager | None = None,
    ) -> None:
        self.data = data
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.sizer = sizer or PercentEquitySizer()
        self.risk = risk or RiskManager()
        self.positions: dict[str, Position] = {}
        self._pending: dict[str, int] = {}  # ticker -> signed qty ordered, not yet filled
        self._equity = float(initial_cash)
        self.equity_records: list[dict] = []
        self.fills: list[FillEvent] = []
        self.trades: list[Trade] = []

    # ------------------------------------------------------------------ queries
    def quantity(self, ticker: str) -> int:
        """Signed shares currently held in ``ticker``."""
        pos = self.positions.get(ticker)
        return pos.quantity if pos else 0

    def market_value(self) -> float:
        """Net market value of all positions at the latest close (shorts negative)."""
        return sum(p.quantity * self.data.last_close(t) for t, p in self.positions.items())

    def gross_exposure(self) -> float:
        """Sum of absolute position values (long + |short|)."""
        return sum(abs(p.quantity * self.data.last_close(t)) for t, p in self.positions.items())

    @property
    def equity(self) -> float:
        """Equity as of the last mark-to-market."""
        return self._equity

    def view(self) -> PortfolioView:
        """Immutable snapshot for strategies."""
        held = {t: p.quantity for t, p in self.positions.items() if p.quantity != 0}
        return PortfolioView(self.cash, self._equity, MappingProxyType(held))

    def open_positions(self) -> dict[str, tuple[int, float]]:
        """``ticker -> (quantity, avg_price)`` for non-flat positions (used by stop checks)."""
        return {t: (p.quantity, p.avg_price) for t, p in self.positions.items() if p.quantity}

    # ------------------------------------------------------------------ events
    def update_market(self, timestamp: pd.Timestamp, record: bool = True) -> None:
        """Mark positions to the current close and (optionally) record the equity point.

        Called once per bar *after* that bar's fills, so the record reflects
        everything that happened on the bar. Also clears the pending-order
        book: the broker has by now filled or rejected every order.
        """
        self._pending.clear()
        mv = self.market_value()
        self._equity = self.cash + mv  # THE accounting identity
        if record:
            self.equity_records.append(
                {
                    "date": timestamp,
                    "cash": self.cash,
                    "positions_value": mv,
                    "gross_exposure": self.gross_exposure(),
                    "equity": self._equity,
                    "n_positions": sum(1 for p in self.positions.values() if p.quantity),
                }
            )

    def on_signal(self, signal: SignalEvent) -> list[OrderEvent]:
        """Convert a signal into zero, one or two orders (two when flipping sides)."""
        ticker = signal.ticker
        current = self.quantity(ticker) + self._pending.get(ticker, 0)
        n_open = len(
            {t for t, p in self.positions.items() if p.quantity}
            | {t for t, q in self._pending.items() if q}
        )
        if not self.risk.allows(signal, current, n_open, self.data.cursor):
            return []

        price = self.data.last_close(ticker)  # sizing uses the last known price
        if signal.direction is Direction.EXIT:
            target = 0
        else:
            if math.isnan(price):
                return []
            qty = self.sizer.target_quantity(
                ticker, price, self._equity, self.data, signal.strength
            )
            qty = self.risk.cap_quantity(qty, price, self._equity)
            target = signal.direction.value * qty

        delta = target - current
        if delta == 0:
            return []

        orders: list[OrderEvent] = []
        flipping = current != 0 and target != 0 and _sign(current) != _sign(target)
        if flipping:
            # Close first (never cash-capped), then open the new side.
            orders.append(self._order(signal, -current, opening=False))
            orders.append(self._order(signal, target, opening=True))
        else:
            opening = abs(target) > abs(current)
            orders.append(self._order(signal, delta, opening=opening))
        self._pending[ticker] = self._pending.get(ticker, 0) + delta
        return orders

    def _order(self, signal: SignalEvent, signed_qty: int, opening: bool) -> OrderEvent:
        side = Side.BUY if signed_qty > 0 else Side.SELL
        return OrderEvent(
            timestamp=signal.timestamp,
            ticker=signal.ticker,
            side=side,
            quantity=abs(signed_qty),
            reason=signal.reason,
            opening=opening,
        )

    def on_fill(self, fill: FillEvent) -> None:
        """Apply a fill: move cash, update the position, log completed trades."""
        # Buying spends cash, selling receives it; commission is always paid.
        self.cash -= fill.signed_quantity * fill.price + fill.commission
        pos = self.positions.setdefault(fill.ticker, Position(fill.ticker))
        self.trades.extend(pos.apply(fill))
        self.fills.append(fill)

    # ------------------------------------------------------------------ outputs
    def equity_frame(self) -> pd.DataFrame:
        """Equity curve as a DataFrame indexed by date."""
        cols = ["cash", "positions_value", "gross_exposure", "equity", "n_positions"]
        if not self.equity_records:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame(self.equity_records).set_index("date")[cols]

    def fills_frame(self) -> pd.DataFrame:
        """All fills as a DataFrame."""
        cols = [
            "timestamp", "order_timestamp", "ticker", "side", "quantity",
            "price", "commission", "slippage", "reason",
        ]  # fmt: skip
        rows = [
            {
                "timestamp": f.timestamp,
                "order_timestamp": f.order_timestamp,
                "ticker": f.ticker,
                "side": f.side.name,
                "quantity": f.quantity,
                "price": f.price,
                "commission": f.commission,
                "slippage": f.slippage,
                "reason": f.reason,
            }
            for f in self.fills
        ]
        return pd.DataFrame(rows, columns=cols)

    def trades_frame(self) -> pd.DataFrame:
        """Completed round-trip trades as a DataFrame."""
        cols = list(Trade.__dataclass_fields__)
        return pd.DataFrame([t.__dict__ for t in self.trades], columns=cols)
