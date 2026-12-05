"""The simulated broker: turns orders into fills at the next bar's open.

Fill-timing rule (the most important line in any backtester):

    An order created on bar *t* (using bar *t*'s close) is filled at the
    **open of bar t+1**.

Filling at bar *t*'s close would be look-ahead bias: the close is only known
once the market has closed, at which point you can no longer trade at it.
The next open is the first price at which you could realistically act.

The engine calls :meth:`SimulatedBroker.execute_pending` right after it has
advanced the data handler to bar *t+1* and *before* the strategy sees that
bar, so pending orders always fill at the new bar's open.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from backtester.engine.data_handler import DataHandler
from backtester.engine.events import FillEvent, OrderEvent, Side
from backtester.execution.costs import CommissionModel, NoCommission, NoSlippage, SlippageModel


class SimulatedBroker:
    """Executes market orders against historical open prices.

    Args:
        data: The engine's data handler (the broker is "the market", so it may
            read the current bar, but - like everyone else - never the future).
        commission: Commission model; defaults to zero.
        slippage: Slippage model; defaults to zero.
        vol_lookback: Bars used to estimate daily volatility for
            volatility-based slippage.
    """

    def __init__(
        self,
        data: DataHandler,
        commission: CommissionModel | None = None,
        slippage: SlippageModel | None = None,
        vol_lookback: int = 20,
    ) -> None:
        self.data = data
        self.commission = commission or NoCommission()
        self.slippage = slippage or NoSlippage()
        self.vol_lookback = vol_lookback
        self._pending: list[OrderEvent] = []
        #: Orders that could not be filled (no price, or no cash), for auditing.
        self.rejected: list[tuple[OrderEvent, str]] = []

    @property
    def pending(self) -> list[OrderEvent]:
        """Orders waiting for the next open (a copy)."""
        return list(self._pending)

    def submit(self, order: OrderEvent) -> None:
        """Queue an order; it will be filled at the open of the next bar."""
        self._pending.append(order)

    def _daily_volatility(self, ticker: str) -> float:
        """Std-dev of daily close-to-close returns, using bars *before* today.

        We are filling at today's open, so today's close is still in the
        future: it is explicitly excluded by dropping the last history row.
        """
        hist = self.data.history(ticker, self.vol_lookback + 2)["close"].iloc[:-1]
        rets = hist.pct_change().dropna()
        return float(rets.std(ddof=1)) if len(rets) >= 2 else float("nan")

    def execute_pending(self, buying_power: Callable[[], float]) -> list[FillEvent]:
        """Fill every pending order at the current bar's open.

        Sells are executed before buys so that the cash they free up can fund
        the buys in the same rebalance (what a real portfolio manager does).
        Opening buys are scaled down to the available cash, including
        commission; an order that cannot afford even one share is rejected.

        Args:
            buying_power: Callable returning the portfolio's current cash. The
                broker keeps a local running balance as it fills orders.

        Returns:
            The fills, in execution order.
        """
        orders, self._pending = self._pending, []
        # Python's sort is stable; key False (sell) sorts before True (buy).
        orders.sort(key=lambda o: o.side is Side.BUY)
        cash = buying_power()
        fills: list[FillEvent] = []

        for order in orders:
            open_price = self.data.current_value(order.ticker, "open")
            if math.isnan(open_price):
                self.rejected.append((order, "no price on fill bar"))
                continue
            vol = self._daily_volatility(order.ticker)
            price = self.slippage.fill_price(order.side, open_price, vol)
            qty = order.quantity

            if order.side is Side.BUY and order.opening:
                qty = self._affordable_quantity(qty, price, cash)
                if qty <= 0:
                    self.rejected.append((order, "insufficient cash"))
                    continue

            commission = self.commission.compute(qty, price)
            # Running cash: buys spend, sells receive (commission always costs).
            cash -= order.side.value * qty * price + commission
            fills.append(
                FillEvent(
                    timestamp=self.data.current_date,
                    ticker=order.ticker,
                    side=order.side,
                    quantity=qty,
                    price=price,
                    commission=commission,
                    slippage=abs(price - open_price) * qty,
                    order_timestamp=order.timestamp,
                    order_id=order.order_id,
                    reason=order.reason,
                )
            )
        return fills

    def _affordable_quantity(self, qty: int, price: float, cash: float) -> int:
        """Largest ``q <= qty`` such that ``q * price + commission(q) <= cash``."""
        if cash <= 0:
            return 0
        qty = min(qty, int(np.floor(cash / price)))
        # Commission depends on qty, so step down until it fits (a few steps at most).
        while qty > 0 and qty * price + self.commission.compute(qty, price) > cash:
            qty -= 1
        return qty
