"""Strategy 3: mean reversion using RSI or Bollinger Bands."""

from __future__ import annotations

import math
from typing import Any, ClassVar

from backtester.engine.data_handler import MarketDataView
from backtester.engine.events import Direction, SignalEvent
from backtester.portfolio.portfolio import PortfolioView
from backtester.strategies.base import Strategy
from backtester.strategies.indicators import bollinger_bands, rsi


class MeanReversion(Strategy):
    """Buy short-term oversold dips and sell when the price normalises.

    Trend following bets that moves continue; mean reversion bets that
    *short-term* extremes snap back. Both can be true at different horizons.

    Two entry rules are available via ``mode``:

    * ``"rsi"`` - enter long when RSI < ``oversold``, exit when RSI > ``exit_level``.
    * ``"bollinger"`` - enter long when close < lower band, exit at the middle band.

    With ``allow_short`` the rules are mirrored (overbought -> short).

    Args:
        tickers: Symbols to trade.
        mode: ``"rsi"`` or ``"bollinger"``.
        rsi_period: RSI look-back.
        oversold / overbought: RSI entry thresholds.
        exit_level: RSI level at which positions are closed.
        bb_window / bb_std: Bollinger window and band width in std-devs.
        allow_short: Also trade the overbought side.
    """

    name = "mean_reversion"
    param_grid: ClassVar[dict[str, list[Any]]] = {
        "rsi_period": [7, 14],
        "oversold": [25, 30, 35],
        "exit_level": [50, 60],
    }

    def __init__(
        self,
        tickers: list[str],
        mode: str = "rsi",
        rsi_period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
        exit_level: float = 50.0,
        bb_window: int = 20,
        bb_std: float = 2.0,
        allow_short: bool = False,
    ) -> None:
        if mode not in {"rsi", "bollinger"}:
            raise ValueError("mode must be 'rsi' or 'bollinger'")
        if not 0 < oversold < exit_level < overbought < 100:
            raise ValueError("need 0 < oversold < exit_level < overbought < 100")
        super().__init__(
            tickers,
            mode=mode,
            rsi_period=rsi_period,
            oversold=oversold,
            overbought=overbought,
            exit_level=exit_level,
            bb_window=bb_window,
            bb_std=bb_std,
            allow_short=allow_short,
        )
        self.mode = mode
        self.rsi_period, self.oversold, self.overbought = rsi_period, oversold, overbought
        self.exit_level, self.bb_window, self.bb_std = exit_level, bb_window, bb_std
        self.allow_short = allow_short

    @property
    def warmup(self) -> int:
        """RSI's exponential smoothing needs several periods to converge."""
        return 10 * self.rsi_period if self.mode == "rsi" else self.bb_window

    def _rule(self, close) -> tuple[bool, bool, bool, bool] | None:
        """Return ``(enter_long, exit_long, enter_short, exit_short)`` for the last bar."""
        if self.mode == "rsi":
            value = rsi(close, self.rsi_period).iloc[-1]
            if math.isnan(value):
                return None
            return (
                value < self.oversold,
                value > self.exit_level,
                value > self.overbought,
                value < self.exit_level,
            )
        lower, mid, upper = (
            b.iloc[-1] for b in bollinger_bands(close, self.bb_window, self.bb_std)
        )
        if math.isnan(mid):
            return None
        price = close.iloc[-1]
        return price < lower, price >= mid, price > upper, price <= mid

    def on_bar(self, data: MarketDataView, portfolio: PortfolioView) -> list[SignalEvent]:
        """Evaluate the entry/exit rule for each ticker against what is held."""
        signals: list[SignalEvent] = []
        strength = 1.0 / len(self.tickers)
        for ticker in self.tickers:
            close = data.history(ticker, self.warmup + 1)["close"]
            if len(close) < self.warmup:
                continue
            rule = self._rule(close)
            if rule is None:
                continue
            enter_long, exit_long, enter_short, exit_short = rule
            held = portfolio.position(ticker)
            if held == 0:
                if enter_long:
                    signals.append(self.signal(data, ticker, Direction.LONG, strength))
                elif enter_short and self.allow_short:
                    signals.append(self.signal(data, ticker, Direction.SHORT, strength))
            elif (held > 0 and exit_long) or (held < 0 and exit_short):
                signals.append(self.signal(data, ticker, Direction.EXIT))
        return signals
