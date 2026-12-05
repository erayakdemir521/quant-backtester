"""The look-ahead-safe market data handler.

This module is the engine's main defence against **look-ahead bias**: using
information in a backtest that would not have been available at that moment
in real life (e.g. deciding today using tomorrow's close). Look-ahead bias
makes almost any strategy look brilliant on paper and lose money live.

How it is enforced (not just "by convention"):

* :class:`DataHandler` owns the full price history but keeps a **cursor**
  pointing at the current bar. It is used only by the engine and the broker.
* Strategies never get the handler. They get a :class:`MarketDataView`, which
  exposes read-only methods that **slice the data up to the cursor** and
  return *copies*. There is no method that returns future rows, and asking
  for a future date raises :class:`LookAheadError`.

Python cannot stop deliberately malicious code (anything can be reached
through introspection), but an honest strategy author cannot accidentally
peek ahead, which is the realistic threat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.data.base import OHLCV_COLUMNS

_FIELD_INDEX = {name: i for i, name in enumerate(OHLCV_COLUMNS)}


class LookAheadError(LookupError):
    """Raised when code asks for data from the future."""


class DataHandler:
    """Holds aligned OHLCV arrays for many tickers and walks through them bar by bar.

    All tickers are aligned to the *union* of their trading dates. A ticker
    that did not trade on a date (e.g. before its IPO) has NaNs there, which
    lets multi-asset backtests include stocks with different histories.

    Data is stored as one ``(n_dates, 5)`` NumPy array per ticker: slicing a
    NumPy array is far faster than slicing a DataFrame on every bar.

    Args:
        bars: Mapping ``ticker -> validated OHLCV DataFrame``.
    """

    def __init__(self, bars: dict[str, pd.DataFrame]) -> None:
        if not bars:
            raise ValueError("DataHandler needs at least one ticker")
        calendar = pd.DatetimeIndex(sorted(set().union(*(df.index for df in bars.values()))))
        self._dates = calendar
        self._tickers = list(bars)
        self._arrays: dict[str, np.ndarray] = {
            t: df.reindex(calendar)[list(OHLCV_COLUMNS)].to_numpy(dtype=float, copy=True)
            for t, df in bars.items()
        }
        self._cursor = -1  # -1 = "before the first bar"

    # ------------------------------------------------------------------ navigation
    @property
    def dates(self) -> pd.DatetimeIndex:
        """The full calendar. Engine-only: strategies get :class:`MarketDataView`."""
        return self._dates

    @property
    def tickers(self) -> list[str]:
        """Tickers in the order they were supplied."""
        return list(self._tickers)

    @property
    def cursor(self) -> int:
        """Integer position of the current bar (``-1`` before the first)."""
        return self._cursor

    @property
    def current_date(self) -> pd.Timestamp:
        """Timestamp of the current bar."""
        if self._cursor < 0:
            raise RuntimeError("advance() has not been called yet")
        return self._dates[self._cursor]

    def has_next(self) -> bool:
        """Whether another bar is available."""
        return self._cursor + 1 < len(self._dates)

    def advance(self) -> pd.Timestamp:
        """Move the cursor one bar forward and return the new current date."""
        if not self.has_next():
            raise StopIteration("no more bars")
        self._cursor += 1
        return self._dates[self._cursor]

    # ------------------------------------------------------------------ current bar
    def current_value(self, ticker: str, field: str) -> float:
        """Value of ``field`` on the current bar (NaN if the ticker did not trade)."""
        return float(self._arrays[ticker][self._cursor, _FIELD_INDEX[field]])

    def last_close(self, ticker: str) -> float:
        """Most recent non-NaN close up to and including the current bar.

        Used for marking positions to market when a ticker has no bar today
        (e.g. a trading halt) - we value it at its last known price.
        """
        closes = self._arrays[ticker][: self._cursor + 1, _FIELD_INDEX["close"]]
        valid = closes[~np.isnan(closes)]
        return float(valid[-1]) if valid.size else float("nan")

    # ------------------------------------------------------------------ history
    def history(self, ticker: str, lookback: int | None = None) -> pd.DataFrame:
        """OHLCV rows up to and including the current bar (never beyond).

        Args:
            ticker: Symbol.
            lookback: Number of most recent *calendar* bars to return
                (``None`` = everything so far). Rows where the ticker did not
                trade are dropped, so the result can be shorter.

        Returns:
            A fresh DataFrame copy; mutating it cannot affect the engine.
        """
        if self._cursor < 0:
            return pd.DataFrame(columns=list(OHLCV_COLUMNS), dtype=float)
        end = self._cursor + 1  # exclusive slice end => the current bar is the last row
        start = 0 if lookback is None else max(0, end - lookback)
        block = self._arrays[ticker][start:end].copy()
        df = pd.DataFrame(block, index=self._dates[start:end], columns=list(OHLCV_COLUMNS))
        df.index.name = "date"
        return df.dropna(subset=["close"])

    def close_panel(self, lookback: int | None = None) -> pd.DataFrame:
        """Closing prices for all tickers (columns) up to the current bar."""
        if self._cursor < 0:
            return pd.DataFrame(columns=self._tickers, dtype=float)
        end = self._cursor + 1
        start = 0 if lookback is None else max(0, end - lookback)
        data = {t: self._arrays[t][start:end, _FIELD_INDEX["close"]].copy() for t in self._tickers}
        return pd.DataFrame(data, index=self._dates[start:end])

    def view(self) -> MarketDataView:
        """Create the restricted, read-only view handed to strategies."""
        return MarketDataView(self)


class MarketDataView:
    """The *only* market-data interface strategies receive.

    Every method is bounded by the handler's cursor. The handler is stored in
    a name-mangled attribute, and the class uses ``__slots__`` so no other
    attributes can be attached.
    """

    __slots__ = ("__handler",)

    def __init__(self, handler: DataHandler) -> None:
        self.__handler = handler

    @property
    def current_date(self) -> pd.Timestamp:
        """Date of the bar that just closed."""
        return self.__handler.current_date

    @property
    def bar_index(self) -> int:
        """How many bars have elapsed (0 on the first bar)."""
        return self.__handler.cursor

    @property
    def tickers(self) -> list[str]:
        """All tickers in the backtest universe."""
        return self.__handler.tickers

    def history(self, ticker: str, lookback: int | None = None) -> pd.DataFrame:
        """OHLCV history up to and including the current bar. See :meth:`DataHandler.history`."""
        return self.__handler.history(ticker, lookback)

    def close_panel(self, lookback: int | None = None) -> pd.DataFrame:
        """Closes of all tickers up to and including the current bar."""
        return self.__handler.close_panel(lookback)

    def latest(self, ticker: str, field: str = "close") -> float:
        """Value of ``field`` on the current bar (NaN if the ticker did not trade)."""
        return self.__handler.current_value(ticker, field)

    def get_bar(self, ticker: str, date: str | pd.Timestamp) -> pd.Series:
        """Return the bar for a specific past date.

        Raises:
            LookAheadError: If ``date`` is after the current bar.
            KeyError: If the ticker did not trade on ``date``.
        """
        date = pd.Timestamp(date)
        if date > self.current_date:
            raise LookAheadError(
                f"Strategy requested {ticker} on {date.date()} but the current bar is "
                f"{self.current_date.date()}: future data is not available."
            )
        hist = self.__handler.history(ticker)
        if date not in hist.index:
            raise KeyError(f"{ticker} has no bar on {date.date()}")
        return hist.loc[date]
