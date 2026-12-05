"""The abstract ``DataSource`` interface and OHLCV validation helpers.

Why an interface?
    The engine should not care *where* prices come from. Today it is Yahoo
    Finance; tomorrow it could be a CSV dump, Polygon, or a database. By
    depending on a tiny abstract class instead of ``yfinance`` directly, every
    other module (and every test) can swap the source freely. Tests use an
    in-memory source so they never touch the network.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

#: Canonical column names every data source must return (lower-case).
OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")


class DataSourceError(RuntimeError):
    """Raised when a data source cannot deliver usable data for a request."""


class DataSource(ABC):
    """Abstract provider of daily OHLCV bars for a single ticker.

    Implementations must return a DataFrame that passes
    :func:`validate_ohlcv`: a timezone-naive, sorted, de-duplicated
    ``DatetimeIndex`` and the columns in :data:`OHLCV_COLUMNS`. Prices are
    expected to be *split- and dividend-adjusted* so that returns computed
    from them are total returns.
    """

    #: Short identifier used, e.g., as the cache sub-directory name.
    name: str = "abstract"

    @abstractmethod
    def fetch(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return daily bars for ``ticker`` with ``start <= date <= end``.

        Args:
            ticker: Symbol such as ``"AAPL"``.
            start: First date to include (inclusive).
            end: Last date to include (inclusive).

        Returns:
            A validated OHLCV DataFrame (may be empty if the ticker did not
            trade in the window).
        """


def validate_ohlcv(df: pd.DataFrame, ticker: str = "?") -> pd.DataFrame:
    """Normalise and sanity-check a raw OHLCV frame.

    The function is deliberately strict: silently accepting bad data (NaN
    prices, unsorted dates, duplicated bars) is one of the most common sources
    of wrong backtest results, and such bugs are very hard to spot later.

    Args:
        df: Raw frame with at least the OHLCV columns (any capitalisation).
        ticker: Used only to produce helpful error messages.

    Returns:
        A new frame with lower-case OHLCV columns only, float dtype, a sorted
        tz-naive ``DatetimeIndex`` named ``date`` and no duplicate dates.

    Raises:
        DataSourceError: If columns are missing or prices are non-positive.
    """
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    missing = [c for c in OHLCV_COLUMNS if c not in out.columns]
    if missing:
        raise DataSourceError(f"{ticker}: missing columns {missing}")
    out = out[list(OHLCV_COLUMNS)].astype(float)

    idx = pd.DatetimeIndex(pd.to_datetime(out.index))
    if idx.tz is not None:
        # Daily bars: the calendar date is what matters, not the exchange tz.
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "date"

    out = out[~out.index.duplicated(keep="last")].sort_index()
    # Rows where the price fields are all NaN are non-trading placeholders.
    out = out.dropna(subset=["open", "high", "low", "close"], how="any")

    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise DataSourceError(f"{ticker}: non-positive prices found")
    return out
