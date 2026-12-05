"""Offline data sources: deterministic synthetic prices and in-memory frames.

These exist for two reasons:

1. **Tests** must be fast, deterministic and must not need the internet.
2. **Demos** (``--source synthetic`` on the CLI) let anyone try the engine
   without network access or API limits.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from backtester.data.base import DataSource, DataSourceError, validate_ohlcv


class InMemoryDataSource(DataSource):
    """Serve pre-built DataFrames, keyed by ticker. Ideal for unit tests."""

    name = "memory"

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.frames = {t.upper(): validate_ohlcv(df, t) for t, df in frames.items()}

    def fetch(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return the stored frame for ``ticker`` restricted to ``[start, end]``."""
        try:
            df = self.frames[ticker.upper()]
        except KeyError as exc:
            raise DataSourceError(f"{ticker}: not available in memory source") from exc
        return df.loc[pd.Timestamp(start) : pd.Timestamp(end)].copy()


class SyntheticDataSource(DataSource):
    """Generate geometric-Brownian-motion OHLCV bars on business days.

    The random seed is derived from ``(seed, ticker)`` so the same ticker
    always produces the same path regardless of request order. Each ticker
    gets its own drift/volatility so cross-sectional strategies (momentum)
    have something to rank.

    Args:
        seed: Global seed; change it to get a different "market".
        start_price: Price on the first generated day.
        origin: First date of the underlying (cached) path. Requests are sliced
            from one long path so different windows are mutually consistent.
    """

    name = "synthetic"

    def __init__(
        self,
        seed: int = 42,
        start_price: float = 100.0,
        origin: str = "2000-01-03",
        horizon: str = "2030-12-31",
    ) -> None:
        self.seed = seed
        self.start_price = start_price
        self.origin = pd.Timestamp(origin)
        self.horizon = pd.Timestamp(horizon)
        self._paths: dict[str, pd.DataFrame] = {}

    def _ticker_seed(self, ticker: str) -> int:
        # crc32 is stable across processes (unlike Python's salted hash()).
        return (zlib.crc32(ticker.upper().encode()) + self.seed) % (2**32)

    def _path(self, ticker: str) -> pd.DataFrame:
        if ticker not in self._paths:
            rng = np.random.default_rng(self._ticker_seed(ticker))
            dates = pd.bdate_range(self.origin, self.horizon)
            n = len(dates)
            mu = rng.uniform(0.02, 0.15) / 252  # daily drift
            sigma = rng.uniform(0.15, 0.40) / np.sqrt(252)  # daily vol
            # Close-to-close log returns; GBM => prices stay strictly positive.
            log_ret = rng.normal(mu - 0.5 * sigma**2, sigma, n)
            close = self.start_price * np.exp(np.cumsum(log_ret))
            # The open gaps from the previous close by a small fraction of vol.
            prev_close = np.concatenate([[self.start_price], close[:-1]])
            open_ = prev_close * np.exp(rng.normal(0, sigma * 0.3, n))
            hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, sigma * 0.5, n)))
            lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, sigma * 0.5, n)))
            volume = rng.integers(500_000, 5_000_000, n).astype(float)
            df = pd.DataFrame(
                {"open": open_, "high": hi, "low": lo, "close": close, "volume": volume},
                index=dates,
            )
            self._paths[ticker] = validate_ohlcv(df, ticker)
        return self._paths[ticker]

    def fetch(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return the slice ``[start, end]`` of this ticker's synthetic path."""
        return self._path(ticker.upper()).loc[pd.Timestamp(start) : pd.Timestamp(end)].copy()
