"""A parquet-backed cache that wraps any :class:`DataSource`.

Why cache?
    Re-downloading ten years of prices on every run is slow, hammers the
    provider, and makes results non-reproducible (Yahoo occasionally revises
    adjusted history). Caching to parquet makes repeated runs fast and stable.

Design: the decorator pattern
    ``CachedDataSource`` *is* a ``DataSource`` and *has* a ``DataSource``. The
    rest of the code cannot tell whether it talks to the cache or the network.

Coverage tracking
    We store, next to each parquet file, a tiny JSON sidecar recording the
    date range that was *requested*. Inferring coverage from the first/last bar
    alone would be wrong: a ticker that IPO'd in 2020 has no 2015 bars, and a
    naive check would re-download it forever.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from backtester.data.base import DataSource, validate_ohlcv

#: Environment variable that overrides the default cache directory.
CACHE_ENV_VAR = "BACKTESTER_CACHE_DIR"


def default_cache_dir() -> Path:
    """Return the cache directory (``$BACKTESTER_CACHE_DIR`` or ``./data_cache``)."""
    return Path(os.environ.get(CACHE_ENV_VAR, "data_cache"))


class CachedDataSource(DataSource):
    """Serve bars from local parquet files, falling back to ``source`` on a miss.

    Args:
        source: The upstream source used on a cache miss.
        cache_dir: Root directory; files go to ``<cache_dir>/<source.name>/``.
    """

    def __init__(self, source: DataSource, cache_dir: Path | str | None = None) -> None:
        self.source = source
        self.name = f"cached-{source.name}"
        root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.directory = root / source.name

    # ------------------------------------------------------------------ paths
    def _data_path(self, ticker: str) -> Path:
        return self.directory / f"{ticker.upper()}.parquet"

    def _meta_path(self, ticker: str) -> Path:
        return self.directory / f"{ticker.upper()}.json"

    # ------------------------------------------------------------------ API
    def fetch(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return bars from cache when the requested range is covered, else download.

        On a miss we download the *union* of the cached and requested ranges,
        so the cache only ever grows and never loses data it already had.
        """
        start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        coverage = self._read_coverage(ticker)
        if coverage is not None and coverage[0] <= start and coverage[1] >= end:
            cached = pd.read_parquet(self._data_path(ticker))
            return cached.loc[start:end].copy()

        fetch_start, fetch_end = start, end
        if coverage is not None:
            fetch_start, fetch_end = min(start, coverage[0]), max(end, coverage[1])
        fresh = validate_ohlcv(self.source.fetch(ticker, fetch_start, fetch_end), ticker)
        self._write(ticker, fresh, fetch_start, fetch_end)
        return fresh.loc[start:end].copy()

    def is_cached(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> bool:
        """Whether ``[start, end]`` can be served without touching the upstream source."""
        cov = self._read_coverage(ticker)
        return cov is not None and cov[0] <= pd.Timestamp(start) and cov[1] >= pd.Timestamp(end)

    # ------------------------------------------------------------------ helpers
    def _read_coverage(self, ticker: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        meta, data = self._meta_path(ticker), self._data_path(ticker)
        if not (meta.exists() and data.exists()):
            return None
        info = json.loads(meta.read_text(encoding="utf-8"))
        return pd.Timestamp(info["start"]), pd.Timestamp(info["end"])

    def _write(self, ticker: str, df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self._data_path(ticker))
        meta = {"ticker": ticker.upper(), "start": str(start.date()), "end": str(end.date())}
        self._meta_path(ticker).write_text(json.dumps(meta), encoding="utf-8")
