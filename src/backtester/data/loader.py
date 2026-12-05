"""High-level helpers to load many tickers at once and build data sources by name."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from backtester.data.base import DataSource, DataSourceError
from backtester.data.cache import CachedDataSource
from backtester.data.synthetic import SyntheticDataSource
from backtester.data.yahoo import YahooDataSource


def make_source(name: str = "yahoo", cache_dir: Path | str | None = None) -> DataSource:
    """Build a data source by name.

    ``"yahoo"`` is always wrapped in the parquet cache; ``"synthetic"`` is
    generated on the fly and needs no cache.
    """
    name = name.lower()
    if name == "yahoo":
        return CachedDataSource(YahooDataSource(), cache_dir)
    if name == "synthetic":
        return SyntheticDataSource()
    raise ValueError(f"Unknown data source '{name}' (expected 'yahoo' or 'synthetic')")


def load_bars(
    tickers: Iterable[str],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    source: DataSource,
) -> dict[str, pd.DataFrame]:
    """Load OHLCV bars for several tickers.

    Tickers that return no data are dropped with an error only if *all* of
    them fail, so one delisted symbol does not kill a 15-stock universe run.

    Returns:
        Mapping ``ticker -> OHLCV DataFrame`` (insertion order preserved).
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    bars: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    for ticker in dict.fromkeys(t.upper() for t in tickers):  # de-dup, keep order
        try:
            df = source.fetch(ticker, start, end)
        except DataSourceError as exc:
            errors.append(str(exc))
            continue
        if df.empty:
            errors.append(f"{ticker}: no bars in {start.date()}..{end.date()}")
            continue
        bars[ticker] = df
    if not bars:
        raise DataSourceError("No data loaded. " + "; ".join(errors))
    return bars
