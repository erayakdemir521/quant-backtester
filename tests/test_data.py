"""Tests for the data layer: validation, cache behaviour and offline sources."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.data import (
    CachedDataSource,
    DataSource,
    DataSourceError,
    InMemoryDataSource,
    SyntheticDataSource,
    load_bars,
    make_source,
    resolve_universe,
    validate_ohlcv,
)
from tests.conftest import make_bars


class CountingSource(DataSource):
    """Wraps an in-memory source and counts upstream calls (to test caching)."""

    name = "counting"

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.inner = InMemoryDataSource(frames)
        self.calls: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []

    def fetch(self, ticker, start, end):
        self.calls.append((ticker, start, end))
        return self.inner.fetch(ticker, start, end)


# ---------------------------------------------------------------- validation
def test_validate_normalises_columns_index_and_duplicates() -> None:
    idx = pd.to_datetime(["2020-01-03", "2020-01-02", "2020-01-02"]).tz_localize("US/Eastern")
    raw = pd.DataFrame(
        {
            "Open": [2, 1, 1.5],
            "High": [2, 1, 1.5],
            "Low": [2, 1, 1.5],
            "Close": [2, 1, 1.5],
            "Volume": [1, 1, 1],
            "Dividends": [0, 0, 0],
        },
        index=idx,
    )
    out = validate_ohlcv(raw, "X")
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.tz is None
    assert out.index.is_monotonic_increasing
    assert len(out) == 2  # duplicate date removed (last one kept)
    assert out.loc["2020-01-02", "close"] == 1.5


def test_validate_rejects_missing_columns_and_bad_prices() -> None:
    with pytest.raises(DataSourceError, match="missing"):
        validate_ohlcv(pd.DataFrame({"close": [1.0]}, index=[pd.Timestamp("2020-01-01")]))
    bad = make_bars([1.0, 2.0])
    bad.loc[bad.index[0], "close"] = -1
    with pytest.raises(DataSourceError, match="non-positive"):
        validate_ohlcv(bad)


def test_validate_drops_nan_rows() -> None:
    df = make_bars([1.0, 2.0, 3.0])
    df.iloc[1, :4] = np.nan
    assert len(validate_ohlcv(df)) == 2


# ---------------------------------------------------------------- cache
def test_cache_hits_after_first_download(tmp_path) -> None:
    upstream = CountingSource({"AAA": make_bars(np.arange(1, 61))})
    cache = CachedDataSource(upstream, tmp_path)
    start, end = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-28")

    first = cache.fetch("AAA", start, end)
    second = cache.fetch("AAA", start, end)

    assert len(upstream.calls) == 1  # second call served from parquet
    pd.testing.assert_frame_equal(first, second, check_freq=False)
    assert cache.is_cached("AAA", start, end)
    assert (tmp_path / "counting" / "AAA.parquet").exists()


def test_cache_serves_subrange_and_extends_on_miss(tmp_path) -> None:
    upstream = CountingSource({"AAA": make_bars(np.arange(1, 101))})
    cache = CachedDataSource(upstream, tmp_path)
    cache.fetch("AAA", pd.Timestamp("2020-02-01"), pd.Timestamp("2020-03-01"))
    # A sub-range is a hit...
    sub = cache.fetch("AAA", pd.Timestamp("2020-02-10"), pd.Timestamp("2020-02-20"))
    assert len(upstream.calls) == 1
    assert sub.index.min() >= pd.Timestamp("2020-02-10")
    # ...a wider range is a miss that downloads the *union* of both ranges.
    cache.fetch("AAA", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-15"))
    assert len(upstream.calls) == 2
    _, s, e = upstream.calls[-1]
    assert s == pd.Timestamp("2020-01-01") and e == pd.Timestamp("2020-03-01")


# ---------------------------------------------------------------- sources
def test_synthetic_source_is_deterministic_and_consistent() -> None:
    a = SyntheticDataSource(seed=1).fetch("XYZ", "2015-01-01", "2016-01-01")
    b = SyntheticDataSource(seed=1).fetch("XYZ", "2015-06-01", "2016-01-01")
    # Same ticker+seed => same path, and windows are slices of one path.
    pd.testing.assert_frame_equal(a.loc[b.index], b)
    c = SyntheticDataSource(seed=2).fetch("XYZ", "2015-01-01", "2016-01-01")
    assert not np.allclose(a["close"], c["close"])
    assert (a["high"] >= a[["open", "close"]].max(axis=1)).all()
    assert (a["low"] <= a[["open", "close"]].min(axis=1)).all()


def test_in_memory_unknown_ticker_raises() -> None:
    src = InMemoryDataSource({"AAA": make_bars([1, 2, 3])})
    with pytest.raises(DataSourceError):
        src.fetch("ZZZ", "2020-01-01", "2020-12-31")


def test_load_bars_skips_failures_but_not_all() -> None:
    src = InMemoryDataSource({"AAA": make_bars([1, 2, 3])})
    bars = load_bars(["aaa", "ZZZ", "AAA"], "2020-01-01", "2020-12-31", src)
    assert list(bars) == ["AAA"]
    with pytest.raises(DataSourceError, match="No data"):
        load_bars(["ZZZ"], "2020-01-01", "2020-12-31", src)


def test_make_source_and_universes() -> None:
    assert isinstance(make_source("synthetic"), SyntheticDataSource)
    assert isinstance(make_source("yahoo", "/tmp/x"), CachedDataSource)
    with pytest.raises(ValueError):
        make_source("bloomberg")
    assert "AAPL" in resolve_universe("TECH")
    with pytest.raises(KeyError):
        resolve_universe("nope")
