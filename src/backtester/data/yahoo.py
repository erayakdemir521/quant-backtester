"""Yahoo Finance data source (via the ``yfinance`` package)."""

from __future__ import annotations

import pandas as pd

from backtester.data.base import DataSource, DataSourceError, validate_ohlcv


class YahooDataSource(DataSource):
    """Download daily bars from Yahoo Finance with adjusted prices.

    ``auto_adjust=True`` makes yfinance rescale *all* OHLC fields for splits
    and dividends. That matters: if only ``close`` were adjusted, a strategy
    filling at the (unadjusted) open would see fake jumps on every dividend
    date.

    Network access happens only here, which is why tests never instantiate
    this class.
    """

    name = "yahoo"

    def fetch(self, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Download bars for ``ticker`` from Yahoo (``end`` inclusive)."""
        import yfinance as yf  # imported lazily: slow import, network-only

        # yfinance treats `end` as exclusive, so add one day to include it.
        raw = yf.Ticker(ticker).history(
            start=pd.Timestamp(start).strftime("%Y-%m-%d"),
            end=(pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=True,
            actions=False,
        )
        if raw is None or raw.empty:
            raise DataSourceError(f"{ticker}: Yahoo returned no data for {start}..{end}")
        return validate_ohlcv(raw, ticker)
