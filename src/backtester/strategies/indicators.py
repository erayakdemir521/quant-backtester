"""Technical indicators as pure, backward-looking functions.

Every function here only uses *past and current* values (rolling windows and
exponential averages look backwards), so computing them on the history a
strategy receives can never leak future information.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average over the last ``window`` observations."""
    return series.rolling(window, min_periods=window).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing.

    RSI = 100 - 100 / (1 + RS), where RS = average gain / average loss.
    Wilder's smoothing is an exponential average with ``alpha = 1/period``.
    Values near 0 mean "oversold" (prices fell hard recently), near 100
    "overbought".

    Edge cases: no losses in the window gives RSI = 100; no movement at all
    gives NaN (undefined).
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 and avg_gain > 0 => rs = inf => RSI 100 (handled by the formula);
    # both zero => 0/0 = NaN, which correctly signals "undefined".
    return out


def bollinger_bands(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands: (lower, middle, upper).

    The middle band is the SMA; the outer bands sit ``num_std`` rolling
    standard deviations away. Prices outside the bands are "stretched" and,
    for a mean-reversion trader, likely to snap back.
    """
    mid = sma(close, window)
    std = close.rolling(window, min_periods=window).std(ddof=0)
    return mid - num_std * std, mid, mid + num_std * std


def realized_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling standard deviation of daily simple returns (not annualised)."""
    return close.pct_change().rolling(window, min_periods=window).std(ddof=1)
