"""Benchmark-relative statistics: alpha, beta, correlation, information ratio.

Beating the S&P 500 in a bull market is easy if you simply take more risk.
CAPM-style regression separates the two sources of return:

    r_strategy = alpha + beta * r_benchmark + noise

* **beta** - how much of the benchmark's moves the strategy inherits
  (1.0 = moves with the market; 0.5 = half as much).
* **alpha** - the return left over that the benchmark does *not* explain:
  the part that is genuinely "skill" (or luck).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backtester.analytics.metrics import TRADING_DAYS


def align_returns(strategy: pd.Series, benchmark: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Inner-join two return series on their dates and drop missing values."""
    joined = pd.concat({"s": strategy, "b": benchmark}, axis=1, join="inner").dropna()
    return joined["s"], joined["b"]


def alpha_beta(
    strategy: pd.Series, benchmark: pd.Series, periods_per_year: int = TRADING_DAYS
) -> tuple[float, float]:
    """OLS alpha (annualised) and beta of strategy returns on benchmark returns.

    ``beta = cov(r_s, r_b) / var(r_b)`` and
    ``alpha_daily = mean(r_s) - beta * mean(r_b)``; annual alpha = ``alpha_daily * 252``.
    (Risk-free rate assumed zero for simplicity.)
    """
    s, b = align_returns(strategy, benchmark)
    if len(s) < 2:
        return float("nan"), float("nan")
    var_b = b.var(ddof=1)
    if var_b == 0:
        return float("nan"), float("nan")
    beta = float(np.cov(s, b, ddof=1)[0, 1] / var_b)
    alpha_daily = s.mean() - beta * b.mean()
    return float(alpha_daily * periods_per_year), beta


def tracking_error(
    strategy: pd.Series, benchmark: pd.Series, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualised std-dev of the return difference (how far we stray from the index)."""
    s, b = align_returns(strategy, benchmark)
    if len(s) < 2:
        return float("nan")
    return float((s - b).std(ddof=1) * math.sqrt(periods_per_year))


def information_ratio(
    strategy: pd.Series, benchmark: pd.Series, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualised active return divided by tracking error (a "Sharpe vs the benchmark")."""
    s, b = align_returns(strategy, benchmark)
    te = tracking_error(s, b, periods_per_year)
    if not te or math.isnan(te):
        return float("nan")
    return float((s - b).mean() * periods_per_year / te)


def benchmark_stats(strategy: pd.Series, benchmark: pd.Series) -> dict[str, float]:
    """All benchmark-relative statistics in one mapping."""
    s, b = align_returns(strategy, benchmark)
    alpha, beta = alpha_beta(s, b)
    corr = float(s.corr(b)) if len(s) > 1 else float("nan")
    return {
        "alpha": alpha,
        "beta": beta,
        "correlation": corr,
        "tracking_error": tracking_error(s, b),
        "information_ratio": information_ratio(s, b),
    }
