"""Performance analytics: metrics, benchmark statistics and walk-forward analysis."""

from backtester.analytics.benchmark import (
    alpha_beta,
    benchmark_stats,
    information_ratio,
    tracking_error,
)
from backtester.analytics.metrics import (
    annual_turnover,
    annualized_volatility,
    cagr,
    calmar_ratio,
    downside_deviation,
    drawdown_series,
    exposure_stats,
    max_drawdown,
    max_drawdown_duration,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    summarize,
    total_return,
    win_rate,
)
from backtester.analytics.summary import compute_metrics, format_value, metrics_table

__all__ = [
    "alpha_beta",
    "annual_turnover",
    "annualized_volatility",
    "benchmark_stats",
    "cagr",
    "calmar_ratio",
    "compute_metrics",
    "downside_deviation",
    "drawdown_series",
    "exposure_stats",
    "format_value",
    "information_ratio",
    "max_drawdown",
    "max_drawdown_duration",
    "metrics_table",
    "profit_factor",
    "sharpe_ratio",
    "sortino_ratio",
    "summarize",
    "total_return",
    "tracking_error",
    "win_rate",
]
