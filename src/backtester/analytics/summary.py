"""Glue between :class:`BacktestResult` objects and the metric functions."""

from __future__ import annotations

import math

import pandas as pd

from backtester.analytics.benchmark import benchmark_stats
from backtester.analytics.metrics import summarize
from backtester.engine.backtest import BacktestResult

#: How each metric should be displayed: ("pct" | "ratio" | "int").
METRIC_FORMATS: dict[str, str] = {
    "total_return": "pct",
    "cagr": "pct",
    "volatility": "pct",
    "sharpe": "ratio",
    "sortino": "ratio",
    "max_drawdown": "pct",
    "max_dd_duration_days": "int",
    "calmar": "ratio",
    "n_trades": "int",
    "win_rate": "pct",
    "profit_factor": "ratio",
    "turnover": "ratio",
    "time_in_market": "pct",
    "avg_gross_exposure": "pct",
    "alpha": "pct",
    "beta": "ratio",
    "correlation": "ratio",
    "tracking_error": "pct",
    "information_ratio": "ratio",
    "total_costs": "money",
}


def compute_metrics(
    result: BacktestResult,
    benchmark: BacktestResult | pd.Series | None = None,
    risk_free: float = 0.0,
) -> dict[str, float]:
    """Full metric set for a backtest, optionally relative to a benchmark.

    Args:
        result: The strategy's backtest result.
        benchmark: Benchmark result (e.g. SPY buy-and-hold run through the
            same engine) or a Series of benchmark daily returns.
        risk_free: Annual risk-free rate for Sharpe/Sortino.
    """
    metrics = summarize(
        result.returns,
        result.equity_curve,
        trades=result.trades,
        fills=result.fills,
        equity_frame=result.equity,
        risk_free=risk_free,
    )
    fills = result.fills
    metrics["total_costs"] = (
        float(fills["commission"].sum() + fills["slippage"].sum()) if not fills.empty else 0.0
    )
    if benchmark is not None:
        bench_ret = benchmark.returns if isinstance(benchmark, BacktestResult) else benchmark
        metrics.update(benchmark_stats(result.returns, bench_ret))
    return metrics


def format_value(name: str, value: float) -> str:
    """Render a metric for humans according to :data:`METRIC_FORMATS`."""
    if value is None or math.isnan(value):
        return "n/a"
    kind = METRIC_FORMATS.get(name, "ratio")
    if kind == "pct":
        return f"{value:.2%}"
    if kind == "int":
        return f"{round(value):,}"
    if kind == "money":
        return f"${value:,.0f}"
    return "inf" if value == float("inf") else f"{value:.2f}"


def metrics_table(
    metrics_by_name: dict[str, dict[str, float]], formatted: bool = True
) -> pd.DataFrame:
    """Side-by-side table: one column per strategy, one row per metric."""
    table = pd.DataFrame(metrics_by_name)
    if not formatted:
        return table
    return pd.DataFrame(
        {col: [format_value(m, v) for m, v in table[col].items()] for col in table.columns},
        index=table.index,
    )
