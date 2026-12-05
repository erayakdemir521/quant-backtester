"""Reporting: matplotlib charts and self-contained HTML reports."""

from backtester.reporting.charts import (
    fig_to_base64,
    monthly_returns_table,
    plot_drawdown,
    plot_equity,
    plot_equity_comparison,
    plot_monthly_heatmap,
    plot_trades,
    save_figure,
)

__all__ = [
    "fig_to_base64",
    "monthly_returns_table",
    "plot_drawdown",
    "plot_equity",
    "plot_equity_comparison",
    "plot_monthly_heatmap",
    "plot_trades",
    "save_figure",
]
