"""Matplotlib charts for backtest results.

Design choices:

* The non-interactive ``Agg`` backend is used so charts render in CI, Docker
  and headless servers.
* Colours follow a fixed, colour-blind-validated categorical order (strategy =
  slot 1, benchmark = slot 2, ...), so the same entity always has the same
  colour across every chart. The monthly heatmap uses a *diverging* blue/red
  scale centred on a neutral grey at 0% - polarity, not magnitude.
* Every function returns a ``Figure`` so callers decide whether to save it,
  embed it in HTML, or show it in Streamlit.
"""

from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter

from backtester.analytics.metrics import drawdown_series
from backtester.engine.backtest import BacktestResult

#: Categorical palette in its validated, fixed order (never cycled or re-ranked).
SERIES_COLORS = [
    "#257de0",  # 1 blue    - the strategy
    "#f47230",  # 2 orange  - the benchmark
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
NEUTRAL_MID = "#efefef"
DIVERGING = LinearSegmentedColormap.from_list(
    "neg_pos", ["#b8302f", "#ec4647", "#f6b3b3", NEUTRAL_MID, "#9dc8f7", "#257de0", "#0f4a96"]
)


def _style(ax: plt.Axes) -> None:
    """Recessive axes: light grid, no top/right spines, secondary-ink tick labels."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.title.set_color(TEXT_PRIMARY)


def _label_line_end(ax: plt.Axes, series: pd.Series, text: str, color: str) -> None:
    """Direct label at the right end of a line (identity not carried by colour alone)."""
    ax.annotate(
        text,
        xy=(series.index[-1], series.iloc[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=TEXT_PRIMARY,
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": color, "lw": 1},
    )


def plot_equity(
    result: BacktestResult, benchmark: BacktestResult | None = None, title: str | None = None
) -> Figure:
    """Equity curve (growth of $1) for the strategy vs the benchmark."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    curves = {"Strategy": result.equity_curve / result.initial_capital}
    if benchmark is not None:
        curves[f"Benchmark ({', '.join(benchmark.tickers)})"] = (
            benchmark.equity_curve / benchmark.initial_capital
        )
    for (label, curve), color in zip(curves.items(), SERIES_COLORS, strict=False):
        ax.plot(curve.index, curve.values, color=color, linewidth=2, label=label)
        _label_line_end(ax, curve, f"{curve.iloc[-1]:.2f}x", color)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}x"))
    ax.set_title(title or f"Growth of $1 - {result.strategy}", loc="left", fontsize=11)
    if len(curves) > 1:
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_equity_comparison(
    results: dict[str, BacktestResult], title: str = "Strategy comparison", log: bool = False
) -> Figure:
    """Several equity curves on one axis (growth of $1), colours in fixed slot order.

    ``log=True`` uses a logarithmic y-axis, on which equal *percentage* moves have
    equal heights - the honest scale when one curve compounds far above the rest.
    """
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for (name, res), color in zip(results.items(), SERIES_COLORS, strict=False):
        curve = res.equity_curve / res.initial_capital
        ax.plot(curve.index, curve.values, color=color, linewidth=2, label=name)
        if len(results) <= 4:
            _label_line_end(ax, curve, f"{curve.iloc[-1]:.2f}x", color)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}x"))
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_drawdown(result: BacktestResult, benchmark: BacktestResult | None = None) -> Figure:
    """Underwater chart: percentage below the running equity peak."""
    fig, ax = plt.subplots(figsize=(10, 2.8))
    dd = drawdown_series(result.equity_curve)
    ax.fill_between(dd.index, dd.values, 0, color=SERIES_COLORS[0], alpha=0.25, linewidth=0)
    ax.plot(dd.index, dd.values, color=SERIES_COLORS[0], linewidth=1.5, label="Strategy")
    if benchmark is not None:
        bdd = drawdown_series(benchmark.equity_curve)
        ax.plot(bdd.index, bdd.values, color=SERIES_COLORS[1], linewidth=1.5, label="Benchmark")
        ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Drawdown", loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    return fig


def monthly_returns_table(returns: pd.Series) -> pd.DataFrame:
    """Year x month table of compounded monthly returns (plus a full-year column)."""
    r = returns.dropna()
    monthly = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    table = monthly.unstack(level=1).reindex(columns=range(1, 13))
    table.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]  # fmt: skip
    table["Year"] = (1 + r).groupby(r.index.year).prod() - 1
    table.index.name = "year"
    return table


def plot_monthly_heatmap(returns: pd.Series) -> Figure:
    """Monthly returns heatmap with a diverging scale centred at 0%."""
    table = monthly_returns_table(returns)
    data = table.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(table) + 1.4))
    finite = np.abs(data[np.isfinite(data)])
    limit = max(float(np.nanpercentile(finite, 95)) if finite.size else 0.05, 0.01)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    ax.imshow(np.clip(data, -limit, limit), cmap=DIVERGING, norm=norm, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isfinite(v):
                strong = abs(v) > 0.6 * limit  # white text on saturated cells
                ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=7.5,
                        color="white" if strong else TEXT_PRIMARY)  # fmt: skip
    ax.set_xticks(range(data.shape[1]), table.columns)
    ax.set_yticks(range(data.shape[0]), table.index)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(11.5, color="white", linewidth=3)  # separate the "Year" column
    ax.set_title("Monthly returns", loc="left", fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    return fig


def plot_trades(result: BacktestResult, bars: pd.DataFrame, ticker: str) -> Figure:
    """Price chart of one ticker with buy (^) and sell (v) markers at fill prices."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    start, end = result.equity.index[0], result.equity.index[-1]
    price = bars["close"].loc[start:end]
    ax.plot(price.index, price.values, color=TEXT_SECONDARY, linewidth=1.2, label=f"{ticker} close")
    fills = result.fills[result.fills["ticker"] == ticker]
    buys, sells = fills[fills["side"] == "BUY"], fills[fills["side"] == "SELL"]
    ax.scatter(buys["timestamp"], buys["price"], marker="^", s=64, color=SERIES_COLORS[0],
               edgecolors="white", linewidths=1, zorder=3, label="Buy")  # fmt: skip
    ax.scatter(sells["timestamp"], sells["price"], marker="v", s=64, color=SERIES_COLORS[7],
               edgecolors="white", linewidths=1, zorder=3, label="Sell")  # fmt: skip
    ax.set_title(f"Trades - {ticker}", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9, ncols=3)
    _style(ax)
    fig.tight_layout()
    return fig


def fig_to_base64(fig: Figure, dpi: int = 110) -> str:
    """Encode a figure as a base64 PNG (for self-contained HTML) and close it."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def save_figure(fig: Figure, path, dpi: int = 120) -> None:
    """Save a figure to disk and close it (avoids leaking memory in loops)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
