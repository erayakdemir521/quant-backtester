"""Self-contained HTML reports rendered with Jinja2.

"Self-contained" means charts are embedded as base64 PNGs and CSS is inline,
so the report is a single file you can email, attach to a PR or open offline.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from backtester import __version__
from backtester.analytics.summary import compute_metrics, format_value, metrics_table
from backtester.api import RunOutput
from backtester.engine.backtest import BacktestResult
from backtester.reporting import charts

_env = Environment(
    loader=PackageLoader("backtester", "reporting/templates"),
    autoescape=select_autoescape(["html", "j2"]),
)

MAX_TRADES_SHOWN = 200


def _trades_html(trades: pd.DataFrame) -> str:
    if trades.empty:
        return ""
    t = trades.tail(MAX_TRADES_SHOWN).copy()
    t["entry_date"] = pd.to_datetime(t["entry_date"]).dt.date
    t["exit_date"] = pd.to_datetime(t["exit_date"]).dt.date
    for col in ("entry_price", "exit_price"):
        t[col] = t[col].map("{:,.2f}".format)
    t["pnl"] = t["pnl"].map("{:,.0f}".format)
    t["return_pct"] = t["return_pct"].map("{:.2%}".format)
    t["commission"] = t["commission"].map("{:,.2f}".format)
    return t.to_html(index=False, border=0, escape=True)


def _kpis(metrics: dict[str, float], bench: dict[str, float] | None) -> list[dict[str, str]]:
    def sub(name: str) -> str:
        return f"Benchmark {format_value(name, bench[name])}" if bench else ""

    return [
        {"label": "CAGR", "value": format_value("cagr", metrics["cagr"]), "sub": sub("cagr")},
        {
            "label": "Sharpe",
            "value": format_value("sharpe", metrics["sharpe"]),
            "sub": sub("sharpe"),
        },
        {
            "label": "Max drawdown",
            "value": format_value("max_drawdown", metrics["max_drawdown"]),
            "sub": sub("max_drawdown"),
        },
        {
            "label": "Total return",
            "value": format_value("total_return", metrics["total_return"]),
            "sub": sub("total_return"),
        },
        {"label": "Trades", "value": format_value("n_trades", metrics["n_trades"]), "sub": ""},
    ]


def _render(**context: Any) -> str:
    context.setdefault("version", __version__)
    context.setdefault("generated", datetime.now().strftime("%Y-%m-%d %H:%M"))
    return _env.get_template("report.html.j2").render(**context)


def build_report_html(run: RunOutput) -> str:
    """Render the full single-strategy report (KPIs, metrics, charts, trades, settings)."""
    res, bench = run.result, run.benchmark
    bench_metrics = compute_metrics(bench) if bench is not None else None
    columns = {"Strategy": run.metrics}
    if bench_metrics is not None:
        columns[f"Buy & hold {', '.join(bench.tickers)}"] = {
            k: bench_metrics.get(k, float("nan")) for k in run.metrics
        }
    figs = [
        ("Equity", charts.plot_equity(res, bench)),
        ("Drawdown", charts.plot_drawdown(res, bench)),
        ("Monthly returns", charts.plot_monthly_heatmap(res.returns)),
    ]
    # Trade markers for up to three traded tickers (more would be noise).
    traded = list(dict.fromkeys(res.fills["ticker"])) if not res.fills.empty else []
    for ticker in traded[:3]:
        figs.append((f"Trades {ticker}", charts.plot_trades(res, run.bars[ticker], ticker)))

    cfg = run.config
    settings = {
        "strategy": res.strategy,
        "tickers": ", ".join(res.tickers),
        "period": f"{res.equity.index[0].date()} -> {res.equity.index[-1].date()}",
        "initial capital": f"${res.initial_capital:,.0f}",
        "sizer": res.meta.get("sizer"),
        "commission": res.meta.get("commission"),
        "slippage": res.meta.get("slippage"),
        "risk": res.meta.get("risk"),
        "data source": cfg.source,
        "rejected orders / signals": f"{res.rejected_orders} / {res.rejected_signals}",
    }
    return _render(
        title=f"Backtest report: {cfg.strategy}",
        subtitle=f"{', '.join(res.tickers)} | {settings['period']}",
        kpis=_kpis(run.metrics, bench_metrics),
        metrics_html=metrics_table(columns).to_html(border=0),
        charts=[{"title": t, "data": charts.fig_to_base64(f)} for t, f in figs],
        trades_html=_trades_html(res.trades),
        n_trades=len(res.trades),
        trades_shown=MAX_TRADES_SHOWN,
        settings=settings,
    )


def build_comparison_html(
    results: dict[str, BacktestResult],
    metrics: dict[str, dict[str, float]],
    title: str = "Strategy comparison",
    subtitle: str = "",
    extra_html: str = "",
    extra_title: str = "",
) -> str:
    """Render a multi-strategy report: one metrics column and one equity line per strategy."""
    figs = [("Equity", charts.plot_equity_comparison(results, title))]
    return _render(
        title=title,
        subtitle=subtitle,
        kpis=[],
        metrics_html=metrics_table(metrics).to_html(border=0),
        charts=[{"title": t, "data": charts.fig_to_base64(f)} for t, f in figs],
        extra_html=extra_html,
        extra_title=extra_title,
        trades_html="",
        n_trades=0,
        trades_shown=0,
        settings={},
    )


def write_html(html: str, path: Path | str) -> Path:
    """Write ``html`` to ``path`` (creating parent folders) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
