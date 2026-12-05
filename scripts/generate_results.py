"""Reproduce the README results: every strategy vs SPY, 2015-2024, with and without costs.

Usage (downloads ~10 years of daily data from Yahoo on first run, then uses the cache)::

    python scripts/generate_results.py            # real data
    python scripts/generate_results.py --source synthetic

Outputs:
    docs/RESULTS.md          - markdown tables (also pasted into the README)
    docs/images/*.png        - charts used in the README
    reports/*.html           - full HTML reports for each run
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from backtester.analytics.summary import compute_metrics, format_value
from backtester.analytics.walkforward import WalkForwardOptimizer
from backtester.api import RunOutput, run_backtest, warmup_start
from backtester.config import BacktestConfig, CostConfig
from backtester.data.loader import load_bars, make_source
from backtester.data.universes import resolve_universe
from backtester.reporting import charts
from backtester.reporting.html import build_report_html, write_html

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
START, END = "2015-01-01", "2024-12-31"

#: (label, strategy, tickers, params)
RUNS = [
    ("SMA crossover 50/200 (SPY)", "sma_crossover", ["SPY"], {"fast": 50, "slow": 200}),
    ("Momentum top-5 (tech universe)", "momentum", resolve_universe("tech"), {"top_n": 5}),
    ("Mean reversion RSI(14) (SPY)", "mean_reversion", ["SPY"], {}),
    ("ML gradient boosting (SPY)", "ml_gbm", ["SPY"], {}),
]
COLUMNS = ["cagr", "volatility", "sharpe", "max_drawdown", "n_trades", "turnover", "alpha", "beta"]
HEADERS = ["CAGR", "Vol", "Sharpe", "Max DD", "Trades", "Turnover", "Alpha", "Beta"]


def markdown_table(rows: dict[str, dict[str, float]]) -> str:
    """Render ``label -> metrics`` as a GitHub markdown table."""
    lines = ["| Strategy | " + " | ".join(HEADERS) + " |", "|---" * (len(HEADERS) + 1) + "|"]
    for label, m in rows.items():
        cells = [format_value(c, m.get(c, float("nan"))) for c in COLUMNS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="yahoo", choices=["yahoo", "synthetic"])
    args = parser.parse_args()
    IMAGES.mkdir(parents=True, exist_ok=True)

    # Load everything once: all tickers, with enough warm-up for the ML model (~2.5 years).
    tickers = sorted({t for _, _, ts, _ in RUNS for t in ts} | {"SPY"})
    bars = load_bars(tickers, warmup_start(START, 600), END, make_source(args.source))

    with_costs: dict[str, dict[str, float]] = {}
    no_costs: dict[str, dict[str, float]] = {}
    outputs: dict[str, RunOutput] = {}
    for label, strategy, symbols, params in RUNS:
        print(f"running {label} ...")
        cfg = BacktestConfig(strategy, symbols, START, END, params=params, source=args.source)
        out = run_backtest(cfg, bars=bars)
        outputs[label] = out
        with_costs[label] = out.metrics
        no_costs[label] = run_backtest(replace(cfg, costs=CostConfig.zero()), bars=bars).metrics
        write_html(build_report_html(out), ROOT / "reports" / f"{strategy}.html")

    bench = next(iter(outputs.values())).benchmark
    assert bench is not None
    bench_metrics = compute_metrics(bench, bench)
    with_costs["Buy & hold SPY (benchmark)"] = bench_metrics
    no_costs["Buy & hold SPY (benchmark)"] = bench_metrics

    print("running walk-forward SMA crossover on SPY ...")
    wf_cfg = BacktestConfig("sma_crossover", ["SPY"], START, END, source=args.source)
    wf = WalkForwardOptimizer(wf_cfg, bars, train_bars=504, test_bars=126).run()
    first_oos = wf.oos_returns.index[0]

    # ---------------------------------------------------------------- charts
    sma = outputs[RUNS[0][0]]
    title = "SMA crossover 50/200 on SPY vs buy & hold"
    charts.save_figure(charts.plot_equity(sma.result, bench, title), IMAGES / "equity_sma_spy.png")
    charts.save_figure(charts.plot_drawdown(sma.result, bench), IMAGES / "drawdown_sma_spy.png")
    mom = outputs[RUNS[1][0]]
    charts.save_figure(
        charts.plot_monthly_heatmap(mom.result.returns), IMAGES / "heatmap_momentum.png"
    )
    charts.save_figure(
        charts.plot_trades(sma.result, bars["SPY"], "SPY"), IMAGES / "trades_sma_spy.png"
    )
    comparison = {label.split(" (")[0]: o.result for label, o in outputs.items()}
    comparison["Buy & hold SPY"] = bench
    title = "All strategies vs SPY, 2015-2024, with costs (log scale)"
    charts.save_figure(
        charts.plot_equity_comparison(comparison, title, log=True), IMAGES / "comparison.png"
    )

    # ---------------------------------------------------------------- markdown
    wf_table = wf.windows_table()
    wf_rows = {
        "SMA crossover, walk-forward OOS": wf.metrics,
        "SMA crossover 50/200, same period": compute_metrics(
            _slice_result(sma, first_oos), bench_returns(bench, first_oos)
        ),
        "Buy & hold SPY, same period": compute_metrics(
            _slice_result_bench(bench, first_oos), bench_returns(bench, first_oos)
        ),
    }
    md = [
        "# Results",
        "",
        f"Generated by `scripts/generate_results.py` (source: {args.source}). "
        f"Period {START} to {END}, $100,000 initial capital, orders filled at the next open.",
        "",
        "## With transaction costs ($0.005/share, $1 minimum, 5 bps slippage)",
        "",
        markdown_table(with_costs),
        "",
        "## Without transaction costs",
        "",
        markdown_table(no_costs),
        "",
        f"## Walk-forward SMA crossover on SPY (out-of-sample from {first_oos.date()})",
        "",
        "Parameters re-optimised every 6 months on the previous 2 years (Sharpe objective, "
        "grid fast in {10, 20, 50} x slow in {50, 100, 200}).",
        "",
        markdown_table(wf_rows),
        "",
        "### Per-window parameters",
        "",
        frame_to_markdown(wf_table),
        "",
    ]
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def bench_returns(bench, start: pd.Timestamp) -> pd.Series:
    """Benchmark returns from ``start`` onward."""
    return bench.returns.loc[start:]


def _slice_result(out: RunOutput, start: pd.Timestamp):
    return _slice_result_bench(out.result, start)


def _slice_result_bench(result, start: pd.Timestamp):
    """A copy of ``result`` restricted to dates >= ``start`` (equity rebased)."""
    eq = result.equity.loc[start:].copy()
    scale = result.initial_capital / eq["equity"].iloc[0]
    for col in ("cash", "positions_value", "gross_exposure", "equity"):
        eq[col] = eq[col] * scale
    fills = result.fills[result.fills["timestamp"] >= start]
    trades = result.trades[result.trades["entry_date"] >= start]
    return replace(result, equity=eq, fills=fills, trades=trades)


def frame_to_markdown(df: pd.DataFrame) -> str:
    """Minimal DataFrame -> GitHub markdown table (floats to 2 decimals, no extra deps)."""

    def fmt(v: object) -> str:
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|---" * len(df.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
