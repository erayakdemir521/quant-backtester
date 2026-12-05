"""Typer command-line interface.

Examples::

    python -m backtester run --strategy sma_crossover --tickers AAPL --start 2015-01-01
    python -m backtester run --strategy mean_reversion --tickers SPY --no-costs
    python -m backtester run --strategy momentum --universe tech --top-n 5
    python -m backtester walkforward --strategy sma_crossover --tickers SPY
    python -m backtester compare --strategies sma_crossover,momentum --universe tech
    python -m backtester download --universe tech

Every command accepts ``--source synthetic`` to run fully offline.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer

from backtester import __version__
from backtester.config import BacktestConfig, CostConfig
from backtester.portfolio.risk import RiskConfig

app = typer.Typer(
    help="Event-driven backtester for US equities.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

# ------------------------------------------------------------------ shared options
Tickers = Annotated[
    str | None, typer.Option("--tickers", "-t", help="Comma-separated tickers, e.g. AAPL,MSFT.")
]
Universe = Annotated[
    str | None, typer.Option("--universe", "-u", help="Named universe: tech, sectors, dow10.")
]
Start = Annotated[str, typer.Option(help="First trading day (YYYY-MM-DD).")]
End = Annotated[str, typer.Option(help="Last trading day (YYYY-MM-DD).")]
Params = Annotated[
    list[str] | None,
    typer.Option("--param", "-p", help="Strategy parameter as key=value (repeatable)."),
]
TopN = Annotated[int | None, typer.Option("--top-n", help="Momentum: number of winners held.")]
Capital = Annotated[float, typer.Option(help="Initial capital in dollars.")]
Sizer = Annotated[str, typer.Option(help="Position sizer: percent | fixed | vol_target.")]
SizerValue = Annotated[
    float, typer.Option(help="Sizer parameter: fraction of equity, dollars, or target vol.")
]
Commission = Annotated[str, typer.Option(help="Commission model: none | per_share | percent.")]
CommissionRate = Annotated[
    float, typer.Option(help="$ per share (per_share) or fraction of notional (percent).")
]
Slippage = Annotated[str, typer.Option(help="Slippage model: none | fixed | volatility.")]
SlippageBps = Annotated[float, typer.Option(help="Fixed slippage in basis points.")]
NoCosts = Annotated[bool, typer.Option("--no-costs", help="Disable commission and slippage.")]
StopLoss = Annotated[float | None, typer.Option(help="Stop-loss as a fraction, e.g. 0.1.")]
MaxPositions = Annotated[int | None, typer.Option(help="Max simultaneous positions.")]
MaxPositionPct = Annotated[
    float | None, typer.Option(help="Max position size, fraction of equity.")
]
AllowShort = Annotated[bool, typer.Option("--allow-short", help="Allow short positions.")]
Benchmark = Annotated[str, typer.Option(help="Benchmark ticker ('none' to skip).")]
Source = Annotated[str, typer.Option(help="Data source: yahoo | synthetic.")]
Output = Annotated[Path, typer.Option(help="Directory for HTML reports.")]
Report = Annotated[bool, typer.Option("--report/--no-report", help="Write an HTML report.")]


# ------------------------------------------------------------------ helpers
def _resolve_tickers(strategy: str, tickers: str | None, universe: str | None) -> list[str]:
    from backtester.data.universes import resolve_universe

    if tickers:
        return [t.strip().upper() for t in tickers.split(",") if t.strip()]
    if universe:
        return resolve_universe(universe)
    if strategy == "momentum":
        return resolve_universe("tech")
    raise typer.BadParameter("pass --tickers or --universe")


def _parse_params(raw: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw or []:
        if "=" not in item:
            raise typer.BadParameter(f"--param must look like key=value, got '{item}'")
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _build_config(
    strategy: str,
    tickers: list[str],
    start: str,
    end: str,
    params: dict[str, str],
    capital: float,
    sizer: str,
    sizer_value: float,
    commission: str,
    commission_rate: float,
    slippage: str,
    slippage_bps: float,
    no_costs: bool,
    stop_loss: float | None,
    max_positions: int | None,
    max_position_pct: float | None,
    allow_short: bool,
    benchmark: str,
    source: str,
) -> BacktestConfig:
    from backtester.strategies.registry import strategy_defaults

    if allow_short and "allow_short" in strategy_defaults(strategy):
        params.setdefault("allow_short", "true")
    if commission == "percent" and commission_rate == 0.005:
        commission_rate = 0.0005  # sensible default: 5 bps of notional
    costs = (
        CostConfig.zero()
        if no_costs
        else CostConfig(
            commission=commission,
            commission_rate=commission_rate,
            slippage=slippage,
            slippage_bps=slippage_bps,
        )
    )
    return BacktestConfig(
        strategy=strategy,
        tickers=tickers,
        start=start,
        end=end,
        params=params,
        initial_capital=capital,
        sizer=sizer,
        sizer_value=sizer_value,
        costs=costs,
        risk=RiskConfig(
            max_position_pct=max_position_pct,
            max_positions=max_positions,
            stop_loss_pct=stop_loss,
            allow_short=allow_short,
        ),
        benchmark=None if benchmark.lower() == "none" else benchmark.upper(),
        source=source,
    )


def _slug(*parts: str) -> str:
    return "_".join(p.replace(",", "-").replace("/", "-") for p in parts if p)


def _ticker_label(tickers: list[str], universe: str | None) -> str:
    if universe:
        return universe
    return "-".join(tickers) if len(tickers) <= 3 else f"{len(tickers)}tickers"


# ------------------------------------------------------------------ commands
@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(__version__)


@app.command("strategies")
def list_strategies() -> None:
    """List available strategies and their default parameters."""
    from backtester.strategies.registry import STRATEGIES, strategy_defaults

    for name in sorted(STRATEGIES):
        defaults = ", ".join(f"{k}={v}" for k, v in strategy_defaults(name).items())
        typer.echo(f"{name:16s} {defaults}")


@app.command()
def run(
    strategy: Annotated[
        str, typer.Option("--strategy", "-s", help="Strategy name.")
    ] = "sma_crossover",
    tickers: Tickers = None,
    universe: Universe = None,
    start: Start = "2015-01-01",
    end: End = "2024-12-31",
    param: Params = None,
    top_n: TopN = None,
    capital: Capital = 100_000.0,
    sizer: Sizer = "percent",
    sizer_value: SizerValue = 0.95,
    commission: Commission = "per_share",
    commission_rate: CommissionRate = 0.005,
    slippage: Slippage = "fixed",
    slippage_bps: SlippageBps = 5.0,
    no_costs: NoCosts = False,
    stop_loss: StopLoss = None,
    max_positions: MaxPositions = None,
    max_position_pct: MaxPositionPct = None,
    allow_short: AllowShort = False,
    benchmark: Benchmark = "SPY",
    source: Source = "yahoo",
    output: Output = Path("reports"),
    report: Report = True,
) -> None:
    """Run one strategy, print its metrics and write an HTML report."""
    from backtester.analytics.summary import compute_metrics, metrics_table
    from backtester.api import run_backtest
    from backtester.reporting.html import build_report_html, write_html

    params = _parse_params(param)
    if top_n is not None:
        params["top_n"] = str(top_n)
    symbols = _resolve_tickers(strategy, tickers, universe)
    cfg = _build_config(
        strategy, symbols, start, end, params, capital, sizer, sizer_value, commission,
        commission_rate, slippage, slippage_bps, no_costs, stop_loss, max_positions,
        max_position_pct, allow_short, benchmark, source,
    )  # fmt: skip
    typer.echo(f"Running {strategy} on {len(symbols)} ticker(s) {start} -> {end} [{source}] ...")
    out = run_backtest(cfg)

    columns = {"strategy": out.metrics}
    if out.benchmark is not None:
        bench = compute_metrics(out.benchmark)
        columns[f"buy&hold {cfg.benchmark}"] = {k: bench.get(k, float("nan")) for k in out.metrics}
    typer.echo(f"\n{out.result.strategy}\n")
    typer.echo(metrics_table(columns).to_string())
    if report:
        name = _slug(strategy, _ticker_label(symbols, universe), start[:4], end[:4]) + ".html"
        path = write_html(build_report_html(out), output / name)
        typer.echo(f"\nReport written to {path}")


@app.command()
def compare(
    strategies: Annotated[
        str, typer.Option("--strategies", help="Comma-separated strategy names.")
    ] = "sma_crossover,momentum,mean_reversion",
    tickers: Tickers = None,
    universe: Universe = None,
    start: Start = "2015-01-01",
    end: End = "2024-12-31",
    capital: Capital = 100_000.0,
    commission: Commission = "per_share",
    commission_rate: CommissionRate = 0.005,
    slippage: Slippage = "fixed",
    slippage_bps: SlippageBps = 5.0,
    no_costs: NoCosts = False,
    benchmark: Benchmark = "SPY",
    source: Source = "yahoo",
    output: Output = Path("reports"),
    report: Report = True,
) -> None:
    """Run several strategies (default parameters) on the same data and compare them."""
    from backtester.analytics.summary import compute_metrics, metrics_table
    from backtester.api import run_backtest, warmup_start
    from backtester.data.loader import load_bars, make_source
    from backtester.reporting.html import build_comparison_html, write_html
    from backtester.strategies.registry import create_strategy

    names = [s.strip() for s in strategies.split(",") if s.strip()]
    symbols = _resolve_tickers(names[0], tickers, universe)
    base = _build_config(
        names[0], symbols, start, end, {}, capital, "percent", 0.95, commission,
        commission_rate, slippage, slippage_bps, no_costs, None, None, None, False,
        benchmark, source,
    )  # fmt: skip
    # Load once (with enough warm-up for the hungriest strategy) and share the bars.
    warmup = max(create_strategy(n, symbols).warmup for n in names)
    needed = symbols + ([base.benchmark] if base.benchmark else [])
    bars = load_bars(needed, warmup_start(start, warmup), end, make_source(source))

    results, metrics = {}, {}
    benchmark_result = None
    for name in names:
        typer.echo(f"Running {name} ...")
        out = run_backtest(replace(base, strategy=name), bars=bars)
        results[name], metrics[name] = out.result, out.metrics
        benchmark_result = out.benchmark
    if benchmark_result is not None:
        label = f"buy&hold {base.benchmark}"
        results[label] = benchmark_result
        bench = compute_metrics(benchmark_result)
        metrics[label] = {k: bench.get(k, float("nan")) for k in metrics[names[0]]}

    typer.echo("\n" + metrics_table(metrics).to_string())
    if report:
        html = build_comparison_html(
            results, metrics, title="Strategy comparison", subtitle=f"{start} -> {end}"
        )
        name = _slug("compare", "-".join(names), _ticker_label(symbols, universe)) + ".html"
        typer.echo(f"\nReport written to {write_html(html, output / name)}")


@app.command()
def download(
    tickers: Tickers = None,
    universe: Universe = None,
    start: Start = "2010-01-01",
    end: End = "2024-12-31",
) -> None:
    """Pre-fetch Yahoo data into the local parquet cache."""
    from backtester.data.loader import load_bars, make_source

    symbols = _resolve_tickers("", tickers, universe)
    bars = load_bars(symbols, start, end, make_source("yahoo"))
    for t, df in bars.items():
        typer.echo(f"{t:6s} {len(df):5d} bars  {df.index[0].date()} -> {df.index[-1].date()}")


@app.command()
def walkforward(
    strategy: Annotated[
        str, typer.Option("--strategy", "-s", help="Strategy name.")
    ] = "sma_crossover",
    tickers: Tickers = None,
    universe: Universe = None,
    start: Start = "2015-01-01",
    end: End = "2024-12-31",
    grid: Annotated[
        list[str] | None,
        typer.Option(
            "--grid",
            "-g",
            help="Search values as key=v1,v2,... (repeatable). Default: built-in grid.",
        ),
    ] = None,
    objective: Annotated[str, typer.Option(help="In-sample objective to maximise.")] = "sharpe",
    train_bars: Annotated[int, typer.Option(help="In-sample window length (bars).")] = 504,
    test_bars: Annotated[int, typer.Option(help="Out-of-sample window length (bars).")] = 126,
    anchored: Annotated[bool, typer.Option("--anchored", help="Expanding train window.")] = False,
    capital: Capital = 100_000.0,
    commission: Commission = "per_share",
    commission_rate: CommissionRate = 0.005,
    slippage: Slippage = "fixed",
    slippage_bps: SlippageBps = 5.0,
    no_costs: NoCosts = False,
    benchmark: Benchmark = "SPY",
    source: Source = "yahoo",
    output: Output = Path("reports"),
    report: Report = True,
) -> None:
    """Walk-forward optimisation: tune in-sample, evaluate out-of-sample, roll forward."""
    from backtester.analytics.summary import compute_metrics, metrics_table
    from backtester.analytics.walkforward import WalkForwardOptimizer, param_combinations
    from backtester.api import warmup_start
    from backtester.data.loader import load_bars, make_source
    from backtester.reporting.html import build_comparison_html, write_html
    from backtester.strategies.registry import create_strategy

    symbols = _resolve_tickers(strategy, tickers, universe)
    search: dict[str, list[str]] | None = None
    if grid:
        search = {}
        for item in grid:
            if "=" not in item:
                raise typer.BadParameter(f"--grid must look like key=v1,v2 got '{item}'")
            key, values = item.split("=", 1)
            search[key.strip()] = [v.strip() for v in values.split(",") if v.strip()]
    cfg = _build_config(
        strategy, symbols, start, end, {}, capital, "percent", 0.95, commission,
        commission_rate, slippage, slippage_bps, no_costs, None, None, None, False,
        benchmark, source,
    )  # fmt: skip

    combos = param_combinations(strategy, search)
    warmup = max(create_strategy(strategy, symbols, **c).warmup for c in combos)
    needed = symbols + ([cfg.benchmark] if cfg.benchmark else [])
    bars = load_bars(needed, warmup_start(start, warmup), end, make_source(source))

    optimizer = WalkForwardOptimizer(cfg, bars, search, objective, train_bars, test_bars, anchored)
    typer.echo(
        f"Walk-forward {strategy}: {len(optimizer.windows)} windows x {len(combos)} parameter sets"
    )
    wf = optimizer.run()

    table = wf.windows_table()
    typer.echo("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    columns = {"walk-forward OOS": wf.metrics}
    results = {"walk-forward OOS": wf.stitched}
    if wf.benchmark is not None:
        bench = compute_metrics(wf.benchmark)
        columns[f"buy&hold {cfg.benchmark}"] = {k: bench.get(k, float("nan")) for k in wf.metrics}
        results[f"buy&hold {cfg.benchmark}"] = wf.benchmark
    typer.echo("\nStitched out-of-sample performance\n")
    typer.echo(metrics_table(columns).to_string())
    if report:
        html = build_comparison_html(
            results,
            columns,
            title=f"Walk-forward: {strategy}",
            subtitle=(
                f"{', '.join(symbols)} | objective={objective} | train={train_bars} bars, "
                f"test={test_bars} bars{' (anchored)' if anchored else ''}"
            ),
            extra_html=table.to_html(index=False, border=0, float_format=lambda v: f"{v:.2f}"),
            extra_title="Windows (parameters chosen in-sample, scored out-of-sample)",
        )
        name = _slug("walkforward", strategy, _ticker_label(symbols, universe)) + ".html"
        typer.echo(f"\nReport written to {write_html(html, output / name)}")
