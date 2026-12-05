"""High-level API: turn a :class:`BacktestConfig` into results.

This is the single entry point used by the CLI, the Streamlit app and the
walk-forward optimiser. Keeping the "wiring" in one place means every
front-end runs backtests in exactly the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from backtester.analytics.summary import compute_metrics
from backtester.config import BacktestConfig, CostConfig
from backtester.data.base import DataSource
from backtester.data.loader import load_bars, make_source
from backtester.engine.backtest import Backtest, BacktestResult
from backtester.execution.costs import (
    CommissionModel,
    FixedBpsSlippage,
    NoCommission,
    NoSlippage,
    PercentageCommission,
    PerShareCommission,
    SlippageModel,
    VolatilitySlippage,
)
from backtester.portfolio.risk import RiskManager
from backtester.portfolio.sizing import (
    FixedDollarSizer,
    PercentEquitySizer,
    PositionSizer,
    VolatilityTargetSizer,
)
from backtester.strategies.base import Strategy
from backtester.strategies.buy_and_hold import BuyAndHold
from backtester.strategies.registry import create_strategy


@dataclass
class RunOutput:
    """A strategy result, its benchmark result, the metrics and the raw bars."""

    config: BacktestConfig
    result: BacktestResult
    benchmark: BacktestResult | None
    metrics: dict[str, float]
    bars: dict[str, pd.DataFrame]


# ------------------------------------------------------------------ builders
def build_costs(costs: CostConfig) -> tuple[CommissionModel, SlippageModel]:
    """Instantiate commission and slippage models from a :class:`CostConfig`."""
    commission: CommissionModel
    if costs.commission == "per_share":
        commission = PerShareCommission(costs.commission_rate, costs.commission_min)
    elif costs.commission == "percent":
        commission = PercentageCommission(costs.commission_rate)
    else:
        commission = NoCommission()

    slippage: SlippageModel
    if costs.slippage == "fixed":
        slippage = FixedBpsSlippage(costs.slippage_bps)
    elif costs.slippage == "volatility":
        slippage = VolatilitySlippage(costs.slippage_k)
    else:
        slippage = NoSlippage()
    return commission, slippage


def build_sizer(kind: str, value: float) -> PositionSizer:
    """Instantiate a position sizer by name."""
    if kind == "fixed":
        return FixedDollarSizer(value)
    if kind == "vol_target":
        return VolatilityTargetSizer(target_vol=value)
    return PercentEquitySizer(value)


def warmup_start(start: str | pd.Timestamp, warmup_bars: int) -> pd.Timestamp:
    """Calendar date early enough to provide ``warmup_bars`` trading days before ``start``.

    There are ~252 trading days in ~365 calendar days, plus holidays; we add a
    safety margin so indicators are always fully formed on the first day.
    """
    calendar_days = int(warmup_bars * 365 / 252) + 20
    return pd.Timestamp(start) - pd.Timedelta(days=calendar_days)


# ------------------------------------------------------------------ running
def run_strategy(
    strategy: Strategy,
    bars: dict[str, pd.DataFrame],
    config: BacktestConfig,
    trade_start: str | pd.Timestamp | None = None,
) -> BacktestResult:
    """Run an already-constructed strategy on pre-loaded bars using ``config``'s settings."""
    commission, slippage = build_costs(config.costs)
    tickers = [t for t in strategy.tickers if t in bars]
    universe = {t: bars[t] for t in tickers}
    end = pd.Timestamp(config.end)
    universe = {t: df.loc[:end] for t, df in universe.items()}
    return Backtest(
        universe,
        strategy,
        initial_capital=config.initial_capital,
        sizer=build_sizer(config.sizer, config.sizer_value),
        risk=RiskManager(config.risk),
        commission=commission,
        slippage=slippage,
        trade_start=trade_start or config.start,
    ).run()


def run_benchmark(bars: pd.DataFrame, ticker: str, config: BacktestConfig) -> BacktestResult:
    """Buy-and-hold the benchmark through the same engine (same fills, same costs)."""
    bench_cfg = replace(config, sizer="percent", sizer_value=1.0)
    return run_strategy(BuyAndHold([ticker]), {ticker: bars}, bench_cfg)


def run_backtest(
    config: BacktestConfig,
    source: DataSource | None = None,
    bars: dict[str, pd.DataFrame] | None = None,
) -> RunOutput:
    """Load data, run the strategy and the benchmark, and compute metrics.

    Args:
        config: What to run.
        source: Data source override (defaults to ``config.source``).
        bars: Pre-loaded bars (skips loading; must include warm-up history
            and the benchmark ticker if one is configured).
    """
    strategy = create_strategy(config.strategy, config.tickers, **config.params)
    if bars is None:
        source = source or make_source(config.source)
        needed = list(strategy.tickers)
        if config.benchmark:
            needed.append(config.benchmark.upper())
        bars = load_bars(needed, warmup_start(config.start, strategy.warmup), config.end, source)
    missing = [t for t in strategy.tickers if t not in bars]
    if len(missing) == len(strategy.tickers):
        raise ValueError(f"No data for any strategy ticker: {missing}")

    result = run_strategy(strategy, bars, config)
    benchmark = None
    if config.benchmark and config.benchmark.upper() in bars:
        ticker = config.benchmark.upper()
        benchmark = run_benchmark(bars[ticker], ticker, config)
    metrics = compute_metrics(result, benchmark)
    return RunOutput(config, result, benchmark, metrics, bars)
