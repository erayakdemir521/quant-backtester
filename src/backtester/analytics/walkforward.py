"""Walk-forward optimisation: the honest way to tune strategy parameters.

The problem it solves - **overfitting**:
    If you try 100 parameter combinations on 10 years of data and report the
    best one, you have mostly measured luck. The "best" parameters are tuned
    to noise that will not repeat.

The procedure::

    |---- train (in-sample) ----|-- test (out-of-sample) --|
                  |---- train ----------------|-- test --|
                                |---- train ----------------|-- test --|

    1. Optimise parameters on the training window only.
    2. Run the winning parameters on the *following* test window, which the
       optimiser never saw.
    3. Roll both windows forward by the test length and repeat.
    4. Stitch all test-window returns together: that curve is an honest
       estimate of how the *procedure* (not one lucky parameter set) performs.

Leakage controls built in:
    * Training backtests receive bars sliced to end at the training window's
      last date - the future does not exist for them.
    * Test windows start strictly after their training window ends and test
      windows never overlap each other.
    * Earlier bars *are* given to test runs, but only as indicator warm-up
      history (the past is legitimately known).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from backtester.analytics.benchmark import benchmark_stats
from backtester.analytics.metrics import summarize
from backtester.api import run_benchmark, run_strategy, warmup_start
from backtester.config import BacktestConfig
from backtester.engine.backtest import BacktestResult
from backtester.strategies.registry import coerce_params, get_strategy_class

OBJECTIVES = ("sharpe", "sortino", "cagr", "calmar", "total_return")


@dataclass(frozen=True)
class WalkForwardWindow:
    """One train/test split (all dates inclusive)."""

    index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass
class WindowResult:
    """Outcome of one walk-forward step."""

    window: WalkForwardWindow
    best_params: dict[str, Any]
    in_sample_score: float
    oos_result: BacktestResult
    oos_metrics: dict[str, float]
    n_candidates: int


@dataclass
class WalkForwardResult:
    """All windows plus the stitched out-of-sample performance."""

    strategy: str
    objective: str
    windows: list[WindowResult]
    oos_returns: pd.Series
    oos_equity: pd.Series
    metrics: dict[str, float]
    benchmark: BacktestResult | None = None
    initial_capital: float = 100_000.0
    stitched: BacktestResult | None = field(default=None, repr=False)

    def windows_table(self) -> pd.DataFrame:
        """One row per window: periods, chosen parameters, in- and out-of-sample scores."""
        rows = []
        for w in self.windows:
            rows.append(
                {
                    "window": w.window.index,
                    "train": f"{w.window.train_start.date()} -> {w.window.train_end.date()}",
                    "test": f"{w.window.test_start.date()} -> {w.window.test_end.date()}",
                    "best_params": ", ".join(f"{k}={v}" for k, v in w.best_params.items()),
                    f"is_{self.objective}": w.in_sample_score,
                    f"oos_{self.objective}": w.oos_metrics.get(self.objective, float("nan")),
                    "oos_return": w.oos_metrics["total_return"],
                }
            )
        return pd.DataFrame(rows)


def generate_windows(
    dates: pd.DatetimeIndex,
    train_bars: int,
    test_bars: int,
    anchored: bool = False,
) -> list[WalkForwardWindow]:
    """Split a trading calendar into rolling (or anchored) train/test windows.

    Args:
        dates: Trading days available for the analysis.
        train_bars: Length of each training window in bars.
        test_bars: Length of each test window; also the roll-forward step.
        anchored: If True, every training window starts at the first date
            (an expanding window) instead of rolling.

    Returns:
        Windows in chronological order. The last test window may be shorter.
    """
    if train_bars <= 0 or test_bars <= 0:
        raise ValueError("train_bars and test_bars must be positive")
    windows: list[WalkForwardWindow] = []
    test_start_idx = train_bars
    while test_start_idx < len(dates):
        train_start_idx = 0 if anchored else test_start_idx - train_bars
        test_end_idx = min(test_start_idx + test_bars, len(dates)) - 1
        windows.append(
            WalkForwardWindow(
                index=len(windows),
                train_start=dates[train_start_idx],
                train_end=dates[test_start_idx - 1],
                test_start=dates[test_start_idx],
                test_end=dates[test_end_idx],
            )
        )
        test_start_idx += test_bars
    if not windows:
        raise ValueError(
            f"Not enough data: {len(dates)} bars < train_bars ({train_bars}) + 1 test bar"
        )
    return windows


def param_combinations(strategy: str, grid: dict[str, list[Any]] | None = None) -> list[dict]:
    """All valid parameter combinations of ``grid`` (default: the strategy's own grid)."""
    cls = get_strategy_class(strategy)
    grid = grid if grid is not None else cls.param_grid
    if not grid:
        return [{}]
    keys = list(grid)
    combos = [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]
    return [c for c in combos if cls.is_valid_params(c)]


def _slice(bars: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Bars in ``[start, end]``: everything after ``end`` is removed (no future data)."""
    return {t: df.loc[start:end] for t, df in bars.items() if not df.loc[start:end].empty}


def _score(metrics: dict[str, float], objective: str) -> float:
    value = metrics.get(objective, float("nan"))
    return -math.inf if value is None or math.isnan(value) else value


class WalkForwardOptimizer:
    """Grid-search parameters in-sample, evaluate out-of-sample, roll forward.

    Args:
        config: Base configuration (strategy, tickers, costs, sizing, risk...).
            ``config.start``/``config.end`` bound the whole analysis.
        bars: Pre-loaded bars including warm-up history before ``config.start``
            and the benchmark ticker if one is configured.
        param_grid: Search space; defaults to the strategy's ``param_grid``.
        objective: Metric maximised in-sample (see :data:`OBJECTIVES`).
        train_bars / test_bars: Window lengths in trading days
            (defaults: 2 years in-sample, 6 months out-of-sample).
        anchored: Expanding instead of rolling training windows.
    """

    def __init__(
        self,
        config: BacktestConfig,
        bars: dict[str, pd.DataFrame],
        param_grid: dict[str, list[Any]] | None = None,
        objective: str = "sharpe",
        train_bars: int = 504,
        test_bars: int = 126,
        anchored: bool = False,
    ) -> None:
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        self.config = config
        self.bars = bars
        self.objective = objective
        self.combos = param_combinations(config.strategy, param_grid)
        self.train_bars, self.test_bars, self.anchored = train_bars, test_bars, anchored
        tickers = [t for t in config.tickers if t in bars]
        if not tickers:
            raise ValueError("none of the strategy tickers are in `bars`")
        self.tickers = tickers
        calendar = pd.DatetimeIndex(sorted(set().union(*(bars[t].index for t in tickers))))
        self.calendar = calendar[(calendar >= config.start) & (calendar <= config.end)]
        self.windows = generate_windows(self.calendar, train_bars, test_bars, anchored)
        #: Every backtest run as (phase, window index, params, first date, last date seen).
        self.audit: list[tuple[str, int, dict, pd.Timestamp, pd.Timestamp]] = []

    def _backtest(
        self, params: dict, start: pd.Timestamp, end: pd.Timestamp, phase: str, idx: int
    ) -> BacktestResult:
        strategy = get_strategy_class(self.config.strategy)(
            self.tickers, **coerce_params(self.config.strategy, params)
        )
        data = _slice(self.bars, warmup_start(start, strategy.warmup), end)
        last_seen = max(df.index[-1] for df in data.values())
        self.audit.append((phase, idx, dict(params), start, last_seen))
        cfg = replace(self.config, start=str(start.date()), end=str(end.date()))
        return run_strategy(strategy, data, cfg, trade_start=start)

    def run(self) -> WalkForwardResult:
        """Execute every window and stitch the out-of-sample results."""
        results: list[WindowResult] = []
        for w in self.windows:
            best_params, best_score = self.combos[0], -math.inf
            for params in self.combos:
                res = self._backtest(params, w.train_start, w.train_end, "train", w.index)
                score = _score(summarize(res.returns, res.equity_curve), self.objective)
                if score > best_score:
                    best_params, best_score = params, score
            oos = self._backtest(best_params, w.test_start, w.test_end, "test", w.index)
            oos_metrics = summarize(
                oos.returns, oos.equity_curve, oos.trades, oos.fills, oos.equity
            )
            results.append(
                WindowResult(w, best_params, best_score, oos, oos_metrics, len(self.combos))
            )
        return self._stitch(results)

    def _stitch(self, results: list[WindowResult]) -> WalkForwardResult:
        capital = self.config.initial_capital
        # Each test window starts flat with fresh capital; chaining their daily
        # returns compounds them into one continuous out-of-sample track record.
        oos_returns = pd.concat([r.oos_result.returns for r in results])
        oos_equity = capital * (1.0 + oos_returns).cumprod()
        exposure_ratio = pd.concat(
            [r.oos_result.equity["gross_exposure"] / r.oos_result.equity_curve for r in results]
        )
        frame = pd.DataFrame(
            {
                "cash": np.nan,
                "positions_value": np.nan,
                "gross_exposure": exposure_ratio * oos_equity,
                "equity": oos_equity,
                "n_positions": pd.concat([r.oos_result.equity["n_positions"] for r in results]),
            }
        )
        trades = pd.concat([r.oos_result.trades for r in results], ignore_index=True)
        fills = pd.concat([r.oos_result.fills for r in results], ignore_index=True)
        stitched = BacktestResult(
            equity=frame,
            fills=fills,
            trades=trades,
            strategy=f"{self.config.strategy} (walk-forward OOS)",
            tickers=self.tickers,
            initial_capital=capital,
        )
        metrics = summarize(oos_returns, oos_equity, trades, fills, frame)

        benchmark = None
        bench = self.config.benchmark
        if bench and bench in self.bars:
            first, last = results[0].window.test_start, results[-1].window.test_end
            bench_bars = self.bars[bench].loc[:last]
            cfg = replace(self.config, start=str(first.date()), end=str(last.date()))
            benchmark = run_benchmark(bench_bars, bench, cfg)
            metrics.update(benchmark_stats(oos_returns, benchmark.returns))

        return WalkForwardResult(
            strategy=self.config.strategy,
            objective=self.objective,
            windows=results,
            oos_returns=oos_returns,
            oos_equity=oos_equity,
            metrics=metrics,
            benchmark=benchmark,
            initial_capital=capital,
            stitched=stitched,
        )
