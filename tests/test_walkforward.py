"""Walk-forward tests: windows never leak test data into training."""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from backtester.analytics.walkforward import (
    WalkForwardOptimizer,
    generate_windows,
    param_combinations,
)
from backtester.config import BacktestConfig, CostConfig
from backtester.data import SyntheticDataSource, load_bars


def test_windows_never_overlap_their_training_data() -> None:
    dates = pd.bdate_range("2015-01-01", periods=1000)
    windows = generate_windows(dates, train_bars=250, test_bars=100)
    assert len(windows) == 8  # (1000 - 250) / 100 = 7.5 -> 8 (last one partial)
    for w in windows:
        # The out-of-sample window starts strictly after training ends...
        assert w.test_start > w.train_end
        assert dates.get_loc(w.test_start) == dates.get_loc(w.train_end) + 1
        # ...and training covers exactly train_bars days.
        assert dates.get_loc(w.train_end) - dates.get_loc(w.train_start) + 1 == 250
    for prev, nxt in itertools.pairwise(windows):
        # Test windows are contiguous and never overlap each other.
        assert nxt.test_start > prev.test_end
        assert dates.get_loc(nxt.test_start) == dates.get_loc(prev.test_end) + 1
    assert windows[-1].test_end == dates[-1]


def test_anchored_windows_expand_from_first_date() -> None:
    dates = pd.bdate_range("2015-01-01", periods=600)
    windows = generate_windows(dates, 200, 100, anchored=True)
    assert all(w.train_start == dates[0] for w in windows)
    assert all(w.test_start > w.train_end for w in windows)


def test_window_validation() -> None:
    dates = pd.bdate_range("2015-01-01", periods=100)
    with pytest.raises(ValueError):
        generate_windows(dates, 0, 10)
    with pytest.raises(ValueError, match="Not enough data"):
        generate_windows(dates, 100, 10)


def test_param_combinations_prunes_invalid() -> None:
    combos = param_combinations("sma_crossover", {"fast": [10, 50], "slow": [20, 50]})
    assert combos == [{"fast": 10, "slow": 20}, {"fast": 10, "slow": 50}]
    assert param_combinations("buy_and_hold") == [{}]


@pytest.fixture(scope="module")
def wf_run():
    cfg = BacktestConfig(
        "sma_crossover",
        ["AAA"],
        start="2016-01-01",
        end="2018-12-31",
        costs=CostConfig.zero(),
        benchmark="SPY",
        source="synthetic",
    )
    bars = load_bars(["AAA", "SPY"], "2015-01-01", "2018-12-31", SyntheticDataSource())
    opt = WalkForwardOptimizer(
        cfg, bars, {"fast": [5, 10], "slow": [20, 40]}, "sharpe", train_bars=252, test_bars=63
    )
    return opt, opt.run()


def test_training_runs_never_see_test_period_data(wf_run) -> None:
    opt, _ = wf_run
    windows = {w.index: w for w in opt.windows}
    train_runs = [a for a in opt.audit if a[0] == "train"]
    test_runs = [a for a in opt.audit if a[0] == "test"]
    assert len(train_runs) == len(opt.windows) * 4 and len(test_runs) == len(opt.windows)
    for _, idx, _, start, last_seen in train_runs:
        # The latest bar available to an in-sample backtest is the training end.
        assert last_seen <= windows[idx].train_end < windows[idx].test_start
        assert start == windows[idx].train_start
    for _, idx, _, start, last_seen in test_runs:
        assert start == windows[idx].test_start and last_seen <= windows[idx].test_end


def test_stitched_oos_results(wf_run) -> None:
    opt, wf = wf_run
    oos = wf.oos_returns
    assert oos.index.is_monotonic_increasing and not oos.index.duplicated().any()
    assert oos.index[0] == opt.windows[0].test_start
    assert oos.index[-1] == opt.windows[-1].test_end
    # Nothing from the first training window appears in the out-of-sample record.
    assert (oos.index > opt.windows[0].train_end).all()
    assert wf.oos_equity.iloc[-1] == pytest.approx(100_000 * (1 + oos).prod())
    assert wf.metrics["total_return"] == pytest.approx((1 + oos).prod() - 1)
    assert "beta" in wf.metrics and wf.benchmark is not None

    table = wf.windows_table()
    assert len(table) == len(opt.windows)
    assert set(table.columns) >= {"train", "test", "best_params", "is_sharpe", "oos_sharpe"}
    for w in wf.windows:
        assert w.best_params in opt.combos


def test_optimizer_validation() -> None:
    cfg = BacktestConfig("sma_crossover", ["AAA"], "2016-01-01", "2017-12-31", source="synthetic")
    bars = load_bars(["AAA"], "2015-01-01", "2017-12-31", SyntheticDataSource())
    with pytest.raises(ValueError, match="objective"):
        WalkForwardOptimizer(cfg, bars, objective="luck")
    with pytest.raises(ValueError, match="tickers"):
        WalkForwardOptimizer(cfg, {"ZZZ": bars["AAA"]})
