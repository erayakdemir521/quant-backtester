"""ML strategy tests: past-only features, purged labels, and that it can learn at all."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import Backtest
from backtester.strategies import MLDirectionStrategy
from backtester.strategies.ml_strategy import FEATURE_NAMES, make_features, make_labels
from tests.conftest import make_bars, random_walk

FAST = {"train_window": 100, "retrain_every": 40, "n_estimators": 20, "max_depth": 2}


def test_features_are_past_only() -> None:
    """Features computed on truncated history equal those computed on the full history."""
    rng = np.random.default_rng(0)
    bars = make_bars(random_walk(200, seed=2))
    bars["volume"] = rng.integers(1_000, 5_000, len(bars)).astype(float)
    full = make_features(bars)
    for cut in (80, 120, 199):
        truncated = make_features(bars.iloc[: cut + 1])
        # If any feature used future rows, the value at `cut` would change once
        # later rows are appended.
        pd.testing.assert_series_equal(truncated.iloc[-1], full.iloc[cut], check_names=False)
    assert list(full.columns) == FEATURE_NAMES


def test_labels_look_forward_and_tail_is_unknown() -> None:
    close = pd.Series([10.0, 11.0, 10.5, 12.0, 11.0, 13.0])
    labels = make_labels(close, horizon=2)
    # day0: 10 -> 10.5 up; day1: 11 -> 12 up; day2: 10.5 -> 11 up; day3: 12 -> 13 up
    assert labels.iloc[:4].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert labels.iloc[4:].isna().all()  # outcome not yet known
    assert make_labels(pd.Series([3.0, 2.0, 1.0]), 1).iloc[:2].tolist() == [0.0, 0.0]


def test_training_never_uses_unresolved_labels() -> None:
    bars = make_bars(random_walk(400, seed=5))
    strat = MLDirectionStrategy(["AAA"], horizon=5, **FAST)
    Backtest({"AAA": bars}, strat).run()
    assert len(strat.training_log) >= 5
    idx = bars.index
    for rec in strat.training_log:
        # The newest training label became known on or before the training date.
        assert rec.last_label_date <= rec.trained_at
        # Purge gap: exactly `horizon` bars separate the last sample from its label date.
        assert idx.get_loc(rec.last_label_date) - idx.get_loc(rec.last_sample) == 5
        assert rec.n_samples <= 100


def test_retrains_on_schedule_and_predicts_only_after_training() -> None:
    bars = make_bars(random_walk(400, seed=6))
    strat = MLDirectionStrategy(["AAA"], horizon=3, **FAST)
    Backtest({"AAA": bars}, strat).run()
    fit_dates = [r.trained_at for r in strat.training_log]
    gaps = np.diff([bars.index.get_loc(d) for d in fit_dates])
    assert (gaps == 40).all()
    assert min(d for d, _, _ in strat.predictions) >= fit_dates[0]


def test_model_learns_a_planted_pattern() -> None:
    """Sanity check that the pipeline works: a predictable series must be learnable."""
    rng = np.random.default_rng(1)
    n = 500
    # Strong reversal: today's return is roughly minus yesterday's.
    r = np.empty(n)
    r[0] = 0.01
    for i in range(1, n):
        r[i] = -0.8 * r[i - 1] + rng.normal(0, 0.004)
    close = 100 * np.exp(np.cumsum(r))
    bars = make_bars(close)
    strat = MLDirectionStrategy(
        ["AAA"], horizon=1, threshold=0.5, exit_threshold=0.5, **{**FAST, "retrain_every": 20}
    )
    Backtest({"AAA": bars}, strat).run()
    preds = pd.DataFrame(strat.predictions, columns=["date", "ticker", "p"]).set_index("date")
    actual = make_labels(bars["close"], 1).reindex(preds.index).dropna()
    hit_rate = ((preds.loc[actual.index, "p"] > 0.5) == (actual == 1)).mean()
    assert hit_rate > 0.75


def test_constant_labels_fallback_and_validation() -> None:
    bars = make_bars(np.linspace(100, 200, 300))  # always up: one class only
    strat = MLDirectionStrategy(["AAA"], horizon=1, **FAST)
    res = Backtest({"AAA": bars}, strat).run()
    assert strat.predictions and all(p == 1.0 for _, _, p in strat.predictions)
    assert len(res.fills) == 1  # buys once and holds
    with pytest.raises(ValueError):
        MLDirectionStrategy(["AAA"], threshold=0.4, exit_threshold=0.5)
    with pytest.raises(ValueError):
        MLDirectionStrategy(["AAA"], horizon=0)
