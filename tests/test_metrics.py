"""Metric tests against hand-calculated values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from backtester.analytics import (
    alpha_beta,
    annual_turnover,
    annualized_volatility,
    benchmark_stats,
    cagr,
    calmar_ratio,
    compute_metrics,
    downside_deviation,
    drawdown_series,
    exposure_stats,
    format_value,
    information_ratio,
    max_drawdown,
    max_drawdown_duration,
    metrics_table,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    total_return,
    win_rate,
)
from backtester.engine import Backtest
from backtester.strategies import BuyAndHold
from tests.conftest import make_bars, random_walk

R = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])


def test_total_return_hand_calculated() -> None:
    # 1.01 * 0.98 * 1.03 * 0.99 * 1.02 = 1.0294850412
    assert total_return(R) == pytest.approx(0.0294850412)
    assert math.isnan(total_return(pd.Series(dtype=float)))


def test_volatility_and_sharpe_hand_calculated() -> None:
    # mean = 0.006; squared deviations sum to 0.00172; var (ddof=1) = 0.00172 / 4 = 0.00043
    std = math.sqrt(0.00043)
    assert annualized_volatility(R) == pytest.approx(std * math.sqrt(252))
    assert sharpe_ratio(R) == pytest.approx(0.006 / std * math.sqrt(252))  # ~4.593
    assert sharpe_ratio(R) == pytest.approx(4.5933, abs=1e-4)
    # With a 2.52% annual risk-free rate: daily rf = 0.0001 -> excess mean 0.0059, same std.
    assert sharpe_ratio(R, risk_free=0.0252) == pytest.approx(0.0059 / std * math.sqrt(252))
    assert math.isnan(sharpe_ratio(pd.Series([0.01, 0.01, 0.01])))  # zero volatility


def test_sortino_hand_calculated() -> None:
    # Shortfalls below 0: [0, -0.02, 0, -0.01, 0] -> mean square = 0.0005 / 5 = 0.0001
    # downside deviation = sqrt(0.0001) * sqrt(252) = 0.01 * 15.8745
    dd = 0.01 * math.sqrt(252)
    assert downside_deviation(R) == pytest.approx(dd)
    assert sortino_ratio(R) == pytest.approx(0.006 * 252 / dd)  # ~9.525
    assert math.isnan(sortino_ratio(pd.Series([0.01, 0.02])))  # no downside at all


def test_cagr_known_series() -> None:
    # 504 bars (2 years) growing 100 -> 121 => CAGR exactly 10%.
    daily = 1.21 ** (1 / 504) - 1
    r = pd.Series([daily] * 504)
    assert total_return(r) == pytest.approx(0.21)
    assert cagr(r) == pytest.approx(0.10)
    assert cagr(pd.Series([-1.0, 0.1])) == -1.0


def test_max_drawdown_and_duration() -> None:
    eq = pd.Series([100.0, 120.0, 90.0, 100.0, 130.0, 117.0])
    # Worst decline: 120 -> 90 = -25%.
    assert max_drawdown(eq) == pytest.approx(-0.25)
    assert drawdown_series(eq).tolist() == pytest.approx([0, 0, -0.25, -1 / 6, 0, -0.1])
    # Peak at bar 1, recovered at bar 4 => 3 bars. The final (unrecovered) drawdown is 1 bar.
    assert max_drawdown_duration(eq) == 3
    # An unrecovered drawdown counts up to the end.
    assert max_drawdown_duration(pd.Series([100.0, 90.0, 95.0, 99.0])) == 3
    assert max_drawdown_duration(pd.Series(dtype=float)) == 0


def test_calmar() -> None:
    daily = 1.21 ** (1 / 504) - 1
    r = pd.Series([daily] * 504)
    eq = pd.Series([100.0, 120.0, 90.0, 121.0])  # MDD -25%
    assert calmar_ratio(r, eq) == pytest.approx(0.10 / 0.25)
    assert math.isnan(calmar_ratio(r, pd.Series([1.0, 2.0])))  # never drew down


def test_trade_statistics() -> None:
    trades = pd.DataFrame({"pnl": [100.0, -50.0, 200.0, -50.0]})
    assert win_rate(trades) == 0.5
    assert profit_factor(trades) == pytest.approx(300 / 100)
    assert profit_factor(pd.DataFrame({"pnl": [5.0]})) == float("inf")
    assert math.isnan(win_rate(pd.DataFrame(columns=["pnl"])))
    assert math.isnan(profit_factor(pd.DataFrame(columns=["pnl"])))


def test_turnover_and_exposure() -> None:
    fills = pd.DataFrame({"quantity": [500, 500], "price": [100.0, 100.0]})
    equity = pd.Series([100_000.0] * 252)  # exactly one year
    # (50k + 50k) / 2 / 100k / 1 year = 0.5
    assert annual_turnover(fills, equity) == pytest.approx(0.5)
    assert annual_turnover(pd.DataFrame(columns=["quantity", "price"]), equity) == 0.0
    frame = pd.DataFrame({"gross_exposure": [0.0, 50.0, 100.0, 0.0], "equity": [100.0] * 4})
    time_in, avg_gross = exposure_stats(frame)
    assert time_in == 0.5 and avg_gross == pytest.approx(0.375)


def test_alpha_beta_exact_linear_relationship() -> None:
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(0.0005, 0.01, 500))
    s = 0.0002 + 1.5 * b
    alpha, beta = alpha_beta(s, b)
    assert beta == pytest.approx(1.5)
    assert alpha == pytest.approx(0.0002 * 252)
    stats = benchmark_stats(s, b)
    assert stats["correlation"] == pytest.approx(1.0)
    noisy = s + rng.normal(0, 0.002, 500)
    active = noisy - b
    expected_ir = active.mean() * 252 / (active.std(ddof=1) * math.sqrt(252))
    assert information_ratio(noisy, b) == pytest.approx(expected_ir)
    assert (
        alpha_beta(pd.Series([0.1]), pd.Series([0.1]))
        == (pytest.approx(math.nan, nan_ok=True),) * 2
    )


def test_compute_metrics_on_backtest_and_formatting() -> None:
    bars = {"AAA": make_bars(random_walk(300, seed=8))}
    res = Backtest(bars, BuyAndHold(["AAA"])).run()
    m = compute_metrics(res, benchmark=res)
    assert m["beta"] == pytest.approx(1.0)
    assert m["alpha"] == pytest.approx(0.0, abs=1e-12)
    assert m["n_trades"] == 0 and m["time_in_market"] > 0.99
    assert m["total_return"] == pytest.approx(res.equity_curve.iloc[-1] / 100_000 - 1)

    table = metrics_table({"A": m, "B": m})
    assert list(table.columns) == ["A", "B"] and table.loc["sharpe", "A"].count(".") == 1
    assert format_value("cagr", 0.1234) == "12.34%"
    assert format_value("n_trades", 3.0) == "3"
    assert format_value("total_costs", 1234.5) == "$1,234"
    assert format_value("sharpe", float("nan")) == "n/a"
    assert format_value("profit_factor", float("inf")) == "inf"
