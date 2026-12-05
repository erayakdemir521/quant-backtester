"""Tests for config, the high-level API, reporting and the CLI (offline, synthetic data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from backtester.api import build_costs, build_sizer, run_backtest, warmup_start
from backtester.cli import app
from backtester.config import BacktestConfig, CostConfig
from backtester.execution import (
    FixedBpsSlippage,
    NoCommission,
    NoSlippage,
    PercentageCommission,
    PerShareCommission,
    VolatilitySlippage,
)
from backtester.portfolio import FixedDollarSizer, PercentEquitySizer, VolatilityTargetSizer
from backtester.reporting import monthly_returns_table
from backtester.reporting.html import build_report_html

runner = CliRunner()


# ====================================================================== config & api
def test_config_validation() -> None:
    with pytest.raises(ValueError):
        BacktestConfig("sma_crossover", [])
    with pytest.raises(ValueError):
        BacktestConfig("sma_crossover", ["A"], start="2020-01-01", end="2019-01-01")
    with pytest.raises(ValueError):
        BacktestConfig("sma_crossover", ["A"], sizer="kelly")
    with pytest.raises(ValueError):
        BacktestConfig("sma_crossover", ["A"], initial_capital=0)
    with pytest.raises(ValueError):
        CostConfig(commission="free")
    with pytest.raises(ValueError):
        CostConfig(slippage="huge")


def test_builders() -> None:
    assert build_costs(CostConfig.zero()) == (NoCommission(), NoSlippage())
    c, s = build_costs(CostConfig("per_share", 0.01, 2.0, "fixed", 3.0))
    assert c == PerShareCommission(0.01, 2.0) and s == FixedBpsSlippage(3.0)
    c, s = build_costs(CostConfig("percent", 0.001, slippage="volatility", slippage_k=0.2))
    assert c == PercentageCommission(0.001) and s == VolatilitySlippage(0.2)
    assert build_sizer("fixed", 5_000) == FixedDollarSizer(5_000)
    assert build_sizer("vol_target", 0.1) == VolatilityTargetSizer(target_vol=0.1)
    assert build_sizer("percent", 0.5) == PercentEquitySizer(0.5)
    # 252 bars of warm-up needs about a calendar year (plus margin).
    assert (pd.Timestamp("2020-01-01") - warmup_start("2020-01-01", 252)).days == 385


def test_run_backtest_with_benchmark_and_warmup() -> None:
    cfg = BacktestConfig(
        "sma_crossover",
        ["AAA"],
        "2018-01-01",
        "2019-12-31",
        params={"fast": "10", "slow": "50"},
        source="synthetic",
    )
    out = run_backtest(cfg)
    # Trading (and the equity curve) starts at `start`, although history was loaded earlier.
    assert out.result.equity.index[0] >= pd.Timestamp("2018-01-01")
    assert out.bars["AAA"].index[0] < pd.Timestamp("2018-01-01")
    assert out.benchmark is not None and "beta" in out.metrics
    assert out.result.strategy == "sma_crossover(fast=10, slow=50, allow_short=False)"


def test_costs_make_results_worse() -> None:
    base = BacktestConfig(
        "mean_reversion", ["AAA"], "2016-01-01", "2019-12-31", benchmark=None, source="synthetic"
    )
    from dataclasses import replace

    with_costs = run_backtest(replace(base, costs=CostConfig("per_share", 0.01, 1.0, "fixed", 20)))
    no_costs = run_backtest(replace(base, costs=CostConfig.zero()))
    assert with_costs.metrics["total_costs"] > 0 and no_costs.metrics["total_costs"] == 0
    assert with_costs.metrics["total_return"] < no_costs.metrics["total_return"]


# ====================================================================== reporting
def test_monthly_returns_table_compounds() -> None:
    idx = pd.bdate_range("2020-01-01", "2020-02-28")
    r = pd.Series(0.01, index=idx)
    table = monthly_returns_table(r)
    jan_days = (idx.month == 1).sum()
    assert table.loc[2020, "Jan"] == pytest.approx(1.01**jan_days - 1)
    assert np.isnan(table.loc[2020, "Mar"])
    assert table.loc[2020, "Year"] == pytest.approx(1.01 ** len(idx) - 1)


def test_html_report_is_self_contained() -> None:
    cfg = BacktestConfig(
        "sma_crossover",
        ["AAA"],
        "2018-01-01",
        "2019-12-31",
        params={"fast": 10, "slow": 30},
        source="synthetic",
    )
    html = build_report_html(run_backtest(cfg))
    assert html.startswith("<!DOCTYPE html>")
    assert html.count("data:image/png;base64,") >= 3  # equity, drawdown, heatmap (+ trades)
    assert "Performance metrics" in html and "Trade log" in html
    assert "http://" not in html and "https://" not in html  # no external assets


# ====================================================================== CLI
def test_cli_run_writes_report(tmp_path) -> None:
    result = runner.invoke(
        app,
        [
            "run", "--strategy", "momentum", "--universe", "tech", "--top-n", "3",
            "--start", "2019-01-01", "--end", "2020-12-31", "--source", "synthetic",
            "--output", str(tmp_path), "--stop-loss", "0.2", "--max-positions", "3",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "sharpe" in result.output and "buy&hold SPY" in result.output
    reports = list(tmp_path.glob("*.html"))
    assert len(reports) == 1 and reports[0].name == "momentum_tech_2019_2020.html"


def test_cli_run_params_short_and_no_report(tmp_path) -> None:
    result = runner.invoke(
        app,
        [
            "run", "-s", "sma_crossover", "-t", "AAA", "-p", "fast=5", "-p", "slow=20",
            "--start", "2019-01-01", "--end", "2019-12-31", "--source", "synthetic",
            "--allow-short", "--no-costs", "--benchmark", "none", "--no-report",
            "--commission", "percent", "--sizer", "fixed", "--sizer-value", "20000",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "allow_short=True" in result.output and "buy&hold" not in result.output


def test_cli_compare(tmp_path) -> None:
    result = runner.invoke(
        app,
        [
            "compare", "--strategies", "sma_crossover,mean_reversion", "--tickers", "AAA,BBB",
            "--start", "2019-01-01", "--end", "2020-12-31", "--source", "synthetic",
            "--output", str(tmp_path),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "mean_reversion" in result.output and "buy&hold SPY" in result.output
    assert len(list(tmp_path.glob("compare_*.html"))) == 1


def test_cli_misc_commands_and_errors() -> None:
    assert runner.invoke(app, ["version"]).exit_code == 0
    listing = runner.invoke(app, ["strategies"])
    assert "momentum" in listing.output and "sma_crossover" in listing.output
    bad = runner.invoke(app, ["run", "-s", "sma_crossover", "--source", "synthetic"])
    assert bad.exit_code != 0  # neither --tickers nor --universe
    bad_param = runner.invoke(
        app, ["run", "-t", "AAA", "-p", "fast", "--source", "synthetic", "--no-report"]
    )
    assert bad_param.exit_code != 0
