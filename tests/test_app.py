"""Headless test of the Streamlit dashboard using Streamlit's AppTest (synthetic data)."""

from __future__ import annotations

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_dashboard_runs_a_backtest() -> None:
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("Run backtest" in i.value for i in at.info)  # idle state prompt

    at.sidebar.radio[0].set_value("synthetic")
    at.sidebar.text_input[0].set_value("AAA,BBB")
    at.sidebar.button[0].click()
    at.run()

    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    labels = [m.label for m in at.metric]
    assert {"CAGR", "Sharpe", "Max drawdown"} <= set(labels)
    assert at.session_state["run"].result.tickers == ["AAA", "BBB"]


def test_dashboard_autorun_from_query_params() -> None:
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.query_params["strategy"] = "mean_reversion"
    at.query_params["source"] = "synthetic"
    at.query_params["autorun"] = "1"
    at.run()
    assert not at.exception and not at.error
    assert at.session_state["run"].config.strategy == "mean_reversion"
