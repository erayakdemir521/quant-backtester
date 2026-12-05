"""Smoke test: the package imports and exposes a version string."""

import backtester


def test_version_is_defined() -> None:
    assert isinstance(backtester.__version__, str)
    assert backtester.__version__.count(".") == 2
