"""Shared fixtures and helpers. No test in this suite touches the network."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest


def make_bars(
    closes: Sequence[float],
    opens: Sequence[float] | None = None,
    start: str = "2020-01-01",
    volume: float = 1_000_000.0,
) -> pd.DataFrame:
    """Build a small OHLCV frame on business days from explicit prices.

    If ``opens`` is omitted each open equals the previous close (no gaps), which
    makes hand-calculated expectations easy.
    """
    closes = np.asarray(closes, dtype=float)
    if opens is None:
        opens = np.concatenate([[closes[0]], closes[:-1]])
    opens = np.asarray(opens, dtype=float)
    idx = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes) * 1.01,
            "low": np.minimum(opens, closes) * 0.99,
            "close": closes,
            "volume": volume,
        },
        index=idx,
    )


def random_walk(n: int, seed: int = 0, start: float = 100.0, vol: float = 0.01) -> np.ndarray:
    """A reproducible positive random-walk price path."""
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0.0003, vol, n)))


@pytest.fixture
def trending_bars() -> pd.DataFrame:
    """A price path that falls, then rises, then falls (forces SMA crossovers)."""
    down = np.linspace(100, 80, 40)
    up = np.linspace(80, 130, 60)
    down2 = np.linspace(130, 95, 50)
    return make_bars(np.concatenate([down, up, down2]))
