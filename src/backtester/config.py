"""Typed configuration objects.

Dataclasses were chosen over YAML files: they are typed, autocompleted by the
IDE, validated at construction time and need no extra parsing layer. The CLI
and the Streamlit app both build a :class:`BacktestConfig` and hand it to
:func:`backtester.api.run_backtest`, so there is exactly one code path that
turns settings into a backtest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from backtester.portfolio.risk import RiskConfig

COMMISSION_KINDS = ("none", "per_share", "percent")
SLIPPAGE_KINDS = ("none", "fixed", "volatility")
SIZER_KINDS = ("percent", "fixed", "vol_target")


@dataclass(frozen=True)
class CostConfig:
    """Transaction-cost settings.

    Attributes:
        commission: ``"none"``, ``"per_share"`` or ``"percent"``.
        commission_rate: $/share for ``per_share`` (e.g. 0.005) or a fraction
            of notional for ``percent`` (e.g. 0.0005 = 5 bps).
        commission_min: Minimum commission per order (``per_share`` only).
        slippage: ``"none"``, ``"fixed"`` or ``"volatility"``.
        slippage_bps: Basis points for ``fixed`` slippage.
        slippage_k: Fraction of daily volatility for ``volatility`` slippage.
    """

    commission: str = "per_share"
    commission_rate: float = 0.005
    commission_min: float = 1.0
    slippage: str = "fixed"
    slippage_bps: float = 5.0
    slippage_k: float = 0.1

    def __post_init__(self) -> None:
        if self.commission not in COMMISSION_KINDS:
            raise ValueError(f"commission must be one of {COMMISSION_KINDS}")
        if self.slippage not in SLIPPAGE_KINDS:
            raise ValueError(f"slippage must be one of {SLIPPAGE_KINDS}")

    @classmethod
    def zero(cls) -> CostConfig:
        """A frictionless world - useful to show how much costs matter."""
        return cls(commission="none", slippage="none")


@dataclass(frozen=True)
class BacktestConfig:
    """Everything needed to reproduce one backtest run.

    Attributes:
        strategy: Registry name (see ``backtester.strategies.STRATEGIES``).
        tickers: Universe to trade.
        start / end: Trading window (``YYYY-MM-DD``). Extra history before
            ``start`` is loaded automatically for indicator warm-up.
        params: Strategy parameters (strings are coerced to the right type).
        initial_capital: Starting cash.
        sizer: ``"percent"`` (of equity), ``"fixed"`` (dollars) or ``"vol_target"``.
        sizer_value: The percent (0.95), the dollar amount, or the target vol.
        costs: Commission and slippage settings.
        risk: Risk rules.
        benchmark: Ticker run as buy-and-hold for comparison (``None`` = skip).
        source: ``"yahoo"`` or ``"synthetic"``.
    """

    strategy: str
    tickers: list[str]
    start: str = "2015-01-01"
    end: str = "2024-12-31"
    params: dict[str, Any] = field(default_factory=dict)
    initial_capital: float = 100_000.0
    sizer: str = "percent"
    sizer_value: float = 0.95
    costs: CostConfig = field(default_factory=CostConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    benchmark: str | None = "SPY"
    source: str = "yahoo"

    def __post_init__(self) -> None:
        if not self.tickers:
            raise ValueError("at least one ticker is required")
        if self.sizer not in SIZER_KINDS:
            raise ValueError(f"sizer must be one of {SIZER_KINDS}")
        if pd.Timestamp(self.start) >= pd.Timestamp(self.end):
            raise ValueError("start must be before end")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
