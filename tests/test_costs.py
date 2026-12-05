"""Unit tests for commission and slippage models."""

from __future__ import annotations

import math

import pytest

from backtester.engine import Side
from backtester.execution import (
    FixedBpsSlippage,
    NoCommission,
    NoSlippage,
    PercentageCommission,
    PerShareCommission,
    VolatilitySlippage,
)


def test_commission_models() -> None:
    assert NoCommission().compute(100, 50.0) == 0.0
    per_share = PerShareCommission(per_share=0.005, minimum=1.0)
    assert per_share.compute(100, 50.0) == 1.0  # minimum applies (0.50 < 1.00)
    assert per_share.compute(1_000, 50.0) == pytest.approx(5.0)
    assert per_share.compute(0, 50.0) == 0.0
    assert PercentageCommission(0.001).compute(-100, 50.0) == pytest.approx(5.0)


def test_slippage_moves_price_against_trader() -> None:
    fixed = FixedBpsSlippage(bps=10)
    assert fixed.fill_price(Side.BUY, 100.0, 0.02) == pytest.approx(100.10)
    assert fixed.fill_price(Side.SELL, 100.0, 0.02) == pytest.approx(99.90)
    assert NoSlippage().fill_price(Side.BUY, 100.0, 0.02) == 100.0


def test_volatility_slippage_scales_with_vol_and_has_floor() -> None:
    model = VolatilitySlippage(k=0.1, min_bps=1.0)
    assert model.slippage_fraction(0.02) == pytest.approx(0.002)  # 10% of a 2% daily move
    assert model.slippage_fraction(0.0001) == pytest.approx(0.0001)  # floored at 1 bp
    assert model.slippage_fraction(math.nan) == pytest.approx(0.0001)
    assert model.fill_price(Side.BUY, 100.0, 0.03) == pytest.approx(100.30)
