"""Strategy registry: look up strategy classes by name (used by the CLI and the app)."""

from __future__ import annotations

import inspect
from typing import Any

from backtester.strategies.base import Strategy
from backtester.strategies.buy_and_hold import BuyAndHold
from backtester.strategies.mean_reversion import MeanReversion
from backtester.strategies.ml_strategy import MLDirectionStrategy
from backtester.strategies.momentum import CrossSectionalMomentum
from backtester.strategies.sma_crossover import SMACrossover

STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls
    for cls in (
        SMACrossover,
        CrossSectionalMomentum,
        MeanReversion,
        MLDirectionStrategy,
        BuyAndHold,
    )
}


def register(cls: type[Strategy]) -> type[Strategy]:
    """Add a strategy class to the registry (usable as a decorator)."""
    STRATEGIES[cls.name] = cls
    return cls


def get_strategy_class(name: str) -> type[Strategy]:
    """Return the class registered under ``name``."""
    try:
        return STRATEGIES[name]
    except KeyError as exc:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGIES)}") from exc


def strategy_defaults(name: str) -> dict[str, Any]:
    """Constructor parameters (except ``tickers``) and their default values."""
    sig = inspect.signature(get_strategy_class(name).__init__)
    return {
        p.name: p.default
        for p in sig.parameters.values()
        if p.name not in {"self", "tickers"} and p.default is not inspect.Parameter.empty
    }


def coerce_params(name: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Convert string parameters (e.g. from the CLI) to the types of their defaults.

    ``{"fast": "20"}`` becomes ``{"fast": 20}`` because the default of ``fast`` is an int.
    """
    defaults = strategy_defaults(name)
    out: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in defaults:
            raise KeyError(f"'{name}' has no parameter '{key}'. Valid: {sorted(defaults)}")
        default = defaults[key]
        if isinstance(value, str):
            if isinstance(default, bool):
                value = value.lower() in {"1", "true", "yes", "y"}
            elif isinstance(default, int):
                value = int(value)
            elif isinstance(default, float):
                value = float(value)
        out[key] = value
    return out


def create_strategy(name: str, tickers: list[str], **params: Any) -> Strategy:
    """Instantiate a registered strategy with type-coerced parameters."""
    return get_strategy_class(name)(tickers, **coerce_params(name, params))
