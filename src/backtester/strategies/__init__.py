"""Trading strategies. Every strategy subclasses :class:`Strategy`."""

from backtester.strategies.base import Strategy
from backtester.strategies.buy_and_hold import BuyAndHold
from backtester.strategies.mean_reversion import MeanReversion
from backtester.strategies.ml_strategy import MLDirectionStrategy
from backtester.strategies.momentum import CrossSectionalMomentum
from backtester.strategies.registry import (
    STRATEGIES,
    coerce_params,
    create_strategy,
    get_strategy_class,
    register,
    strategy_defaults,
)
from backtester.strategies.sma_crossover import SMACrossover

__all__ = [
    "STRATEGIES",
    "BuyAndHold",
    "CrossSectionalMomentum",
    "MLDirectionStrategy",
    "MeanReversion",
    "SMACrossover",
    "Strategy",
    "coerce_params",
    "create_strategy",
    "get_strategy_class",
    "register",
    "strategy_defaults",
]
