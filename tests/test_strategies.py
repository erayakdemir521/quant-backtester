"""Tests for indicators, the rule-based strategies and the registry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import Backtest
from backtester.portfolio import PercentEquitySizer
from backtester.strategies import (
    BuyAndHold,
    CrossSectionalMomentum,
    MeanReversion,
    SMACrossover,
    coerce_params,
    create_strategy,
    get_strategy_class,
    strategy_defaults,
)
from backtester.strategies.indicators import bollinger_bands, realized_volatility, rsi, sma
from tests.conftest import make_bars, random_walk


# ====================================================================== indicators
def test_sma_and_bollinger_known_values() -> None:
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert sma(s, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    assert np.isnan(sma(s, 3).iloc[1])
    lower, mid, upper = bollinger_bands(s, window=5, num_std=2.0)
    std = np.std([1, 2, 3, 4, 5])  # population std (ddof=0) = sqrt(2)
    assert mid.iloc[-1] == 3.0
    assert upper.iloc[-1] == pytest.approx(3 + 2 * std)
    assert lower.iloc[-1] == pytest.approx(3 - 2 * std)


def test_rsi_extremes_and_hand_calculation() -> None:
    rising = pd.Series(np.arange(1.0, 30.0))
    assert rsi(rising, 14).iloc[-1] == pytest.approx(100.0)
    falling = pd.Series(np.arange(30.0, 1.0, -1))
    assert rsi(falling, 14).iloc[-1] == pytest.approx(0.0)
    assert np.isnan(rsi(pd.Series([5.0] * 20), 14).iloc[-1])  # no movement: undefined
    # Hand calculation with period 2: deltas +1, -1, +2 ; alpha = 1/2.
    s = pd.Series([10.0, 11.0, 10.0, 12.0])
    # The EWM is seeded with the first non-NaN delta (index 1):
    # gains  1, 0, 2 -> 1, 0.5*1 + 0.5*0 = 0.5, 0.5*0.5 + 0.5*2 = 1.25
    # losses 0, 1, 0 -> 0, 0.5,                0.25
    # RS = 1.25 / 0.25 = 5  =>  RSI = 100 - 100 / 6 = 83.33
    assert rsi(s, 2).iloc[-1] == pytest.approx(100 - 100 / 6)


def test_realized_volatility() -> None:
    s = pd.Series(random_walk(30, seed=1))
    expected = s.pct_change().iloc[-10:].std(ddof=1)
    assert realized_volatility(s, 10).iloc[-1] == pytest.approx(expected)


# ====================================================================== SMA crossover
def test_sma_crossover_trades_on_crosses(trending_bars) -> None:
    strat = SMACrossover(["AAA"], fast=5, slow=20)
    res = Backtest({"AAA": trending_bars}, strat).run()

    close = trending_bars["close"]
    state = (sma(close, 5) > sma(close, 20)).astype(int)  # rolling = backward-looking
    first_golden = state[(state == 1) & (state.shift(1) == 0)].index[0]
    first_buy = res.fills[res.fills["side"] == "BUY"].iloc[0]
    assert first_buy["order_timestamp"] == first_golden
    nxt = trending_bars.index[trending_bars.index.get_loc(first_golden) + 1]
    assert first_buy["timestamp"] == nxt
    # The later death cross closes the position, completing one round trip.
    assert len(res.trades) == 1 and res.trades.iloc[0]["direction"] == "LONG"


def test_sma_crossover_short_mode_flips(trending_bars) -> None:
    from backtester.portfolio import RiskConfig, RiskManager

    strat = SMACrossover(["AAA"], fast=5, slow=20, allow_short=True)
    res = Backtest(
        {"AAA": trending_bars}, strat, risk=RiskManager(RiskConfig(allow_short=True))
    ).run()
    assert set(res.trades["direction"]) == {"LONG", "SHORT"}


def test_sma_parameter_validation() -> None:
    with pytest.raises(ValueError):
        SMACrossover(["AAA"], fast=50, slow=20)
    assert SMACrossover.is_valid_params({"fast": 10, "slow": 50})
    assert not SMACrossover.is_valid_params({"fast": 50, "slow": 50})
    assert SMACrossover(["AAA"], fast=5, slow=10).warmup == 10


# ====================================================================== momentum
def _momentum_universe() -> dict[str, pd.DataFrame]:
    n = 300
    t = np.arange(n)
    drifts = {"WIN1": 0.003, "WIN2": 0.002, "MID": 0.0005, "LOSE": -0.002}
    return {k: make_bars(100 * np.exp(d * t)) for k, d in drifts.items()}


def test_momentum_holds_top_n_and_rebalances_monthly() -> None:
    bars = _momentum_universe()
    strat = CrossSectionalMomentum(list(bars), lookback=60, top_n=2, skip=5)
    res = Backtest(bars, strat).run()
    assert set(res.fills["ticker"]) == {"WIN1", "WIN2"}
    # Orders are only generated on the first bar of a month (or the first chance to trade).
    order_dates = pd.DatetimeIndex(res.fills["order_timestamp"].unique())
    month_starts = [d for d in order_dates[1:]]
    for d in month_starts:
        prev = bars["WIN1"].index[bars["WIN1"].index.get_loc(d) - 1]
        assert prev.month != d.month
    # Equal weight: the two holdings are worth roughly the same right after a rebalance.
    assert res.equity["n_positions"].iloc[-1] == 2


def test_momentum_score_formula() -> None:
    from backtester.engine import DataHandler

    bars = _momentum_universe()
    handler = DataHandler(bars)
    for _ in range(100):
        handler.advance()
    strat = CrossSectionalMomentum(list(bars), lookback=20, top_n=1, skip=5)
    scores = strat.scores(handler.view())
    c = bars["WIN1"]["close"]
    # Current bar index 99: score = close[94] / close[74] - 1.
    assert scores["WIN1"] == pytest.approx(c.iloc[94] / c.iloc[74] - 1)
    with pytest.raises(ValueError):
        CrossSectionalMomentum(["A"], lookback=0)


def test_momentum_drops_losers_on_rebalance() -> None:
    # A becomes the loser halfway through; it must be exited.
    n = 260
    t = np.arange(n)
    a = np.where(t < 130, 100 * np.exp(0.004 * t), 100 * np.exp(0.004 * 130 - 0.004 * (t - 130)))
    bars = {"A": make_bars(a), "B": make_bars(100 * np.exp(0.001 * t))}
    res = Backtest(bars, CrossSectionalMomentum(["A", "B"], lookback=40, top_n=1, skip=0)).run()
    exits = res.fills[(res.fills["ticker"] == "A") & (res.fills["side"] == "SELL")]
    assert not exits.empty
    assert res.equity["n_positions"].max() == 1


# ====================================================================== mean reversion
def _dip_and_recover() -> pd.DataFrame:
    flat = 100 + np.sin(np.arange(160) / 3.0)  # gentle oscillation for RSI warm-up
    dip = np.linspace(flat[-1], 80, 8)  # sharp sell-off -> oversold
    recover = np.linspace(80, 102, 15)
    return make_bars(np.concatenate([flat, dip, recover, [102.0] * 5]))


@pytest.mark.parametrize("mode", ["rsi", "bollinger"])
def test_mean_reversion_buys_dip_and_exits_on_recovery(mode: str) -> None:
    bars = _dip_and_recover()
    res = Backtest({"AAA": bars}, MeanReversion(["AAA"], mode=mode, rsi_period=14)).run()
    dip_start, trough = bars.index[160], bars.index[167]
    dip_trades = res.trades[res.trades["entry_date"] > dip_start]
    assert len(dip_trades) == 1
    trade = dip_trades.iloc[0]
    # Entered while the price was falling (signal day + 1 <= trough)...
    assert trade["entry_date"] <= bars.index[168]
    # ...and exited only once the price had turned back up, above the low.
    assert trade["exit_date"] > trough
    assert trade["exit_price"] > bars["close"].min()


def test_mean_reversion_short_side_and_validation() -> None:
    from backtester.portfolio import RiskConfig, RiskManager

    up = np.concatenate([100 + np.sin(np.arange(160) / 3.0), np.linspace(100, 125, 8)])
    bars = make_bars(np.concatenate([up, np.linspace(125, 100, 15)]))
    strat = MeanReversion(["AAA"], allow_short=True)
    res = Backtest({"AAA": bars}, strat, risk=RiskManager(RiskConfig(allow_short=True))).run()
    assert "SHORT" in set(res.trades["direction"])
    with pytest.raises(ValueError):
        MeanReversion(["AAA"], mode="macd")
    with pytest.raises(ValueError):
        MeanReversion(["AAA"], oversold=60, exit_level=50)


# ====================================================================== buy & hold, registry
def test_buy_and_hold_tracks_the_asset() -> None:
    closes = random_walk(100, seed=4)
    bars = make_bars(closes)
    res = Backtest({"AAA": bars}, BuyAndHold(["AAA"]), sizer=PercentEquitySizer(1.0)).run()
    assert len(res.fills) == 1
    shares = res.fills.iloc[0]["quantity"]
    leftover = 100_000 - shares * res.fills.iloc[0]["price"]
    assert res.equity["equity"].iloc[-1] == pytest.approx(shares * closes[-1] + leftover)


def test_registry_lookup_and_param_coercion() -> None:
    assert get_strategy_class("momentum") is CrossSectionalMomentum
    with pytest.raises(KeyError):
        get_strategy_class("nope")
    defaults = strategy_defaults("sma_crossover")
    assert defaults == {"fast": 50, "slow": 200, "allow_short": False}
    coerced = coerce_params(
        "mean_reversion", {"rsi_period": "7", "oversold": "25", "allow_short": "true"}
    )
    assert coerced == {"rsi_period": 7, "oversold": 25.0, "allow_short": True}
    with pytest.raises(KeyError):
        coerce_params("sma_crossover", {"bogus": "1"})
    strat = create_strategy("sma_crossover", ["aapl"], fast="10", slow="30")
    assert (
        strat.tickers == ["AAPL"]
        and strat.describe() == "sma_crossover(fast=10, slow=30, allow_short=False)"
    )
    with pytest.raises(ValueError):
        BuyAndHold([])
