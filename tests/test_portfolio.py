"""Portfolio tests: accounting invariants, costs, trade log, sizing and risk rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import Backtest, DataHandler, Direction, FillEvent, Side, SignalEvent
from backtester.execution import FixedBpsSlippage, PercentageCommission, PerShareCommission
from backtester.portfolio import (
    FixedDollarSizer,
    PercentEquitySizer,
    Portfolio,
    Position,
    RiskConfig,
    RiskManager,
    VolatilityTargetSizer,
)
from tests.conftest import make_bars, random_walk
from tests.helpers import RandomStrategy, ScriptedStrategy

TS = pd.Timestamp("2020-01-02")


def _fill(qty: int, price: float, commission: float = 0.0, ts=TS) -> FillEvent:
    side = Side.BUY if qty > 0 else Side.SELL
    return FillEvent(ts, "AAA", side, abs(qty), price, commission, 0.0, ts, 0)


# ====================================================================== invariants
@pytest.mark.parametrize("allow_short", [False, True])
def test_cash_plus_positions_equals_equity_at_every_bar(allow_short: bool) -> None:
    """Rebuild the books independently from the fill log and compare every bar."""
    tickers = ["AAA", "BBB", "CCC"]
    bars = {t: make_bars(random_walk(250, seed=i, vol=0.02)) for i, t in enumerate(tickers)}
    bt = Backtest(
        bars,
        RandomStrategy(tickers, seed=7, allow_short=allow_short),
        initial_capital=50_000,
        sizer=PercentEquitySizer(0.3),
        risk=RiskManager(RiskConfig(allow_short=allow_short)),
        commission=PerShareCommission(0.01, 1.0),
        slippage=FixedBpsSlippage(10),
    )
    res = bt.run()
    assert len(res.fills) > 20  # the fuzzer actually traded

    fills = res.fills
    signed = np.where(fills["side"] == "BUY", 1, -1) * fills["quantity"]
    cash_flow = -(signed * fills["price"]) - fills["commission"]
    cash = (
        50_000
        + cash_flow.groupby(fills["timestamp"]).sum().reindex(res.equity.index).fillna(0).cumsum()
    )
    pos = (
        pd.DataFrame({"t": fills["timestamp"], "tk": fills["ticker"], "q": signed})
        .pivot_table(index="t", columns="tk", values="q", aggfunc="sum")
        .reindex(res.equity.index)
        .fillna(0)
        .cumsum()
    )
    closes = pd.DataFrame({t: b["close"] for t, b in bars.items()}).reindex(res.equity.index)
    mv = (pos * closes[pos.columns]).sum(axis=1)

    np.testing.assert_allclose(res.equity["cash"], cash, rtol=1e-9)
    np.testing.assert_allclose(res.equity["positions_value"], mv, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(res.equity["equity"], cash + mv, rtol=1e-9)
    if not allow_short:
        assert (res.equity["cash"] >= -1e-6).all()  # long-only never borrows


def test_round_trip_costs_reduce_equity_exactly() -> None:
    bars = make_bars([100.0] * 8)  # flat prices: any equity change is pure cost
    script = {1: [("AAA", Direction.LONG, 1.0)], 4: [("AAA", Direction.EXIT, 1.0)]}
    res = Backtest(
        {"AAA": bars},
        ScriptedStrategy(["AAA"], script),
        sizer=FixedDollarSizer(10_000),
        commission=PerShareCommission(per_share=0.01, minimum=1.0),
        slippage=FixedBpsSlippage(bps=10),
    ).run()
    # 100 shares; buy at 100.10 and sell at 99.90; $1 commission each side.
    expected_cost = 100 * 0.10 + 100 * 0.10 + 2 * 1.0
    assert res.equity["equity"].iloc[-1] == pytest.approx(100_000 - expected_cost)
    trade = res.trades.iloc[0]
    assert trade["pnl"] == pytest.approx(-expected_cost)
    assert trade["commission"] == pytest.approx(2.0)
    assert res.fills["slippage"].sum() == pytest.approx(20.0)


def test_percentage_commission_reduces_cash() -> None:
    bars = make_bars([50.0] * 5)
    res = Backtest(
        {"AAA": bars},
        ScriptedStrategy(["AAA"], {0: [("AAA", Direction.LONG, 1.0)]}),
        sizer=FixedDollarSizer(5_000),
        commission=PercentageCommission(0.001),
    ).run()
    assert res.equity["equity"].iloc[-1] == pytest.approx(100_000 - 5.0)


# ====================================================================== positions & trades
def test_position_average_price_partial_close_and_trade_log() -> None:
    pos = Position("AAA")
    assert pos.apply(_fill(10, 100.0, 1.0)) == []
    assert pos.apply(_fill(10, 110.0, 1.0)) == []
    assert pos.avg_price == pytest.approx(105.0)
    assert pos.apply(_fill(-5, 120.0, 1.0)) == []  # partial close
    assert pos.quantity == 15 and pos.avg_price == pytest.approx(105.0)
    (trade,) = pos.apply(_fill(-15, 100.0, 1.0))
    gross = 5 * (120 - 105) + 15 * (100 - 105)
    assert trade.pnl == pytest.approx(gross - 4.0)
    assert trade.quantity == 20 and trade.direction == "LONG"
    assert trade.exit_price == pytest.approx((5 * 120 + 15 * 100) / 20)
    assert pos.quantity == 0 and pos.entry_date is None


def test_position_flip_splits_into_two_trades() -> None:
    pos = Position("AAA")
    pos.apply(_fill(10, 100.0))
    (trade,) = pos.apply(_fill(-15, 90.0, commission=3.0))
    assert trade.pnl == pytest.approx(10 * -10 - 2.0)  # 2/3 of the commission
    assert pos.quantity == -5 and pos.avg_price == 90.0
    (short_trade,) = pos.apply(_fill(5, 80.0))
    assert short_trade.direction == "SHORT"
    assert short_trade.pnl == pytest.approx(5 * 10 - 1.0)


def test_short_selling_profit_accounting() -> None:
    bars = make_bars([100.0, 100.0, 100.0, 90.0, 90.0, 90.0])
    script = {0: [("AAA", Direction.SHORT, 1.0)], 3: [("AAA", Direction.EXIT, 1.0)]}
    res = Backtest(
        {"AAA": bars},
        ScriptedStrategy(["AAA"], script),
        sizer=FixedDollarSizer(10_000),
        risk=RiskManager(RiskConfig(allow_short=True)),
    ).run()
    # Short 100 @ 100, cover @ 90 (opens equal previous closes) => +$1,000.
    assert res.equity["equity"].iloc[-1] == pytest.approx(101_000)
    assert res.equity["positions_value"].iloc[2] == pytest.approx(-10_000)


def test_signal_flip_long_to_short_emits_close_then_open() -> None:
    handler = DataHandler({"AAA": make_bars([100.0] * 5)})
    handler.advance()
    pf = Portfolio(
        handler, sizer=FixedDollarSizer(1_000), risk=RiskManager(RiskConfig(allow_short=True))
    )
    pf.on_fill(_fill(10, 100.0))
    pf.update_market(handler.current_date)
    orders = pf.on_signal(SignalEvent(TS, "AAA", Direction.SHORT))
    assert [(o.side, o.quantity, o.opening) for o in orders] == [
        (Side.SELL, 10, False),
        (Side.SELL, 10, True),
    ]


def test_buy_orders_are_scaled_to_available_cash_and_sells_go_first() -> None:
    a, b = make_bars([100.0] * 6), make_bars([50.0] * 6)
    script = {
        0: [("AAA", Direction.LONG, 1.0)],
        2: [("BBB", Direction.LONG, 1.0), ("AAA", Direction.EXIT, 1.0)],
    }
    res = Backtest(
        {"AAA": a, "BBB": b},
        ScriptedStrategy(["AAA", "BBB"], script),
        initial_capital=10_000,
        sizer=PercentEquitySizer(1.5),  # asks for more than the cash available
    ).run()
    first = res.fills.iloc[0]
    assert first["quantity"] == 100  # capped at $10,000 / $100
    later = res.fills[res.fills["timestamp"] == a.index[3]]
    assert list(later["side"]) == ["SELL", "BUY"]  # sell AAA first, then fund BBB
    assert later.iloc[1]["quantity"] == 200


def test_unaffordable_order_is_rejected() -> None:
    bars = make_bars([500.0] * 4)
    bt = Backtest(
        {"AAA": bars},
        ScriptedStrategy(["AAA"], {0: [("AAA", Direction.LONG, 1.0)]}),
        initial_capital=600,
        sizer=FixedDollarSizer(600),
        commission=PerShareCommission(per_share=0.0, minimum=200.0),
    )
    res = bt.run()
    assert res.fills.empty and res.rejected_orders == 1


# ====================================================================== risk rules
def test_max_positions_and_shorting_rules() -> None:
    bars = {t: make_bars([10.0] * 5) for t in ["A", "B", "C"]}
    script = {
        0: [("A", Direction.LONG, 1.0), ("B", Direction.LONG, 1.0), ("C", Direction.SHORT, 1.0)]
    }
    bt = Backtest(
        bars,
        ScriptedStrategy(list(bars), script),
        sizer=FixedDollarSizer(100),
        risk=RiskManager(RiskConfig(max_positions=1)),
    )
    res = bt.run()
    assert set(res.fills["ticker"]) == {"A"}
    reasons = {r[2] for r in bt.portfolio.risk.rejections}
    assert reasons == {"max positions reached", "shorting disabled"}


def test_max_position_pct_caps_size() -> None:
    bars = make_bars([100.0] * 4)
    res = Backtest(
        {"AAA": bars},
        ScriptedStrategy(["AAA"], {0: [("AAA", Direction.LONG, 1.0)]}),
        sizer=PercentEquitySizer(1.0),
        risk=RiskManager(RiskConfig(max_position_pct=0.25)),
    ).run()
    assert res.fills.iloc[0]["quantity"] == 250


def test_stop_loss_exits_next_open_and_blocks_reentry() -> None:
    closes = [100, 100, 100, 95, 85, 84, 84, 84, 84, 84, 84, 84]
    bars = make_bars(closes)
    # Strategy keeps asking to go long every bar (a stubbornly bullish signal).
    script = {i: [("AAA", Direction.LONG, 1.0)] for i in range(len(closes))}
    bt = Backtest(
        {"AAA": bars},
        ScriptedStrategy(["AAA"], script),
        sizer=FixedDollarSizer(1_000),
        risk=RiskManager(RiskConfig(stop_loss_pct=0.10, stop_cooldown_bars=3)),
    )
    res = bt.run()
    stops = res.fills[res.fills["reason"] == "stop_loss"]
    assert len(stops) == 1
    # Close at bar 4 (85) breaches -10% from entry 100 -> exit at bar 5 open.
    assert stops.iloc[0]["timestamp"] == bars.index[5]
    reentry = res.fills[(res.fills["side"] == "BUY") & (res.fills["timestamp"] > bars.index[5])]
    # Cooldown: bars 5..8 blocked, signal on bar 9 is allowed -> fill on bar 10.
    assert reentry.iloc[0]["timestamp"] == bars.index[9]


def test_stop_loss_for_short_positions() -> None:
    rm = RiskManager(RiskConfig(stop_loss_pct=0.05, allow_short=True))
    exits = rm.check_stops(
        TS, {"AAA": (-10, 100.0), "BBB": (5, 100.0)}, {"AAA": 106.0, "BBB": 99.0}, 0
    )
    assert [e.ticker for e in exits] == ["AAA"]
    assert RiskManager().check_stops(TS, {"AAA": (1, 1.0)}, {"AAA": 0.1}, 0) == []


# ====================================================================== sizers
def test_sizers() -> None:
    handler = DataHandler({"AAA": make_bars(random_walk(40, seed=5, vol=0.02))})
    for _ in range(30):
        handler.advance()
    assert FixedDollarSizer(1_000).target_quantity("AAA", 33.0, 1e6, handler) == 30
    assert PercentEquitySizer(0.5).target_quantity("AAA", 10.0, 1_000, handler, 0.5) == 25
    assert FixedDollarSizer(1_000).target_quantity("AAA", float("nan"), 1, handler) == 0

    vt = VolatilityTargetSizer(target_vol=0.10, lookback=20, max_weight=1.0)
    rets = handler.history("AAA", 21)["close"].pct_change().dropna()
    weight = min(0.10 / (rets.std(ddof=1) * np.sqrt(252)), 1.0)
    assert vt.target_quantity("AAA", 10.0, 100_000, handler) == int(weight * 100_000 / 10.0)

    fresh = DataHandler({"AAA": make_bars([1.0, 2.0])})
    fresh.advance()
    assert vt.target_quantity("AAA", 1.0, 1_000, fresh) == 0  # not enough history
