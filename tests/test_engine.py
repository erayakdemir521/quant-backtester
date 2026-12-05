"""Engine tests: fill timing, event ordering and the warm-up window."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import Backtest, DataHandler, Direction, MarketEvent, OrderEvent, Side
from backtester.engine.events import SignalEvent
from backtester.portfolio import FixedDollarSizer
from tests.conftest import make_bars
from tests.helpers import ScriptedStrategy


def _bars_with_distinct_opens(n: int = 10) -> pd.DataFrame:
    closes = np.arange(100.0, 100.0 + n)
    opens = closes - 0.5  # every open differs from every close
    return make_bars(closes, opens)


def test_signal_on_bar_t_fills_at_open_of_bar_t_plus_1() -> None:
    bars = _bars_with_distinct_opens()
    strat = ScriptedStrategy(["AAA"], {3: [("AAA", Direction.LONG, 1.0)]})
    res = Backtest({"AAA": bars}, strat, sizer=FixedDollarSizer(1_000)).run()

    assert len(res.fills) == 1
    fill = res.fills.iloc[0]
    assert fill["order_timestamp"] == bars.index[3]  # decided on bar 3's close...
    assert fill["timestamp"] == bars.index[4]  # ...executed on bar 4
    assert fill["price"] == pytest.approx(bars["open"].iloc[4])  # at bar 4's OPEN
    assert fill["price"] != bars["close"].iloc[3]  # NOT at the signal bar's close
    # Sized from the last known price (close of bar 3): floor(1000 / 103) = 9 shares.
    assert fill["quantity"] == 9


def test_position_is_marked_at_close_on_fill_day() -> None:
    bars = _bars_with_distinct_opens()
    strat = ScriptedStrategy(["AAA"], {3: [("AAA", Direction.LONG, 1.0)]})
    res = Backtest({"AAA": bars}, strat, sizer=FixedDollarSizer(1_000)).run()
    eq = res.equity
    # Nothing held at the close of the signal bar; 9 shares at the close of the fill bar.
    assert eq["positions_value"].iloc[3] == 0
    assert eq["positions_value"].iloc[4] == pytest.approx(9 * bars["close"].iloc[4])


def test_order_on_last_bar_is_never_filled() -> None:
    bars = _bars_with_distinct_opens(5)
    strat = ScriptedStrategy(["AAA"], {4: [("AAA", Direction.LONG, 1.0)]})
    bt = Backtest({"AAA": bars}, strat)
    res = bt.run()
    assert res.fills.empty
    assert len(bt.broker.pending) == 1  # still waiting for a bar that never comes


def test_trade_start_discards_warmup_signals_and_equity() -> None:
    bars = _bars_with_distinct_opens(10)
    script = {1: [("AAA", Direction.LONG, 1.0)], 6: [("AAA", Direction.LONG, 1.0)]}
    res = Backtest(
        {"AAA": bars}, ScriptedStrategy(["AAA"], script), trade_start=bars.index[5]
    ).run()
    assert res.equity.index[0] == bars.index[5]
    assert len(res.equity) == 5
    assert len(res.fills) == 1  # the bar-1 (warm-up) signal was ignored
    assert res.fills.iloc[0]["timestamp"] == bars.index[7]


def test_trade_start_after_data_raises() -> None:
    bars = _bars_with_distinct_opens(5)
    with pytest.raises(ValueError):
        Backtest({"AAA": bars}, ScriptedStrategy(["AAA"], {}), trade_start="2030-01-01")


def test_returns_first_day_relative_to_initial_capital() -> None:
    bars = _bars_with_distinct_opens(5)
    res = Backtest({"AAA": bars}, ScriptedStrategy(["AAA"], {})).run()
    assert (res.returns == 0).all()
    assert res.strategy == "scripted()"


def test_multi_asset_calendar_union_and_missing_bars() -> None:
    a = make_bars(np.arange(100.0, 110.0))
    b = make_bars(np.arange(50.0, 55.0), start=a.index[5].strftime("%Y-%m-%d"))  # "IPO" later
    handler = DataHandler({"A": a, "B": b})
    assert len(handler.dates) == 10
    handler.advance()
    assert np.isnan(handler.current_value("B", "close"))
    assert handler.history("B").empty
    # A signal for B before it trades cannot even be sized (no price): no order at all.
    res = Backtest(
        {"A": a, "B": b}, ScriptedStrategy(["A", "B"], {0: [("B", Direction.LONG, 1.0)]})
    ).run()
    assert res.fills.empty and res.rejected_orders == 0

    # B halted on bar 7: an order placed on bar 6 finds no open price and is rejected.
    halted = b.drop(a.index[7])
    strat = ScriptedStrategy(["A", "B"], {6: [("B", Direction.LONG, 1.0)]})
    res = Backtest({"A": a, "B": halted}, strat).run()
    assert res.rejected_orders == 1 and res.fills.empty
    # While halted, B is still valued at its last known close (no NaN equity).
    assert not res.equity["equity"].isna().any()


def test_events_validate_inputs() -> None:
    ts = pd.Timestamp("2020-01-01")
    with pytest.raises(ValueError):
        SignalEvent(ts, "A", Direction.LONG, strength=0)
    with pytest.raises(ValueError):
        OrderEvent(ts, "A", Side.BUY, quantity=0)
    order = OrderEvent(ts, "A", Side.SELL, quantity=3)
    assert order.signed_quantity == -3
    assert MarketEvent(ts).type.value == "MARKET"


def test_data_handler_navigation_errors() -> None:
    handler = DataHandler({"A": make_bars([1.0, 2.0])})
    with pytest.raises(RuntimeError):
        _ = handler.current_date
    assert handler.history("A").empty and handler.close_panel().empty
    handler.advance()
    handler.advance()
    with pytest.raises(StopIteration):
        handler.advance()
    with pytest.raises(ValueError):
        DataHandler({})
