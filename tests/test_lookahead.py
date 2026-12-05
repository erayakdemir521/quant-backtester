"""Look-ahead bias tests: strategies must be *unable* to see future bars."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import Backtest, DataHandler, Direction, LookAheadError
from backtester.execution import SimulatedBroker
from backtester.strategies.base import Strategy
from tests.conftest import make_bars, random_walk


class SpyStrategy(Strategy):
    """Records the latest date visible through every data-access method."""

    name = "spy"

    def __init__(self, tickers):
        super().__init__(tickers)
        self.seen: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []

    def on_bar(self, data, portfolio):
        hist = data.history(self.tickers[0])
        panel = data.close_panel()
        self.seen.append((data.current_date, hist.index.max(), panel.index.max()))
        return []


class FutureReader(Strategy):
    """Tries to read tomorrow's bar explicitly."""

    name = "cheater"

    def on_bar(self, data, portfolio):
        tomorrow = data.current_date + pd.offsets.BDay(1)
        data.get_bar(self.tickers[0], tomorrow)  # must raise
        return []


class ShiftCheater(Strategy):
    """Tries the classic pandas mistake: ``close.shift(-1)`` to peek at tomorrow."""

    name = "shift_cheater"

    def __init__(self, tickers):
        super().__init__(tickers)
        self.peeks: list[float] = []

    def on_bar(self, data, portfolio):
        close = data.history(self.tickers[0])["close"]
        self.peeks.append(close.shift(-1).iloc[-1])  # "tomorrow's close"
        if close.shift(-1).iloc[-1] > close.iloc[-1]:
            return [self.signal(data, self.tickers[0], Direction.LONG)]
        return []


@pytest.fixture
def bars() -> dict[str, pd.DataFrame]:
    return {"AAA": make_bars(random_walk(60, seed=1)), "BBB": make_bars(random_walk(60, seed=2))}


def test_history_never_extends_past_current_bar(bars) -> None:
    strat = SpyStrategy(["AAA", "BBB"])
    Backtest(bars, strat).run()
    assert len(strat.seen) == 60
    for now, hist_max, panel_max in strat.seen:
        assert hist_max == now
        assert panel_max == now


def test_explicit_future_access_raises(bars) -> None:
    with pytest.raises(LookAheadError):
        Backtest(bars, FutureReader(["AAA"])).run()


def test_shift_minus_one_only_yields_nan(bars) -> None:
    strat = ShiftCheater(["AAA"])
    res = Backtest(bars, strat).run()
    assert all(np.isnan(p) for p in strat.peeks)  # the future simply is not there
    assert res.fills.empty  # so the cheat never triggers a trade


def test_view_is_restricted_and_returns_copies(bars) -> None:
    handler = DataHandler(bars)
    for _ in range(10):
        handler.advance()
    view = handler.view()
    assert not hasattr(view, "dates") and not hasattr(view, "advance")
    with pytest.raises(AttributeError):
        view.anything = 1  # __slots__: nothing can be attached
    # Mutating a returned frame must not corrupt the engine's data.
    hist = view.history("AAA")
    hist.loc[:, "close"] = -1.0
    assert (handler.history("AAA")["close"] > 0).all()
    # Past bars are accessible; missing dates raise KeyError.
    assert view.get_bar("AAA", view.current_date)["close"] == view.latest("AAA")
    with pytest.raises(KeyError):
        view.get_bar("AAA", "2019-01-01")
    assert view.bar_index == 9 and view.tickers == ["AAA", "BBB"]
    assert len(view.history("AAA", lookback=3)) == 3


def test_broker_volatility_excludes_todays_close() -> None:
    closes = random_walk(30, seed=3)
    handler = DataHandler({"AAA": make_bars(closes)})
    for _ in range(25):
        handler.advance()
    broker = SimulatedBroker(handler, vol_lookback=10)
    # We fill at today's (index 24) open, so only closes up to index 23 may be used:
    # 10 returns need 11 closes -> indices 13..23.
    expected = pd.Series(closes[13:24]).pct_change().dropna().std(ddof=1)
    assert broker._daily_volatility("AAA") == pytest.approx(expected)
