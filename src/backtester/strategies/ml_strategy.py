"""Strategy 4: gradient-boosting classifier predicting next-period direction.

Machine learning makes look-ahead bias *easier* to commit and *harder* to see,
so this module is built around three explicit leakage controls:

1. **Past-only features.** :func:`make_features` uses only backward-looking
   transforms (returns over past windows, rolling volatility, RSI, distance to
   moving averages). On top of that, the strategy only ever receives data
   through :class:`MarketDataView`, which physically contains no future rows.

2. **Label purging.** The label for day *j* is "did the price rise over the
   next ``horizon`` days?", which is only *known* on day ``j + horizon``.
   When training on day *t*, we therefore drop the last ``horizon`` rows:
   only samples with ``j + horizon <= t`` are used. Without this, the model
   would train on labels that peek up to ``horizon`` days into the future.

3. **Walk-forward retraining.** The model is refit every ``retrain_every``
   bars on a rolling window of the most recent ``train_window`` labelled
   samples, and is then used to predict only *later* bars - the same
   train-before-predict discipline as walk-forward optimisation.

Every training event is recorded in :attr:`MLDirectionStrategy.training_log`
so the tests can verify control 2 directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from backtester.engine.data_handler import MarketDataView
from backtester.engine.events import Direction, SignalEvent
from backtester.portfolio.portfolio import PortfolioView
from backtester.strategies.base import Strategy
from backtester.strategies.indicators import rsi

#: Longest look-back used by any feature (the 50-day SMA plus a margin).
FEATURE_LOOKBACK = 60

FEATURE_NAMES = [
    "ret_1", "ret_5", "ret_10", "ret_21", "vol_10", "vol_21",
    "rsi_14", "dist_sma_20", "dist_sma_50", "volume_ratio", "range_5",
]  # fmt: skip


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the feature matrix from OHLCV history. Row *j* uses data up to *j* only.

    Features:
        ret_k        - simple return over the past k days (momentum / reversal)
        vol_k        - rolling std of daily returns (risk regime)
        rsi_14       - Wilder RSI (overbought / oversold)
        dist_sma_k   - close / SMA_k - 1 (trend and stretch)
        volume_ratio - log(volume / 21-day mean volume) (unusual activity)
        range_5      - mean (high - low) / close over 5 days (intraday volatility)
    """
    close = df["close"]
    daily = close.pct_change()
    feats = pd.DataFrame(index=df.index)
    for k in (1, 5, 10, 21):
        feats[f"ret_{k}"] = close.pct_change(k)
    feats["vol_10"] = daily.rolling(10).std()
    feats["vol_21"] = daily.rolling(21).std()
    feats["rsi_14"] = rsi(close, 14) / 100.0
    feats["dist_sma_20"] = close / close.rolling(20).mean() - 1.0
    feats["dist_sma_50"] = close / close.rolling(50).mean() - 1.0
    volume = df["volume"].replace(0, np.nan)
    feats["volume_ratio"] = np.log(volume / volume.rolling(21).mean())
    feats["range_5"] = ((df["high"] - df["low"]) / close).rolling(5).mean()
    return feats[FEATURE_NAMES]


def make_labels(close: pd.Series, horizon: int) -> pd.Series:
    """1 if the close ``horizon`` days ahead is higher than today's, else 0.

    This *intentionally* looks forward - it is the target. The last ``horizon``
    rows are NaN because their outcome is not yet known; callers must never
    train on rows whose label resolves after the training date.
    """
    future = close.shift(-horizon)
    label = (future > close).astype(float)
    label[future.isna()] = np.nan
    return label


@dataclass(frozen=True)
class TrainingRecord:
    """Audit trail of one model fit (used by leakage tests)."""

    ticker: str
    trained_at: pd.Timestamp  # bar on which the model was fit
    first_sample: pd.Timestamp
    last_sample: pd.Timestamp  # date of the newest training row
    last_label_date: pd.Timestamp  # date on which that row's label became known
    n_samples: int


class _ConstantModel:
    """Fallback when the training labels contain a single class."""

    def __init__(self, p_up: float) -> None:
        self.p_up = p_up

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile([1.0 - self.p_up, self.p_up], (len(X), 1))


class MLDirectionStrategy(Strategy):
    """Long when the model's P(up over the next ``horizon`` days) exceeds ``threshold``.

    Args:
        tickers: Symbols (one model per ticker).
        train_window: Number of labelled samples per fit (rolling window).
        retrain_every: Refit frequency in bars (21 ~ monthly).
        horizon: Prediction horizon in bars; also the purge gap.
        threshold: Enter long when P(up) > threshold.
        exit_threshold: Exit when P(up) < exit_threshold.
        n_estimators / max_depth / learning_rate: Gradient boosting settings,
            kept small and shallow to limit overfitting on noisy daily data.
        random_state: Seed for reproducibility.
    """

    name = "ml_gbm"
    param_grid: ClassVar[dict[str, list[Any]]] = {
        "train_window": [252, 504],
        "threshold": [0.52, 0.55],
    }

    def __init__(
        self,
        tickers: list[str],
        train_window: int = 504,
        retrain_every: int = 21,
        horizon: int = 5,
        threshold: float = 0.55,
        exit_threshold: float = 0.5,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        random_state: int = 0,
    ) -> None:
        if not 0.0 < exit_threshold <= threshold < 1.0:
            raise ValueError("need 0 < exit_threshold <= threshold < 1")
        if horizon < 1 or train_window < 50 or retrain_every < 1:
            raise ValueError("horizon >= 1, train_window >= 50, retrain_every >= 1 required")
        super().__init__(
            tickers,
            train_window=train_window,
            retrain_every=retrain_every,
            horizon=horizon,
            threshold=threshold,
            exit_threshold=exit_threshold,
        )
        self.train_window, self.retrain_every, self.horizon = train_window, retrain_every, horizon
        self.threshold, self.exit_threshold = threshold, exit_threshold
        self.model_kwargs = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": 0.8,
            "random_state": random_state,
        }
        self._models: dict[str, Any] = {}
        self._last_fit: dict[str, int] = {}
        self.training_log: list[TrainingRecord] = []
        #: (date, ticker, P(up)) for every prediction, for analysis and tests.
        self.predictions: list[tuple[pd.Timestamp, str, float]] = []

    @property
    def warmup(self) -> int:
        """Enough history for features plus one full training window plus the purge gap."""
        return FEATURE_LOOKBACK + self.train_window + self.horizon

    # ------------------------------------------------------------------ training
    def _fit(self, ticker: str, hist: pd.DataFrame, now: pd.Timestamp) -> None:
        feats = make_features(hist)
        labels = make_labels(hist["close"], self.horizon)
        # PURGE: the last `horizon` rows have labels that resolve after `now`.
        # (make_labels already makes them NaN; slicing makes the rule explicit.)
        X = feats.iloc[: -self.horizon]
        y = labels.iloc[: -self.horizon]
        sample = pd.concat([X, y.rename("y")], axis=1).dropna().iloc[-self.train_window :]
        if len(sample) < 50:
            return
        positions = hist.index.get_indexer(sample.index)
        label_known = hist.index[positions[-1] + self.horizon]
        self.training_log.append(
            TrainingRecord(ticker, now, sample.index[0], sample.index[-1], label_known, len(sample))
        )
        y_train = sample.pop("y").to_numpy(dtype=int)
        if len(np.unique(y_train)) < 2:
            self._models[ticker] = _ConstantModel(float(y_train.mean()))
        else:
            model = GradientBoostingClassifier(**self.model_kwargs)
            model.fit(sample.to_numpy(), y_train)
            self._models[ticker] = model

    # ------------------------------------------------------------------ trading
    def on_bar(self, data: MarketDataView, portfolio: PortfolioView) -> list[SignalEvent]:
        """Retrain when due, predict P(up) from today's features, and signal."""
        signals: list[SignalEvent] = []
        strength = 1.0 / len(self.tickers)
        now, bar = data.current_date, data.bar_index
        for ticker in self.tickers:
            due = ticker not in self._models or bar - self._last_fit[ticker] >= self.retrain_every
            if due:
                hist = data.history(ticker, self.warmup + 1)
                if len(hist) < FEATURE_LOOKBACK + 50 + self.horizon:
                    continue  # not enough history to train anything yet
                self._fit(ticker, hist, now)
                self._last_fit[ticker] = bar
            model = self._models.get(ticker)
            if model is None:
                continue
            recent = data.history(ticker, FEATURE_LOOKBACK + 1)
            x = make_features(recent).iloc[[-1]]
            if x.isna().any(axis=None):
                continue
            p_up = float(model.predict_proba(x.to_numpy())[0, 1])
            self.predictions.append((now, ticker, p_up))

            held = portfolio.position(ticker)
            if held == 0 and p_up > self.threshold:
                signals.append(self.signal(data, ticker, Direction.LONG, strength))
            elif held > 0 and p_up < self.exit_threshold:
                signals.append(self.signal(data, ticker, Direction.EXIT))
        return signals
