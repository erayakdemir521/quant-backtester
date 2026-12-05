"""Performance metrics with explicit, documented formulas.

Conventions (stated once, used everywhere):

* Inputs are **daily simple returns** ``r_t = E_t / E_{t-1} - 1`` or the
  **equity curve** ``E_t`` itself.
* Annualisation uses **252 trading days** per year.
* Ratios that are undefined (e.g. zero volatility, no losing trades) return
  ``NaN`` rather than a misleading 0 or infinity.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _clean(returns: pd.Series) -> pd.Series:
    return pd.Series(returns, dtype=float).dropna()


# ================================================================== return metrics
def total_return(returns: pd.Series) -> float:
    """Compounded return over the whole period: ``prod(1 + r_t) - 1``."""
    r = _clean(returns)
    return float(np.prod(1.0 + r.to_numpy()) - 1.0) if len(r) else float("nan")


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate.

    ``CAGR = (1 + total_return) ** (periods_per_year / n_periods) - 1``.
    The geometric rate that, compounded each year, turns the start value into
    the end value. Unlike the arithmetic mean it is not flattered by volatility.
    """
    r = _clean(returns)
    if len(r) == 0:
        return float("nan")
    growth = 1.0 + total_return(r)
    if growth <= 0:
        return -1.0  # lost everything
    return float(growth ** (periods_per_year / len(r)) - 1.0)


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """``std(r, ddof=1) * sqrt(252)``: daily dispersion scaled to a year.

    Volatility scales with the *square root* of time if returns are roughly
    independent, which is why we multiply by sqrt(252), not 252.
    """
    r = _clean(returns)
    return float(r.std(ddof=1) * math.sqrt(periods_per_year)) if len(r) > 1 else float("nan")


# ================================================================== risk-adjusted
def sharpe_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualised Sharpe ratio.

    ``Sharpe = mean(r - rf_daily) / std(r - rf_daily) * sqrt(252)``

    Return earned per unit of total volatility. Rough guide: < 0.5 weak,
    ~1 good, > 2 suspicious for a daily equity strategy (check for bugs!).

    Args:
        returns: Daily simple returns.
        risk_free: *Annual* risk-free rate, converted to a daily rate.
    """
    r = _clean(returns)
    if len(r) < 2:
        return float("nan")
    excess = r - risk_free / periods_per_year
    sd = excess.std(ddof=1)
    if sd == 0 or math.isnan(sd):
        return float("nan")
    return float(excess.mean() / sd * math.sqrt(periods_per_year))


def downside_deviation(
    returns: pd.Series, target: float = 0.0, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualised downside deviation: ``sqrt(mean(min(r - target, 0)^2)) * sqrt(252)``.

    Only returns *below* the target count as risk. Note the mean is over *all*
    observations (zeros for the good days), the standard Sortino definition.
    """
    r = _clean(returns)
    if len(r) == 0:
        return float("nan")
    shortfall = np.minimum(r.to_numpy() - target, 0.0)
    return float(np.sqrt(np.mean(shortfall**2)) * math.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = TRADING_DAYS
) -> float:
    """Annualised Sortino ratio: ``mean(r - rf) * 252 / downside_deviation``.

    Like Sharpe, but penalises only downside volatility - investors do not
    mind upside surprises.
    """
    r = _clean(returns)
    if len(r) < 2:
        return float("nan")
    rf_daily = risk_free / periods_per_year
    dd = downside_deviation(r, rf_daily, periods_per_year)
    if dd == 0 or math.isnan(dd):
        return float("nan")
    return float((r - rf_daily).mean() * periods_per_year / dd)


# ================================================================== drawdowns
def drawdown_series(equity: pd.Series) -> pd.Series:
    """Percentage below the running peak at every point: ``E_t / max_{s<=t} E_s - 1``."""
    eq = pd.Series(equity, dtype=float)
    return eq / eq.cummax() - 1.0


def max_drawdown(equity: pd.Series) -> float:
    """Worst peak-to-trough decline, as a negative fraction (e.g. -0.25 = -25%)."""
    eq = pd.Series(equity, dtype=float).dropna()
    return float(drawdown_series(eq).min()) if len(eq) else float("nan")


def max_drawdown_duration(equity: pd.Series) -> int:
    """Longest time (in bars) from a peak until equity regained that peak.

    If the final drawdown has not recovered, its length up to the last bar
    counts. Duration matters as much as depth: a -20% drawdown that lasts five
    years is psychologically (and commercially) brutal.
    """
    eq = pd.Series(equity, dtype=float).dropna().to_numpy()
    if len(eq) == 0:
        return 0
    longest = 0
    peak_idx = 0
    peak = eq[0]
    for i, value in enumerate(eq):
        if value >= peak:  # new high (or recovery): the previous drawdown ended here
            longest = max(longest, i - peak_idx)
            peak, peak_idx = value, i
    longest = max(longest, len(eq) - 1 - peak_idx)  # an unfinished drawdown
    return int(longest)


def calmar_ratio(returns: pd.Series, equity: pd.Series) -> float:
    """``CAGR / |max drawdown|``: growth earned per unit of worst-case pain."""
    mdd = max_drawdown(equity)
    if mdd == 0 or math.isnan(mdd):
        return float("nan")
    return float(cagr(returns) / abs(mdd))


# ================================================================== trade metrics
def win_rate(trades: pd.DataFrame) -> float:
    """Fraction of closed trades with positive P&L."""
    if trades is None or trades.empty:
        return float("nan")
    return float((trades["pnl"] > 0).mean())


def profit_factor(trades: pd.DataFrame) -> float:
    """``gross profit / gross loss`` over closed trades (> 1 means net profitable)."""
    if trades is None or trades.empty:
        return float("nan")
    gains = trades.loc[trades["pnl"] > 0, "pnl"].sum()
    losses = -trades.loc[trades["pnl"] < 0, "pnl"].sum()
    if losses == 0:
        return float("inf") if gains > 0 else float("nan")
    return float(gains / losses)


def annual_turnover(fills: pd.DataFrame, equity: pd.Series) -> float:
    """Average fraction of the portfolio replaced per year (one-way).

    ``turnover = (sum |traded notional| / 2) / mean(equity) / years``.
    Dividing by 2 counts a full swap (sell A, buy B) once, not twice. High
    turnover means high costs: a 10x turnover strategy paying 10 bps per side
    loses ~2% a year to costs alone.
    """
    eq = pd.Series(equity, dtype=float).dropna()
    if fills is None or fills.empty or len(eq) == 0:
        return 0.0
    traded = (fills["quantity"].abs() * fills["price"]).sum()
    years = len(eq) / TRADING_DAYS
    return float(traded / 2.0 / eq.mean() / years)


def exposure_stats(equity_frame: pd.DataFrame) -> tuple[float, float]:
    """Return ``(time_in_market, average_gross_exposure)``.

    * time in market: fraction of bars with any open position;
    * average gross exposure: mean of ``gross_exposure / equity``.

    A strategy that is invested 30% of the time and earns the same as buy-and-
    hold is far more capital-efficient - that is what these numbers reveal.
    """
    if equity_frame.empty:
        return float("nan"), float("nan")
    gross = equity_frame["gross_exposure"]
    return float((gross > 0).mean()), float((gross / equity_frame["equity"]).mean())


# ================================================================== summary
def summarize(
    returns: pd.Series,
    equity: pd.Series,
    trades: pd.DataFrame | None = None,
    fills: pd.DataFrame | None = None,
    equity_frame: pd.DataFrame | None = None,
    risk_free: float = 0.0,
) -> dict[str, float]:
    """Compute the full metric set for one equity curve.

    Returns:
        Ordered mapping ``metric name -> value``. Fractions are raw floats
        (0.12 = 12%); formatting is left to the reporting layer.
    """
    time_in_mkt, avg_gross = (
        exposure_stats(equity_frame) if equity_frame is not None else (float("nan"),) * 2
    )
    n_trades = 0 if trades is None else len(trades)
    return {
        "total_return": total_return(returns),
        "cagr": cagr(returns),
        "volatility": annualized_volatility(returns),
        "sharpe": sharpe_ratio(returns, risk_free),
        "sortino": sortino_ratio(returns, risk_free),
        "max_drawdown": max_drawdown(equity),
        "max_dd_duration_days": float(max_drawdown_duration(equity)),
        "calmar": calmar_ratio(returns, equity),
        "n_trades": float(n_trades),
        "win_rate": win_rate(trades) if trades is not None else float("nan"),
        "profit_factor": profit_factor(trades) if trades is not None else float("nan"),
        "turnover": annual_turnover(fills, equity) if fills is not None else float("nan"),
        "time_in_market": time_in_mkt,
        "avg_gross_exposure": avg_gross,
    }
