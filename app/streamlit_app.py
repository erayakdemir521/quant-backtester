"""Streamlit dashboard for the backtester.

Run locally with::

    streamlit run app/streamlit_app.py

The app is a thin UI over :func:`backtester.api.run_backtest`: it collects
settings into a :class:`BacktestConfig`, runs the same code path as the CLI,
and renders metrics and interactive (Altair) charts.
"""

from __future__ import annotations

from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from backtester.analytics.metrics import drawdown_series
from backtester.analytics.summary import compute_metrics, format_value, metrics_table
from backtester.api import run_backtest, warmup_start
from backtester.config import BacktestConfig, CostConfig
from backtester.data.loader import load_bars, make_source
from backtester.data.universes import UNIVERSES
from backtester.portfolio.risk import RiskConfig
from backtester.reporting.charts import SERIES_COLORS, monthly_returns_table
from backtester.reporting.html import build_report_html
from backtester.strategies.registry import STRATEGIES, create_strategy, strategy_defaults

st.set_page_config(
    page_title="Quant Backtester", page_icon=":chart_with_upwards_trend:", layout="wide"
)

STRATEGY_LABELS = {
    "sma_crossover": "SMA crossover (trend)",
    "momentum": "Cross-sectional momentum",
    "mean_reversion": "Mean reversion (RSI / Bollinger)",
    "ml_gbm": "ML: gradient boosting direction",
    "buy_and_hold": "Buy & hold",
}


@st.cache_data(show_spinner="Loading market data ...")
def cached_bars(tickers: tuple[str, ...], start: str, end: str, source: str) -> dict:
    """Load bars once per (tickers, dates, source) - re-runs with new parameters are instant."""
    return load_bars(list(tickers), start, end, make_source(source))


# Optional URL presets make runs shareable, e.g. ?strategy=momentum&source=synthetic&autorun=1
query = st.query_params
strategy_names = list(STRATEGIES)
preset_strategy = query.get("strategy", strategy_names[0])
preset_source = query.get("source", "yahoo")

# ====================================================================== sidebar
with st.sidebar:
    st.header("Settings")
    strategy = st.selectbox(
        "Strategy",
        strategy_names,
        index=strategy_names.index(preset_strategy) if preset_strategy in STRATEGIES else 0,
        format_func=lambda s: STRATEGY_LABELS.get(s, s),
    )
    source = st.radio(
        "Data source",
        ["yahoo", "synthetic"],
        index=1 if preset_source == "synthetic" else 0,
        horizontal=True,
        help="'synthetic' runs offline on generated prices.",
    )

    universe = st.selectbox(
        "Universe", ["custom", *UNIVERSES], index=1 if strategy == "momentum" else 0
    )
    default_tickers = "AAPL" if strategy != "momentum" else ""
    if universe == "custom":
        raw = st.text_input("Tickers (comma-separated)", default_tickers or "AAPL,MSFT,NVDA")
        tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    else:
        tickers = UNIVERSES[universe]
        st.caption(", ".join(tickers))

    c1, c2 = st.columns(2)
    start = c1.date_input("Start", date(2015, 1, 1), min_value=date(1995, 1, 1))
    end = c2.date_input("End", date(2024, 12, 31))

    st.subheader("Strategy parameters")
    params: dict = {}
    for name, default in strategy_defaults(strategy).items():
        if name == "mode":
            params[name] = st.selectbox("mode", ["rsi", "bollinger"])
        elif isinstance(default, bool):
            params[name] = st.checkbox(name, value=default)
        elif isinstance(default, int):
            params[name] = int(st.number_input(name, value=default, step=1))
        elif isinstance(default, float):
            params[name] = float(st.number_input(name, value=default, format="%.4f"))

    st.subheader("Portfolio")
    capital = st.number_input("Initial capital ($)", value=100_000, step=10_000, min_value=1_000)
    sizer = st.selectbox(
        "Position sizer",
        ["percent", "fixed", "vol_target"],
        format_func={
            "percent": "% of equity",
            "fixed": "Fixed $",
            "vol_target": "Volatility target",
        }.get,
    )
    sizer_default = {"percent": 0.95, "fixed": 10_000.0, "vol_target": 0.15}[sizer]
    sizer_value = st.number_input(
        "Sizer value",
        value=sizer_default,
        help="Fraction of equity, dollars, or annual target vol.",
    )

    st.subheader("Costs")
    commission = st.selectbox("Commission", ["per_share", "percent", "none"])
    rate_default = 0.005 if commission == "per_share" else 0.0005
    commission_rate = st.number_input(
        "Commission rate",
        value=rate_default,
        format="%.4f",
        help="$/share or fraction of notional",
        disabled=commission == "none",
    )
    slippage = st.selectbox("Slippage", ["fixed", "volatility", "none"])
    slippage_bps = st.number_input("Slippage (bps)", value=5.0, disabled=slippage != "fixed")
    slippage_k = st.number_input(
        "Slippage k x daily vol", value=0.1, disabled=slippage != "volatility"
    )

    st.subheader("Risk")
    use_stop = st.checkbox("Stop-loss")
    stop = st.slider("Stop-loss %", 1, 50, 10, disabled=not use_stop) / 100
    max_pos = st.number_input("Max positions (0 = no limit)", value=0, min_value=0, step=1)
    max_pct = st.slider("Max position size (% equity)", 5, 100, 100) / 100
    allow_short = st.checkbox("Allow shorting")
    benchmark = st.text_input("Benchmark", "SPY").strip().upper()

    run_clicked = st.button("Run backtest", type="primary", width="stretch")


# ====================================================================== main
st.title("Event-driven backtester")
st.caption(
    "Orders fill at the next bar's open, strategies can only see past data, and costs are "
    "always on unless you turn them off."
)

autorun = query.get("autorun") == "1" and "run" not in st.session_state
if run_clicked or autorun:
    if allow_short and "allow_short" in params:
        params["allow_short"] = True
    try:
        cfg = BacktestConfig(
            strategy=strategy,
            tickers=tickers,
            start=str(start),
            end=str(end),
            params=params,
            initial_capital=float(capital),
            sizer=sizer,
            sizer_value=float(sizer_value),
            costs=CostConfig(
                commission,
                float(commission_rate),
                1.0,
                slippage,
                float(slippage_bps),
                float(slippage_k),
            ),
            risk=RiskConfig(
                max_position_pct=None if max_pct >= 1 else max_pct,
                max_positions=int(max_pos) or None,
                stop_loss_pct=stop if use_stop else None,
                allow_short=allow_short,
            ),
            benchmark=benchmark or None,
            source=source,
        )
        strat = create_strategy(strategy, tickers, **params)
        needed = tuple(dict.fromkeys(tickers + ([benchmark] if benchmark else [])))
        bars = cached_bars(needed, str(warmup_start(start, strat.warmup).date()), str(end), source)
        with st.spinner("Running backtest ..."):
            st.session_state["run"] = run_backtest(cfg, bars=bars)
    except Exception as exc:  # surface any configuration/data error in the UI
        st.error(f"{type(exc).__name__}: {exc}")

run = st.session_state.get("run")
if run is None:
    st.info("Choose settings in the sidebar and press **Run backtest**.")
    st.stop()

res, bench, m = run.result, run.benchmark, run.metrics
bench_m = compute_metrics(bench) if bench is not None else None
st.subheader(res.strategy)

# --- KPI row ------------------------------------------------------------------
kpis = [
    ("CAGR", "cagr"),
    ("Sharpe", "sharpe"),
    ("Max drawdown", "max_drawdown"),
    ("Volatility", "volatility"),
    ("Trades", "n_trades"),
    ("Costs paid", "total_costs"),
]
for col, (label, key) in zip(st.columns(len(kpis)), kpis, strict=True):
    delta = None
    if bench_m is not None and key in ("cagr", "sharpe", "max_drawdown", "volatility"):
        delta = f"vs {format_value(key, bench_m[key])} benchmark"
    col.metric(label, format_value(key, m[key]), delta, delta_color="off", delta_arrow="off")

tab_overview, tab_trades, tab_metrics = st.tabs(["Charts", "Trades", "All metrics"])

with tab_overview:
    # --- Equity: growth of $1 with a hover crosshair --------------------------
    curves = {"Strategy": res.equity_curve / res.initial_capital}
    if bench is not None:
        curves[f"Benchmark ({bench.tickers[0]})"] = bench.equity_curve / bench.initial_capital
    eq = pd.concat(curves, axis=1).rename_axis("date").reset_index()
    eq = eq.melt("date", var_name="series", value_name="growth")
    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=list(curves), range=SERIES_COLORS[: len(curves)]),
        legend=alt.Legend(orient="top", title=None),
    )
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(eq).encode(x=alt.X("date:T", title=None))
    lines = base.mark_line(strokeWidth=2).encode(
        y=alt.Y("growth:Q", title="Growth of $1", scale=alt.Scale(zero=False)), color=color
    )
    rule = (
        base.mark_rule(color="#999")
        .encode(
            opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[
                alt.Tooltip("date:T"),
                alt.Tooltip("series:N"),
                alt.Tooltip("growth:Q", format=".2f"),
            ],
        )
        .add_params(hover)
    )
    points = lines.mark_point(size=60, filled=True).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0))
    )
    st.altair_chart((lines + rule + points).properties(height=340), width="stretch")

    # --- Drawdown --------------------------------------------------------------
    dd = drawdown_series(res.equity_curve).rename("drawdown").rename_axis("date").reset_index()
    dd_chart = (
        alt.Chart(dd)
        .mark_area(color=SERIES_COLORS[0], opacity=0.35, line=True)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("drawdown:Q", title="Drawdown", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("date:T"), alt.Tooltip("drawdown:Q", format=".1%")],
        )
    )
    st.altair_chart(dd_chart.properties(height=180), width="stretch")

    # --- Monthly heatmap (diverging, centred on 0) ------------------------------
    monthly = monthly_returns_table(res.returns).drop(columns="Year")
    heat = monthly.reset_index().melt("year", var_name="month", value_name="ret").dropna()
    heat["year"] = heat["year"].astype(str)
    lim = float(heat["ret"].abs().quantile(0.95)) or 0.05
    heat_chart = (
        alt.Chart(heat)
        .mark_rect(stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("month:N", sort=list(monthly.columns), title=None),
            y=alt.Y("year:N", title=None),
            color=alt.Color(
                "ret:Q",
                scale=alt.Scale(
                    domain=[-lim, 0, lim], range=["#ec4647", "#efefef", "#257de0"], clamp=True
                ),
                legend=alt.Legend(format="%", title="Return"),
            ),
            tooltip=[
                alt.Tooltip("year:N"),
                alt.Tooltip("month:N"),
                alt.Tooltip("ret:Q", format=".2%"),
            ],
        )
    )
    st.altair_chart(heat_chart.properties(height=28 * heat["year"].nunique() + 30), width="stretch")

with tab_trades:
    traded = list(dict.fromkeys(res.fills["ticker"])) if not res.fills.empty else []
    if traded:
        ticker = st.selectbox("Ticker", traded)
        px = run.bars[ticker]["close"].loc[res.equity.index[0] : res.equity.index[-1]]
        price = (
            alt.Chart(px.rename("close").rename_axis("date").reset_index())
            .mark_line(color="#666666", strokeWidth=1.5)
            .encode(x=alt.X("date:T", title=None), y=alt.Y("close:Q", scale=alt.Scale(zero=False)))
        )
        f = res.fills[res.fills["ticker"] == ticker]
        marks = (
            alt.Chart(f)
            .mark_point(size=90, filled=True, stroke="white", strokeWidth=1)
            .encode(
                x="timestamp:T",
                y="price:Q",
                shape=alt.Shape(
                    "side:N",
                    scale=alt.Scale(domain=["BUY", "SELL"], range=["triangle-up", "triangle-down"]),
                ),
                color=alt.Color(
                    "side:N",
                    scale=alt.Scale(
                        domain=["BUY", "SELL"], range=[SERIES_COLORS[0], SERIES_COLORS[7]]
                    ),
                ),
                tooltip=[
                    "timestamp:T",
                    "side:N",
                    "quantity:Q",
                    alt.Tooltip("price:Q", format=".2f"),
                    "reason:N",
                ],
            )
        )
        st.altair_chart((price + marks).properties(height=320), width="stretch")
    st.markdown(f"**Closed trades:** {len(res.trades)}")
    st.dataframe(res.trades, width="stretch", hide_index=True)
    with st.expander("All fills"):
        st.dataframe(res.fills, width="stretch", hide_index=True)

with tab_metrics:
    cols = {"Strategy": m}
    if bench_m is not None:
        cols[f"Buy & hold {bench.tickers[0]}"] = {k: bench_m.get(k, float("nan")) for k in m}
    st.dataframe(metrics_table(cols), width="stretch")
    st.download_button(
        "Download HTML report",
        data=build_report_html(run),
        file_name=f"report_{run.config.strategy}.html",
        mime="text/html",
    )
