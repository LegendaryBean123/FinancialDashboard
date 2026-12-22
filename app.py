"""Financial Market & Risk Dashboard.  Run with:  streamlit run app.py"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
import data
import insights
import metrics
import stress

st.set_page_config(page_title="Market & Risk Dashboard", layout="wide")


# ---------- data loading (cached) ----------
# Re-check hourly: cheap when the saved CSVs are fresh, and a long-running server
# (e.g. Streamlit Community Cloud) picks up new prices once they're out of date.
DATA_TTL_SECONDS = 3600


@st.cache_data(show_spinner="Downloading prices…", ttl=DATA_TTL_SECONDS)
def get_prices(refresh_token: int) -> tuple[pd.DataFrame, str | None]:
    """(prices, reason saved prices were used because a download failed, or None)."""
    return data.load_prices_with_status(config.ALL_TICKERS, config.START_DATE, None, refresh=refresh_token > 0)


@st.cache_data(show_spinner="Downloading T-bill rates…", ttl=DATA_TTL_SECONDS)
def get_rf_full(refresh_token: int) -> tuple[pd.Series, str | None]:
    """(daily risk-free series, reason it fell back to a constant rate or None)."""
    idx = get_prices(refresh_token)[0].index
    return data.load_risk_free_with_status(idx, refresh=refresh_token > 0)


if "refresh" not in st.session_state:
    st.session_state.refresh = 0

# ---------- sidebar ----------
st.sidebar.header("Settings")
if st.sidebar.button("Refresh data from Yahoo"):
    st.session_state.refresh += 1
    st.cache_data.clear()

try:
    all_prices, prices_stale_reason = get_prices(st.session_state.refresh)
except Exception as exc:  # network failure with no saved prices
    st.error(f"Could not load prices: {exc}")
    st.stop()

assets = st.sidebar.multiselect(
    "Assets", config.ASSETS, default=config.ASSETS,
    format_func=lambda t: f"{t} – {config.ASSET_NAMES[t]}",
)
bench = config.BENCHMARK
if not assets:
    st.warning("Pick at least one asset.")
    st.stop()

min_d, max_d = all_prices.index.min().date(), all_prices.index.max().date()
date_range = st.sidebar.date_input("Date range", (min_d, max_d), min_value=min_d, max_value=max_d)
if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
    st.info("Pick an end date.")
    st.stop()
start, end = date_range

rf_mode = st.sidebar.radio("Risk-free rate", ["13-week T-bill (^IRX)", "Constant"])
rf_const = None
if rf_mode == "Constant":
    rf_const = st.sidebar.number_input("Annual rate (%)", 0.0, 10.0, config.RF_FALLBACK_ANNUAL * 100, 0.25) / 100

window = st.sidebar.slider("Rolling window (trading days)", 20, 252, config.ROLLING_WINDOW, 10)
threshold = st.sidebar.slider("Stress = SPY drawdown worse than", -40, -5,
                              int(config.STRESS_DRAWDOWN_THRESHOLD * 100), 1, format="%d%%") / 100

# ---------- calculations ----------
tickers = assets + [bench]
prices = all_prices.loc[pd.Timestamp(start):pd.Timestamp(end), tickers].dropna()
if len(prices) < window + 5:
    st.warning("The date range is too short for the chosen rolling window.")
    st.stop()

r = metrics.daily_returns(prices)
rf_fallback_reason = None
if rf_const is not None:
    rf = data.constant_risk_free(r.index, rf_const)
    rf_label = f"constant {rf_const:.2%}"
else:
    rf_full, rf_fallback_reason = get_rf_full(st.session_state.refresh)
    rf = rf_full.reindex(r.index).ffill()
    rf_label = (f"constant {config.RF_FALLBACK_ANNUAL:.2%} (T-bill data unavailable)"
                if rf_fallback_reason else "13-week T-bill")
summary = metrics.summary_table(r, rf, bench, start=prices.index[0])
asset_summary = summary.drop(index=bench)

named_mask = stress.named_window_mask(r.index, config.STRESS_WINDOWS)
dd_mask = stress.drawdown_mask(r[bench], threshold)

COLORS = config.COLORS
PCT = ".1%"


def line_chart(df: pd.DataFrame, title: str, yfmt: str = PCT, shade=None) -> go.Figure:
    fig = go.Figure()
    for col in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col], name=col, mode="lines",
            line=dict(color=COLORS.get(col), width=2.6 if col == bench else 1.6,
                      dash="dash" if col == bench else None),
        ))
    for s, e in shade or []:
        fig.add_vrect(x0=s, x1=e, fillcolor="red", opacity=0.08, line_width=0)
    fig.update_layout(title=title, hovermode="x unified", height=430,
                      yaxis_tickformat=yfmt, legend=dict(orientation="h", y=-0.15),
                      margin=dict(t=50, b=10))
    return fig


def heatmap(corr: pd.DataFrame, title: str, diverging_mid: float = 0.0, zrange=(-1, 1)) -> go.Figure:
    fig = px.imshow(corr, text_auto=".2f", zmin=zrange[0], zmax=zrange[1],
                    color_continuous_scale="RdBu_r", color_continuous_midpoint=diverging_mid,
                    aspect="auto", title=title)
    fig.update_layout(height=420, margin=dict(t=50, b=10))
    return fig


# ---------- header ----------
st.title("Financial Market & Risk Dashboard")
st.caption(
    f"{len(assets)} ETFs vs {bench}, {r.index.min():%d %b %Y} – {r.index.max():%d %b %Y} "
    f"({len(r):,} trading days). Prices are adjusted for dividends and splits. "
    f"Risk-free rate: {rf_label}."
)
if prices_stale_reason:
    st.warning(
        f"Showing saved prices up to {all_prices.index.max():%d %b %Y}: fresh prices couldn't be "
        f"downloaded from Yahoo Finance. Try **Refresh data from Yahoo** later.\n\n"
        f"Details: `{prices_stale_reason}`"
    )
if rf_fallback_reason:
    st.warning(
        f"Couldn't load the 13-week T-bill rate ({config.RF_TICKER}), so a constant "
        f"{config.RF_FALLBACK_ANNUAL:.2%} annual rate is being used instead. Sharpe, Sortino "
        f"and alpha are affected. Try **Refresh data from Yahoo**, or choose a constant rate "
        f"in the sidebar.\n\nDetails: `{rf_fallback_reason}`"
    )

tab_over, tab_risk, tab_bench, tab_corr, tab_ans = st.tabs(
    ["Overview", "Risk", "Benchmark", "Correlations", "Answers"]
)

# ---------- Overview ----------
with tab_over:
    best_ret = asset_summary["Total return"].idxmax()
    worst_dd = asset_summary["Max drawdown"].idxmin()
    best_sh = asset_summary["Sharpe"].idxmax()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Highest return", best_ret, f"{asset_summary.loc[best_ret, 'Total return']:.0%} total")
    c2.metric("Worst drawdown", worst_dd, f"{asset_summary.loc[worst_dd, 'Max drawdown']:.1%}", delta_color="off")
    c3.metric("Best Sharpe", best_sh, f"{asset_summary.loc[best_sh, 'Sharpe']:.2f}")
    c4.metric(f"{bench} total return", f"{summary.loc[bench, 'Total return']:.0%}",
              f"Sharpe {summary.loc[bench, 'Sharpe']:.2f}", delta_color="off")

    st.plotly_chart(line_chart(metrics.cumulative_returns(r), "Cumulative return (growth of $1 − 1)"),
                    width="stretch")

    st.subheader("Summary table")
    show = summary[["Total return", "CAGR", "Volatility", "Sharpe", "Sortino", "Max drawdown",
                    "DD peak", "DD trough", "DD recovery"]].copy()
    for c in ["DD peak", "DD trough", "DD recovery"]:
        show[c] = show[c].map(
            lambda x: pd.Timestamp(x).strftime("%Y-%m-%d") if x is not None and x == x else "not recovered"
        )
    st.dataframe(
        show.style.format({c: "{:.1%}" for c in ["Total return", "CAGR", "Volatility", "Max drawdown"]}
                          | {"Sharpe": "{:.2f}", "Sortino": "{:.2f}"})
        .background_gradient(subset=["Sharpe"], cmap="Greens")
        .background_gradient(subset=["Max drawdown"], cmap="Reds_r"),
        width="stretch",
    )
    st.download_button("Download summary (CSV)", summary.to_csv().encode(), "summary.csv", "text/csv")

# ---------- Risk ----------
with tab_risk:
    st.plotly_chart(line_chart(metrics.drawdown_series(r), "Drawdown from previous peak (underwater chart)"),
                    width="stretch")
    left, right = st.columns(2)
    with left:
        sc = summary[["CAGR", "Volatility", "Sharpe"]].reset_index(names="Ticker")
        sc["size"] = sc["Sharpe"].clip(lower=0.05)
        fig = px.scatter(sc, x="Volatility", y="CAGR", text="Ticker", size="size", color="Ticker",
                         color_discrete_map=COLORS, size_max=40,
                         title="Risk vs return (bubble size = Sharpe)")
        fig.update_traces(textposition="top center")
        fig.update_layout(xaxis_tickformat=PCT, yaxis_tickformat=PCT, showlegend=False, height=430)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.plotly_chart(line_chart(metrics.rolling_volatility(r, window),
                                   f"Rolling {window}-day annualised volatility"),
                        width="stretch")

# ---------- Benchmark ----------
with tab_bench:
    bt = asset_summary[["Beta", "Alpha", "Tracking error", "Info ratio", "Corr vs bench", "CAGR"]].copy()
    bt["Excess CAGR vs SPY"] = bt["CAGR"] - float(summary.loc[bench, "CAGR"])
    st.dataframe(
        bt.drop(columns="CAGR").style.format({"Beta": "{:.2f}", "Alpha": "{:+.1%}", "Tracking error": "{:.1%}",
                                              "Info ratio": "{:+.2f}", "Corr vs bench": "{:+.2f}",
                                              "Excess CAGR vs SPY": "{:+.1%}"}),
        width="stretch",
    )
    st.caption("Beta and alpha use returns above the risk-free rate; alpha is annualised Jensen's alpha. "
               "Info ratio = annualised active return ÷ tracking error.")
    st.plotly_chart(line_chart(metrics.rolling_beta(r, bench, window, rf), f"Rolling {window}-day beta vs {bench}",
                               yfmt=".2f"), width="stretch")
    rel = (metrics.wealth_index(r[assets]).div(metrics.wealth_index(r[bench]), axis=0)) - 1
    st.plotly_chart(line_chart(rel, f"Relative performance vs {bench} (above 0 = beating the benchmark)"),
                    width="stretch")

# ---------- Correlations ----------
with tab_corr:
    st.plotly_chart(heatmap(metrics.correlation_matrix(r), "Full-period correlation of daily returns"),
                    width="stretch")

    method = st.radio("Stress definition",
                      ["Named crisis windows", f"SPY drawdown worse than {threshold:.0%}"], horizontal=True)
    mask = named_mask if method.startswith("Named") else dd_mask
    rc = stress.regime_correlations(r, mask)
    if rc["n_stress"] < 10:
        st.warning(f"Only {rc['n_stress']} stress days in this range, too few to compare correlations.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Average pairwise correlation: calm", f"{stress.avg_pairwise_corr(rc['calm']):.2f}",
                  f"{rc['n_calm']} days", delta_color="off")
        m2.metric("Average pairwise correlation: stress", f"{stress.avg_pairwise_corr(rc['stress']):.2f}",
                  f"{rc['n_stress']} days", delta_color="off")
        m3.metric("Change", f"{stress.avg_pairwise_corr(rc['stress']) - stress.avg_pairwise_corr(rc['calm']):+.2f}")
        a, b, c = st.columns(3)
        a.plotly_chart(heatmap(rc["calm"], "Calm"), width="stretch")
        b.plotly_chart(heatmap(rc["stress"], "Stress"), width="stretch")
        c.plotly_chart(heatmap(rc["diff"], "Stress minus calm", zrange=(-0.6, 0.6)), width="stretch")

    st.subheader(f"Correlation with {bench} in each crisis window")
    st.dataframe(stress.per_window_corr_vs_bench(r, config.STRESS_WINDOWS, bench)
                 .style.format("{:+.2f}").background_gradient(cmap="RdBu_r", vmin=-1, vmax=1),
                 width="stretch")

    st.plotly_chart(line_chart(metrics.rolling_correlation(r, bench, window),
                               f"Rolling {window}-day correlation with {bench} (shaded = stress)",
                               yfmt=".1f", shade=stress.mask_to_periods(mask)),
                    width="stretch")

# ---------- Answers ----------
with tab_ans:
    st.subheader("1. Which asset produced the highest return?")
    st.markdown(insights.q1_highest_return(summary, bench))
    st.subheader("2. Which one experienced the worst drawdown?")
    st.markdown(insights.q2_worst_drawdown(asset_summary))
    st.subheader("3. Did the highest-return asset also have the best risk-adjusted performance?")
    st.markdown(insights.q3_return_vs_sharpe(asset_summary))
    st.subheader("4. How did correlations change during periods of market stress?")
    st.markdown("**Named crisis windows:** " + ", ".join(
        f"{k} ({v[0]} to {v[1]})" for k, v in config.STRESS_WINDOWS.items()))
    st.markdown(insights.q4_stress_correlations(r, named_mask, bench, config.STRESS_WINDOWS, "named crisis windows"))
    st.markdown("---")
    st.markdown(insights.q4_stress_correlations(r, dd_mask, bench, config.STRESS_WINDOWS,
                                                f"SPY drawdown worse than {threshold:.0%}"))
    st.caption("All answers are computed from the selected assets, dates and settings. "
               "Change the sidebar to update them.")
