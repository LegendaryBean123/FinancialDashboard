"""Return and risk metrics in pure pandas/numpy (no UI code here).

Conventions: `r` is a DataFrame (columns = tickers) or Series of simple daily returns;
`rf` is a Series of daily risk-free returns on the same index (or a float).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import TRADING_DAYS


def daily_returns(prices: pd.DataFrame, log: bool = False) -> pd.DataFrame:
    if log:
        return np.log(prices).diff().dropna(how="all")
    return prices.pct_change().dropna(how="all")


def wealth_index(r):
    return (1 + r).cumprod()


def cumulative_returns(r):
    return wealth_index(r) - 1


def total_return(r):
    return (1 + r).prod() - 1


def cagr(r, periods: int = TRADING_DAYS):
    n = len(r)
    return (1 + total_return(r)) ** (periods / n) - 1


def annualised_volatility(r, periods: int = TRADING_DAYS):
    return r.std() * np.sqrt(periods)


def drawdown_series(r):
    w = wealth_index(r)
    return w / w.cummax() - 1


def max_drawdown(r: pd.Series, start: pd.Timestamp | None = None) -> dict:
    """Worst peak-to-trough fall, with peak, trough and recovery dates.

    `start` is the date of the price the first return is measured from (the first
    row of the price data). A fall on the first day is measured from it, so it can
    be the peak. If not given, the business day before the first return is used.
    """
    w = wealth_index(r)
    if start is None or pd.Timestamp(start) >= w.index[0]:
        start = w.index[0] - pd.offsets.BDay(1)
    # Include a starting value of 1 so a fall on day one counts as a drawdown
    w = pd.concat([pd.Series([1.0], index=[pd.Timestamp(start)]), w])
    dd = w / w.cummax() - 1
    trough = dd.idxmin()
    peak = w.loc[:trough].idxmax()
    after = w.loc[trough:]
    recovered = after[after >= w.loc[peak]]
    recovery = recovered.index[0] if len(recovered) else None
    return {
        "max_drawdown": float(dd.min()),
        "peak": peak,
        "trough": trough,
        "recovery": recovery,
        "days_peak_to_trough": int((trough - peak).days),
        "days_to_recover": int((recovery - trough).days) if recovery is not None else None,
    }


def _excess(r, rf):
    if isinstance(rf, pd.Series):
        rf = rf.reindex(r.index).fillna(0.0)
        return r.sub(rf, axis=0) if isinstance(r, pd.DataFrame) else r - rf
    return r - rf


def sharpe_ratio(r, rf=0.0, periods: int = TRADING_DAYS):
    ex = _excess(r, rf)
    return ex.mean() / ex.std() * np.sqrt(periods)


def sortino_ratio(r, rf=0.0, periods: int = TRADING_DAYS):
    ex = _excess(r, rf)
    downside = np.sqrt((ex.clip(upper=0) ** 2).mean())
    return ex.mean() / downside * np.sqrt(periods)


def beta(r: pd.Series, bench: pd.Series, rf=0.0) -> float:
    """CAPM beta: slope of the asset's excess returns on the benchmark's."""
    df = pd.concat([_excess(r, rf), _excess(bench, rf)], axis=1).dropna()
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1], ddof=1)
    return float(cov[0, 1] / cov[1, 1])


def alpha(r: pd.Series, bench: pd.Series, rf=0.0, periods: int = TRADING_DAYS) -> float:
    """Annualised Jensen's alpha: mean(ex_i - beta * ex_m) * periods."""
    ex_i, ex_m = _excess(r, rf), _excess(bench, rf)
    b = beta(r, bench, rf)
    return float((ex_i - b * ex_m).mean() * periods)


def tracking_error(r: pd.Series, bench: pd.Series, periods: int = TRADING_DAYS) -> float:
    return float((r - bench).std() * np.sqrt(periods))


def information_ratio(r: pd.Series, bench: pd.Series, periods: int = TRADING_DAYS) -> float:
    active = r - bench
    te = active.std()
    return float(active.mean() / te * np.sqrt(periods)) if te > 0 else np.nan


def correlation_matrix(r: pd.DataFrame) -> pd.DataFrame:
    return r.corr()


def rolling_correlation(r: pd.DataFrame, base: str, window: int = 60) -> pd.DataFrame:
    others = r.drop(columns=[base])
    return others.rolling(window).corr(r[base]).dropna(how="all")


def rolling_volatility(r: pd.DataFrame, window: int = 60, periods: int = TRADING_DAYS):
    return r.rolling(window).std().mul(np.sqrt(periods)).dropna(how="all")


def rolling_beta(r: pd.DataFrame, base: str, window: int = 60, rf=0.0) -> pd.DataFrame:
    """Rolling CAPM beta of each column on `base`, using excess returns like `beta()`."""
    ex = _excess(r, rf)
    others = ex.drop(columns=[base])
    cov = others.rolling(window).cov(ex[base])
    var = ex[base].rolling(window).var()
    return cov.div(var, axis=0).dropna(how="all")


def summary_table(r: pd.DataFrame, rf, bench: str, start: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per ticker. Ratio columns are float, drawdown dates are datetime (NaT = not recovered).

    `start` is the first price date, passed on to `max_drawdown`.
    """
    rows = {}
    for t in r.columns:
        s = r[t]
        mdd = max_drawdown(s, start)
        row = {
            "Total return": total_return(s),
            "CAGR": cagr(s),
            "Volatility": annualised_volatility(s),
            "Sharpe": sharpe_ratio(s, rf),
            "Sortino": sortino_ratio(s, rf),
            "Max drawdown": mdd["max_drawdown"],
            "DD peak": mdd["peak"],
            "DD trough": mdd["trough"],
            "DD recovery": mdd["recovery"],
        }
        if bench in r.columns:
            b = r[bench]
            row.update({
                "Beta": beta(s, b, rf),
                "Alpha": alpha(s, b, rf),
                "Tracking error": tracking_error(s, b),
                "Info ratio": information_ratio(s, b) if t != bench else np.nan,
                "Corr vs bench": float(s.corr(b)),
            })
        rows[t] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    for c in ("DD peak", "DD trough", "DD recovery"):
        table[c] = pd.to_datetime(table[c])
    return table
