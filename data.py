"""Price and risk-free data: download from Yahoo Finance with a local CSV cache."""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config


def _cache_is_fresh(path: Path) -> bool:
    if not path.exists():
        return False
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    return age_hours < config.CACHE_MAX_AGE_HOURS


def _download_close(tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    import tempfile

    import yfinance as yf

    # yfinance keeps a SQLite timezone cache; with threads (and OneDrive syncing) it can
    # report "database is locked". Keep it in a local temp dir and download serially.
    cache_dir = Path(tempfile.gettempdir()) / "quant_dashboard_yf_cache"
    cache_dir.mkdir(exist_ok=True)
    yf.set_tz_cache_location(str(cache_dir))

    close = None
    for _attempt in range(2):
        raw = yf.download(
            tickers, start=start, end=end, auto_adjust=True, progress=False,
            group_by="column", threads=False,
        )
        if raw is not None and not raw.empty:
            close = raw["Close"]
            if isinstance(close, pd.Series):  # single ticker
                close = close.to_frame(tickers[0])
            missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
            if not missing:
                break
        time.sleep(2)
    else:
        raise RuntimeError(f"Download failed or incomplete for {tickers}")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


def load_prices(
    tickers: list[str] | None = None,
    start: str = config.START_DATE,
    end: str | None = config.END_DATE,
    refresh: bool = False,
) -> pd.DataFrame:
    """Adjusted close prices (dividends included), aligned on common dates."""
    tickers = list(tickers or config.ALL_TICKERS)
    config.DATA_DIR.mkdir(exist_ok=True)
    cache = config.DATA_DIR / "prices.csv"

    prices = None
    if not refresh and _cache_is_fresh(cache):
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(tickers).issubset(cached.columns) and cached.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=7):
            prices = cached
    if prices is None:
        prices = _download_close(sorted(set(tickers) | set(config.ALL_TICKERS)), config.START_DATE, None)
        prices.to_csv(cache)

    prices = prices.loc[prices.index >= pd.Timestamp(start)]
    if end:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]
    return prices[tickers].dropna(how="any")


def load_risk_free_with_status(
    index: pd.DatetimeIndex, refresh: bool = False
) -> tuple[pd.Series, str | None]:
    """Daily risk-free rate from the 13-week T-bill (^IRX), aligned to `index`.

    Returns `(rf, fallback_reason)`. If the T-bill data can't be loaded, `rf` is the
    constant `config.RF_FALLBACK_ANNUAL` rate and `fallback_reason` says why;
    otherwise `fallback_reason` is None.
    """
    config.DATA_DIR.mkdir(exist_ok=True)
    cache = config.DATA_DIR / "rf.csv"
    try:
        if not refresh and _cache_is_fresh(cache):
            irx = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            irx = _download_close([config.RF_TICKER], config.START_DATE, None).iloc[:, 0]
            irx.to_frame("IRX").to_csv(cache)
        annual = irx.reindex(index, method="ffill").ffill().bfill() / 100.0
        if annual.isna().all():
            raise RuntimeError(f"empty {config.RF_TICKER} series")
    except Exception as exc:
        return constant_risk_free(index, config.RF_FALLBACK_ANNUAL), f"{type(exc).__name__}: {exc}"
    daily = (1 + annual) ** (1 / config.TRADING_DAYS) - 1
    daily.name = "rf"
    return daily, None


def load_risk_free(index: pd.DatetimeIndex, refresh: bool = False) -> pd.Series:
    """Daily risk-free rate from the 13-week T-bill (^IRX), aligned to `index`.

    Falls back to a constant annual rate, with a warning, if the data can't be loaded.
    """
    rf, reason = load_risk_free_with_status(index, refresh)
    if reason is not None:
        warnings.warn(
            f"Could not load {config.RF_TICKER} ({reason}); using a constant "
            f"{config.RF_FALLBACK_ANNUAL:.2%} annual risk-free rate instead.",
            stacklevel=2,
        )
    return rf


def constant_risk_free(index: pd.DatetimeIndex, annual_rate: float) -> pd.Series:
    daily = (1 + annual_rate) ** (1 / config.TRADING_DAYS) - 1
    return pd.Series(np.full(len(index), daily), index=index, name="rf")
