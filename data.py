"""Price and risk-free data: download from Yahoo Finance with a local CSV cache."""
from __future__ import annotations

import json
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


def _meta_path(path: Path) -> Path:
    return path.with_suffix(".meta.json")


def _covered_start(path: Path, cached: pd.DataFrame) -> pd.Timestamp:
    """Earliest date the cached download asked for.

    This can be earlier than the first row when Yahoo has no older data (a fund's
    launch date), which stops that from looking like a cache miss on every call.
    Caches written before the metadata existed fall back to their first row.
    """
    try:
        return pd.Timestamp(json.loads(_meta_path(path).read_text())["start"])
    except (OSError, ValueError, KeyError):
        return cached.index.min()


def _write_cache(path: Path, df: pd.DataFrame, start: pd.Timestamp) -> None:
    df.to_csv(path)
    _meta_path(path).write_text(json.dumps({"start": f"{start:%Y-%m-%d}"}))


def _covers(path: Path, cached: pd.DataFrame, start: pd.Timestamp) -> bool:
    # A week of slack: the first trading day can fall a few days after a requested start
    return _covered_start(path, cached) <= start + pd.Timedelta(days=7)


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


def load_prices_with_status(
    tickers: list[str] | None = None,
    start: str = config.START_DATE,
    end: str | None = config.END_DATE,
    refresh: bool = False,
) -> tuple[pd.DataFrame, str | None]:
    """Adjusted close prices (dividends included), aligned on common dates.

    Returns `(prices, stale_reason)`. If a download is needed but fails and saved
    prices exist, the saved prices are returned and `stale_reason` says why;
    otherwise `stale_reason` is None. With no usable saved prices, the error is raised.

    `start` may be earlier than `config.START_DATE`; the cache is extended back to it.
    """
    tickers = list(tickers or config.ALL_TICKERS)
    start_ts = pd.Timestamp(start)
    config.DATA_DIR.mkdir(exist_ok=True)
    cache = config.DATA_DIR / "prices.csv"

    # Always cache at least back to START_DATE, so a later request still hits it
    fetch_start = min(start_ts, pd.Timestamp(config.START_DATE))
    cached = pd.read_csv(cache, index_col=0, parse_dates=True) if cache.exists() else None
    has_tickers = cached is not None and set(tickers).issubset(cached.columns)
    prices, stale_reason = None, None
    if not refresh and has_tickers and _cache_is_fresh(cache) and _covers(cache, cached, start_ts):
        prices = cached
    if prices is None:
        if cached is not None:  # re-downloading: don't lose history the cache already had
            fetch_start = min(fetch_start, _covered_start(cache, cached))
        try:
            prices = _download_close(
                sorted(set(tickers) | set(config.ALL_TICKERS)), f"{fetch_start:%Y-%m-%d}", None
            )
            _write_cache(cache, prices, fetch_start)
        except Exception as exc:
            if not has_tickers:
                raise
            prices = cached
            stale_reason = f"{type(exc).__name__}: {exc}"

    prices = prices.loc[prices.index >= start_ts]
    if end:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]
    return prices[tickers].dropna(how="any"), stale_reason


def load_prices(
    tickers: list[str] | None = None,
    start: str = config.START_DATE,
    end: str | None = config.END_DATE,
    refresh: bool = False,
) -> pd.DataFrame:
    """Adjusted close prices (dividends included), aligned on common dates.

    If a download fails, saved prices are used with a warning. `start` may be
    earlier than `config.START_DATE`; the cache is extended back to it.
    """
    prices, stale_reason = load_prices_with_status(tickers, start, end, refresh)
    if stale_reason is not None:
        warnings.warn(
            f"Could not download fresh prices ({stale_reason}); using saved prices up to "
            f"{prices.index.max():%Y-%m-%d}.",
            stacklevel=2,
        )
    return prices


def load_risk_free_with_status(
    index: pd.DatetimeIndex, refresh: bool = False
) -> tuple[pd.Series, str | None]:
    """Daily risk-free rate from the 13-week T-bill (^IRX), aligned to `index`.

    Returns `(rf, fallback_reason)`. If a download fails, saved T-bill data is used
    (the last rate carried forward). If there's no saved data either, `rf` is the
    constant `config.RF_FALLBACK_ANNUAL` rate and `fallback_reason` says why;
    otherwise `fallback_reason` is None.
    """
    config.DATA_DIR.mkdir(exist_ok=True)
    cache = config.DATA_DIR / "rf.csv"
    # Download back to the first date needed, so early dates get real rates, not a back-fill
    fetch_start = min(pd.Timestamp(config.START_DATE), index.min()) if len(index) else pd.Timestamp(config.START_DATE)
    try:
        cached = pd.read_csv(cache, index_col=0, parse_dates=True) if cache.exists() else None
        irx = None
        if not refresh and cached is not None and _cache_is_fresh(cache) and _covers(cache, cached, fetch_start):
            irx = cached.iloc[:, 0]
        if irx is None:
            if cached is not None:
                fetch_start = min(fetch_start, _covered_start(cache, cached))
            try:
                irx = _download_close([config.RF_TICKER], f"{fetch_start:%Y-%m-%d}", None).iloc[:, 0]
                _write_cache(cache, irx.to_frame("IRX"), fetch_start)
            except Exception:
                if cached is None or cached.empty:
                    raise
                irx = cached.iloc[:, 0]  # saved T-bill data beats a made-up constant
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
