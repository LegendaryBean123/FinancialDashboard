import pandas as pd
import pytest

import config
import data

IDX = pd.bdate_range("2020-01-01", periods=10)


@pytest.fixture
def empty_data_dir(tmp_path, monkeypatch):
    """Point the cache at an empty temp folder so nothing is read from data/."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return tmp_path


def test_risk_free_falls_back_with_reason(empty_data_dir, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(data, "_download_close", fail)
    rf, reason = data.load_risk_free_with_status(IDX)

    expected = data.constant_risk_free(IDX, config.RF_FALLBACK_ANNUAL)
    pd.testing.assert_series_equal(rf, expected)
    assert reason is not None and "network down" in reason


def test_load_risk_free_warns_on_fallback(empty_data_dir, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(data, "_download_close", fail)
    with pytest.warns(UserWarning, match="constant"):
        rf = data.load_risk_free(IDX)
    assert len(rf) == len(IDX)


def test_risk_free_from_tbill_has_no_reason(empty_data_dir, monkeypatch):
    # ^IRX is quoted in annual percent: 5.0 means 5% a year
    irx = pd.DataFrame({config.RF_TICKER: 5.0}, index=IDX)
    monkeypatch.setattr(data, "_download_close", lambda *a, **k: irx)
    rf, reason = data.load_risk_free_with_status(IDX)

    assert reason is None
    assert rf.iloc[0] == pytest.approx(1.05 ** (1 / config.TRADING_DAYS) - 1)
    assert (empty_data_dir / "rf.csv").exists()


def test_constant_risk_free_compounds_to_annual_rate():
    rf = data.constant_risk_free(IDX, 0.05)
    assert rf.name == "rf"
    assert (1 + rf.iloc[0]) ** config.TRADING_DAYS == pytest.approx(1.05)


# ---------- load_prices ----------

PRICE_IDX = pd.bdate_range("2016-01-04", periods=30)


def _fake_prices(tickers):
    return pd.DataFrame({t: 100.0 + i for i, t in enumerate(tickers)}, index=PRICE_IDX)


@pytest.fixture
def downloads(empty_data_dir, monkeypatch):
    """Replace the network download; record each call's tickers."""
    calls = []

    def fake(tickers, start, end):
        calls.append(list(tickers))
        return _fake_prices(tickers)

    monkeypatch.setattr(data, "_download_close", fake)
    return calls


def test_load_prices_downloads_then_uses_cache(downloads, empty_data_dir):
    first = data.load_prices(["QQQ", "SPY"], start="2016-01-01")
    assert list(first.columns) == ["QQQ", "SPY"]
    assert (empty_data_dir / "prices.csv").exists()
    # Always downloads the full default universe, so the cache serves any selection
    assert set(downloads[0]) == set(config.ALL_TICKERS)

    second = data.load_prices(["TLT"], start="2016-01-01")
    assert len(downloads) == 1
    assert list(second.columns) == ["TLT"]


def test_load_prices_refresh_forces_download(downloads):
    data.load_prices(["SPY"], start="2016-01-01")
    data.load_prices(["SPY"], start="2016-01-01", refresh=True)
    assert len(downloads) == 2


def test_load_prices_unknown_ticker_triggers_download(downloads):
    data.load_prices(["SPY"], start="2016-01-01")
    prices = data.load_prices(["SPY", "XYZ"], start="2016-01-01")
    assert len(downloads) == 2
    assert "XYZ" in downloads[1]
    assert list(prices.columns) == ["SPY", "XYZ"]


def test_load_prices_stale_cache_triggers_download(downloads, monkeypatch):
    data.load_prices(["SPY"], start="2016-01-01")
    monkeypatch.setattr(config, "CACHE_MAX_AGE_HOURS", 0)
    data.load_prices(["SPY"], start="2016-01-01")
    assert len(downloads) == 2


def test_load_prices_date_filter(downloads):
    prices = data.load_prices(["SPY"], start="2016-01-11", end="2016-01-15")
    assert prices.index.min() == pd.Timestamp("2016-01-11")
    assert prices.index.max() == pd.Timestamp("2016-01-15")
    assert len(prices) == 5
