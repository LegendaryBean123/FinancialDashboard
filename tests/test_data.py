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


# ---------- start dates before config.START_DATE ----------

INCEPTION = pd.Timestamp("2010-01-04")  # pretend Yahoo has no data before this


@pytest.fixture
def history(empty_data_dir, monkeypatch):
    """Fake download that honours `start` (from INCEPTION at the earliest); records (tickers, start)."""
    calls = []

    def fake(tickers, start, end):
        calls.append((list(tickers), pd.Timestamp(start)))
        idx = pd.bdate_range(max(pd.Timestamp(start), INCEPTION), "2016-03-31")
        return pd.DataFrame({t: 100.0 for t in tickers}, index=idx)

    monkeypatch.setattr(data, "_download_close", fake)
    return calls


def test_pre_2016_start_downloads_earlier_history_once(history):
    prices = data.load_prices(["SPY"], start="2012-01-02")
    assert history[0][1] == pd.Timestamp("2012-01-02")
    assert prices.index.min() == pd.Timestamp("2012-01-02")

    again = data.load_prices(["SPY"], start="2012-01-02")
    later = data.load_prices(["SPY"], start="2016-01-01")  # the cache still serves the default range
    assert len(history) == 1
    assert again.index.min() == pd.Timestamp("2012-01-02")
    assert later.index.min() == pd.Timestamp("2016-01-01")


def test_start_before_any_data_exists_is_not_a_cache_miss(history):
    prices = data.load_prices(["SPY"], start="2000-01-03")
    assert prices.index.min() == INCEPTION  # as far back as the data goes
    data.load_prices(["SPY"], start="2000-01-03")
    assert len(history) == 1


def test_new_ticker_keeps_earlier_history(history):
    data.load_prices(["SPY"], start="2012-01-02")
    prices = data.load_prices(["SPY", "XYZ"], start="2016-01-01")
    assert history[1][1] == pd.Timestamp("2012-01-02")  # re-download reached back as far as before
    assert prices.index.min() == pd.Timestamp("2016-01-01")
    data.load_prices(["XYZ"], start="2012-01-02")
    assert len(history) == 2


def test_cache_without_metadata_still_used(history, empty_data_dir):
    """The committed snapshot has no .meta.json: fall back to its first row."""
    idx = pd.bdate_range("2016-01-04", periods=30)
    pd.DataFrame({t: 100.0 for t in config.ALL_TICKERS}, index=idx).to_csv(empty_data_dir / "prices.csv")
    data.load_prices(["SPY"], start="2016-01-01")
    assert history == []
    data.load_prices(["SPY"], start="2012-01-02")
    assert len(history) == 1


def test_risk_free_downloads_back_to_index_start(empty_data_dir, monkeypatch):
    starts = []

    def fake(tickers, start, end):
        starts.append(pd.Timestamp(start))
        idx = pd.bdate_range(start, "2016-03-31")
        rate = [1.0 if d.year < 2016 else 5.0 for d in idx]  # 1% before 2016, 5% after
        return pd.DataFrame({config.RF_TICKER: rate}, index=idx)

    monkeypatch.setattr(data, "_download_close", fake)
    idx = pd.bdate_range("2012-01-02", "2016-03-31")
    rf, reason = data.load_risk_free_with_status(idx)
    assert reason is None
    assert starts == [pd.Timestamp("2012-01-02")]
    # Early dates get the real 2012 rate, not the 2016 rate back-filled
    assert rf.loc["2012-06-01"] == pytest.approx(1.01 ** (1 / config.TRADING_DAYS) - 1)

    data.load_risk_free_with_status(idx)
    assert len(starts) == 1


# ---------- saved data when a download fails ----------


def _offline(*args, **kwargs):
    raise RuntimeError("Too Many Requests")


def _save_prices(folder, periods=30):
    idx = pd.bdate_range("2016-01-04", periods=periods)
    pd.DataFrame({t: 100.0 for t in config.ALL_TICKERS}, index=idx).to_csv(folder / "prices.csv")
    return idx


@pytest.mark.parametrize("refresh", [False, True])
def test_prices_fall_back_to_saved_when_download_fails(empty_data_dir, monkeypatch, refresh):
    idx = _save_prices(empty_data_dir)
    monkeypatch.setattr(config, "CACHE_MAX_AGE_HOURS", 0)  # saved prices are out of date
    monkeypatch.setattr(data, "_download_close", _offline)

    prices, reason = data.load_prices_with_status(["SPY"], start="2016-01-01", refresh=refresh)
    assert prices.index.max() == idx[-1]
    assert "Too Many Requests" in reason

    with pytest.warns(UserWarning, match="using saved prices up to"):
        data.load_prices(["SPY"], start="2016-01-01", refresh=refresh)


def test_prices_raise_when_download_fails_and_nothing_saved(empty_data_dir, monkeypatch):
    monkeypatch.setattr(data, "_download_close", _offline)
    with pytest.raises(RuntimeError, match="Too Many Requests"):
        data.load_prices_with_status(["SPY"], start="2016-01-01")


def test_prices_raise_when_saved_data_lacks_ticker(empty_data_dir, monkeypatch):
    _save_prices(empty_data_dir)
    monkeypatch.setattr(data, "_download_close", _offline)
    with pytest.raises(RuntimeError):
        data.load_prices_with_status(["XYZ"], start="2016-01-01")


def test_fresh_download_has_no_stale_reason(downloads):
    _, reason = data.load_prices_with_status(["SPY"], start="2016-01-01")
    assert reason is None


def test_risk_free_uses_saved_tbill_data_when_download_fails(empty_data_dir, monkeypatch):
    pd.DataFrame({"IRX": 5.0}, index=IDX).to_csv(empty_data_dir / "rf.csv")
    monkeypatch.setattr(config, "CACHE_MAX_AGE_HOURS", 0)
    monkeypatch.setattr(data, "_download_close", _offline)

    later = pd.bdate_range(IDX[0], periods=15)  # runs past the saved data: last rate carried forward
    rf, reason = data.load_risk_free_with_status(later)
    assert reason is None
    assert rf.iloc[-1] == pytest.approx(1.05 ** (1 / config.TRADING_DAYS) - 1)
