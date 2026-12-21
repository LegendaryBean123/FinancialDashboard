import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import data  # noqa: E402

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
