import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics  # noqa: E402
import stress  # noqa: E402

IDX = pd.bdate_range("2020-01-01", periods=252)


def test_constant_return_zero_vol_and_known_cagr():
    r = pd.Series(0.001, index=IDX)
    assert metrics.annualised_volatility(r) == pytest.approx(0.0, abs=1e-12)
    assert metrics.total_return(r) == pytest.approx(1.001 ** 252 - 1)
    assert metrics.cagr(r) == pytest.approx(1.001 ** 252 - 1)  # exactly one year


def test_cumulative_returns_matches_price_path():
    prices = pd.DataFrame({"A": [100, 110, 99, 121]}, index=IDX[:4], dtype=float)
    r = metrics.daily_returns(prices)
    cum = metrics.cumulative_returns(r)
    assert cum["A"].iloc[-1] == pytest.approx(0.21)


def test_max_drawdown_halving_and_recovery():
    prices = pd.Series([100, 80, 50, 75, 100, 105], index=IDX[:6], dtype=float)
    r = prices.pct_change().dropna()
    mdd = metrics.max_drawdown(r)
    assert mdd["max_drawdown"] == pytest.approx(-0.5)
    assert mdd["trough"] == IDX[2]
    assert mdd["recovery"] == IDX[4]


def test_max_drawdown_not_recovered():
    prices = pd.Series([100, 120, 60, 90], index=IDX[:4], dtype=float)
    mdd = metrics.max_drawdown(prices.pct_change().dropna())
    assert mdd["max_drawdown"] == pytest.approx(-0.5)
    assert mdd["peak"] == IDX[1]
    assert mdd["recovery"] is None


def test_sharpe_hand_calculation():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.003], index=IDX[:5])
    rf = 0.0001
    ex = np.array(r) - rf
    expected = ex.mean() / ex.std(ddof=1) * np.sqrt(252)
    assert metrics.sharpe_ratio(r, rf) == pytest.approx(expected)
    # Series risk-free gives the same result as a constant
    assert metrics.sharpe_ratio(r, pd.Series(rf, index=r.index)) == pytest.approx(expected)


def test_correlation_perfect_and_inverse():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 0.01, 252), index=IDX)
    df = pd.DataFrame({"A": a, "B": 2 * a + 0.001, "C": -a})
    corr = metrics.correlation_matrix(df)
    assert corr.loc["A", "B"] == pytest.approx(1.0)
    assert corr.loc["A", "C"] == pytest.approx(-1.0)


def test_beta_alpha_against_self_and_levered():
    rng = np.random.default_rng(1)
    m = pd.Series(rng.normal(0.0005, 0.01, 252), index=IDX)
    assert metrics.beta(m, m) == pytest.approx(1.0)
    assert metrics.alpha(m, m) == pytest.approx(0.0, abs=1e-12)
    assert metrics.beta(1.5 * m, m) == pytest.approx(1.5)
    assert metrics.tracking_error(m, m) == pytest.approx(0.0)


def test_regime_correlations_and_mask_periods():
    mask = pd.Series([False, True, True, False, True], index=IDX[:5])
    assert stress.mask_to_periods(mask) == [(IDX[1], IDX[2]), (IDX[4], IDX[4])]

    bench = pd.Series([0.0, -0.06, -0.06, 0.2], index=IDX[:4])
    dd_mask = stress.drawdown_mask(bench, -0.10)
    assert dd_mask.tolist() == [False, False, True, False]


def test_summary_table_shape():
    rng = np.random.default_rng(2)
    r = pd.DataFrame(rng.normal(0.0004, 0.01, (252, 3)), index=IDX, columns=["A", "B", "SPY"])
    s = metrics.summary_table(r, 0.0, "SPY")
    assert list(s.index) == ["A", "B", "SPY"]
    assert {"CAGR", "Sharpe", "Max drawdown", "Beta"}.issubset(s.columns)
    assert s.loc["SPY", "Beta"] == pytest.approx(1.0)
