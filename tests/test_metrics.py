import numpy as np
import pandas as pd
import pytest

import metrics
import stress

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


def test_daily_returns_simple_and_log():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]}, index=IDX[:3])
    simple = metrics.daily_returns(prices)
    log = metrics.daily_returns(prices, log=True)
    assert simple["A"].tolist() == pytest.approx([0.10, -0.10])
    assert log["A"].tolist() == pytest.approx([np.log(1.1), np.log(0.9)])


def test_cagr_over_two_years():
    idx = pd.bdate_range("2020-01-01", periods=504)
    r = pd.Series(0.0005, index=idx)
    assert metrics.cagr(r) == pytest.approx(1.0005**252 - 1)


def test_max_drawdown_day_counts():
    prices = pd.Series([100, 80, 50, 75, 100, 105], index=IDX[:6], dtype=float)
    mdd = metrics.max_drawdown(prices.pct_change().dropna())
    assert mdd["peak"] == IDX[0]
    assert mdd["days_peak_to_trough"] == (IDX[2] - IDX[0]).days
    assert mdd["days_to_recover"] == (IDX[4] - IDX[2]).days


def test_sortino_hand_calculation():
    r = pd.Series([0.01, -0.02, 0.015, -0.005, 0.0], index=IDX[:5])
    rf = 0.0001
    ex = np.array(r) - rf
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    expected = ex.mean() / downside * np.sqrt(252)
    assert metrics.sortino_ratio(r, rf) == pytest.approx(expected)


def test_sortino_beats_sharpe_when_volatility_is_upside():
    # Same mean, but r_up's volatility comes from big gains, not losses
    r_up = pd.Series([0.05, -0.01, -0.01, -0.01, -0.01] * 50, index=IDX[:250])
    assert metrics.sortino_ratio(r_up) > metrics.sharpe_ratio(r_up)


def test_information_ratio():
    rng = np.random.default_rng(3)
    b = pd.Series(rng.normal(0.0004, 0.01, 252), index=IDX)
    active = pd.Series(rng.normal(0.0002, 0.002, 252), index=IDX)
    expected = active.mean() / active.std() * np.sqrt(252)
    assert metrics.information_ratio(b + active, b) == pytest.approx(expected)
    assert np.isnan(metrics.information_ratio(b, b))


def test_alpha_of_constant_outperformance():
    rng = np.random.default_rng(4)
    m = pd.Series(rng.normal(0.0004, 0.01, 252), index=IDX)
    # Beta 1 plus 1bp a day of extra return -> alpha of about 252bp a year
    assert metrics.alpha(m + 0.0001, m) == pytest.approx(0.0252)


def test_rolling_volatility_constant_and_length():
    r = pd.DataFrame({"A": 0.001}, index=IDX)
    vol = metrics.rolling_volatility(r, window=20)
    assert len(vol) == len(IDX) - 19
    assert vol["A"].abs().max() == pytest.approx(0.0, abs=1e-12)


def test_rolling_beta_and_correlation_of_scaled_series():
    rng = np.random.default_rng(5)
    m = pd.Series(rng.normal(0, 0.01, 252), index=IDX)
    r = pd.DataFrame({"M": m, "L": 2 * m, "I": -m})
    beta = metrics.rolling_beta(r, "M", window=30)
    corr = metrics.rolling_correlation(r, "M", window=30)
    assert list(beta.columns) == ["L", "I"]
    assert np.allclose(beta["L"], 2.0)
    assert np.allclose(beta["I"], -1.0)
    assert np.allclose(corr["L"], 1.0)
    assert np.allclose(corr["I"], -1.0)


def test_max_drawdown_day_one_fall_uses_real_start_date():
    # Prices on Fri 3 Jan and Mon 6 Jan 2020: the peak is the Friday price
    idx = pd.to_datetime(["2020-01-06", "2020-01-07"])
    r = pd.Series([-0.2, 0.05], index=idx)
    assert metrics.max_drawdown(r, start=pd.Timestamp("2020-01-03"))["peak"] == pd.Timestamp("2020-01-03")
    # Without a start date, it falls back to the previous business day (a Friday, not a Sunday)
    assert metrics.max_drawdown(r)["peak"] == pd.Timestamp("2020-01-03")


def test_beta_and_alpha_use_the_same_excess_return_beta():
    rng = np.random.default_rng(6)
    m = pd.Series(rng.normal(0.0004, 0.01, 252), index=IDX)
    r = 1.2 * m + rng.normal(0.0001, 0.003, 252)
    rf = pd.Series(np.linspace(0.0, 0.0002, 252), index=IDX)  # rising rate, so raw and excess beta differ

    ex_r, ex_m = r - rf, m - rf
    expected_beta = np.cov(ex_r, ex_m)[0, 1] / np.var(ex_m, ddof=1)
    b = metrics.beta(r, m, rf)
    assert b == pytest.approx(expected_beta)
    assert b != pytest.approx(metrics.beta(r, m), abs=1e-6)
    assert metrics.alpha(r, m, rf) == pytest.approx((ex_r - b * ex_m).mean() * 252)


def test_summary_table_dtypes_and_unrecovered_drawdown():
    r = pd.DataFrame({"A": [0.1, -0.5, 0.1], "SPY": [0.01, -0.01, 0.02]}, index=IDX[1:4])
    s = metrics.summary_table(r, 0.0, "SPY", start=IDX[0])
    for col in ("Total return", "Sharpe", "Max drawdown", "Beta"):
        assert s[col].dtype == float
    assert pd.api.types.is_datetime64_any_dtype(s["DD recovery"])
    assert pd.isna(s.loc["A", "DD recovery"])
    assert s.loc["SPY", "DD peak"] == IDX[1]  # up on day one, then down


def test_rolling_beta_matches_beta_on_each_window():
    rng = np.random.default_rng(8)
    m = pd.Series(rng.normal(0.0004, 0.01, 252), index=IDX)
    r = pd.DataFrame({"M": m, "A": 0.8 * m + rng.normal(0, 0.004, 252)})
    rf = pd.Series(np.linspace(0.0, 0.0002, 252), index=IDX)  # rising rate, so raw and excess beta differ

    rolling = metrics.rolling_beta(r, "M", window=60, rf=rf)
    for end in (59, 150, 251):
        win = slice(end - 59, end + 1)
        expected = metrics.beta(r["A"].iloc[win], m.iloc[win], rf.iloc[win])
        assert rolling["A"].loc[IDX[end]] == pytest.approx(expected)
    assert rolling["A"].iloc[-1] != pytest.approx(metrics.rolling_beta(r, "M", window=60)["A"].iloc[-1], abs=1e-6)
