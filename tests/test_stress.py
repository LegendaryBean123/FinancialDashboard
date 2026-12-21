import numpy as np
import pandas as pd
import pytest

import stress

IDX = pd.bdate_range("2020-01-01", periods=20)  # 1 Jan to 28 Jan 2020
WINDOWS = {
    "First": ("2020-01-02", "2020-01-03"),
    "Second": ("2020-01-10", "2020-01-14"),
}


def _returns(seed: int = 0) -> pd.DataFrame:
    """Three assets: B tracks SPY in calm, flips sign in stress windows."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=200)
    spy = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    stressed = (idx >= "2020-03-01") & (idx <= "2020-04-30")
    b = np.where(stressed, -spy, spy) + rng.normal(0, 0.002, len(idx))
    c = rng.normal(0, 0.01, len(idx))
    return pd.DataFrame({"SPY": spy, "B": b, "C": c}, index=idx), pd.Series(stressed, index=idx)


def test_named_window_mask_inclusive_bounds():
    mask = stress.named_window_mask(IDX, WINDOWS)
    flagged = list(mask[mask].index.strftime("%Y-%m-%d"))
    assert flagged == ["2020-01-02", "2020-01-03", "2020-01-10", "2020-01-13", "2020-01-14"]


def test_window_label():
    label = stress.window_label(IDX, WINDOWS)
    assert label[pd.Timestamp("2020-01-01")] == "Calm"
    assert label[pd.Timestamp("2020-01-03")] == "First"
    assert label[pd.Timestamp("2020-01-13")] == "Second"
    assert (label == "Calm").sum() == len(IDX) - 5


def test_avg_pairwise_corr_ignores_diagonal():
    corr = pd.DataFrame([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
    assert stress.avg_pairwise_corr(corr) == pytest.approx(0.4)
    assert np.isnan(stress.avg_pairwise_corr(pd.DataFrame([[1.0]])))


def test_regime_correlations_counts_and_sign_flip():
    r, mask = _returns()
    rc = stress.regime_correlations(r, mask)
    assert rc["n_stress"] == int(mask.sum())
    assert rc["n_stress"] + rc["n_calm"] == len(r)
    assert rc["calm"].loc["SPY", "B"] > 0.9
    assert rc["stress"].loc["SPY", "B"] < -0.9
    pd.testing.assert_frame_equal(rc["diff"], rc["stress"] - rc["calm"])


def test_regime_correlations_reindexes_short_mask():
    r, mask = _returns()
    rc = stress.regime_correlations(r, mask.iloc[:50])  # missing dates count as calm
    assert rc["n_stress"] == int(mask.iloc[:50].sum())


def test_regime_summary():
    r, mask = _returns()
    summ = stress.regime_summary(r, mask, "SPY")
    assert list(summ.index) == ["B", "C"]
    assert summ.loc["B", "Change"] == pytest.approx(
        summ.loc["B", "Stress corr vs bench"] - summ.loc["B", "Calm corr vs bench"]
    )
    assert summ.loc["B", "Change"] < -1.5
    assert stress.regime_summary(r[["B", "C"]], mask, "SPY").empty


def test_per_window_corr_vs_bench():
    r, _ = _returns()
    windows = {
        "Crisis": ("2020-03-01", "2020-04-30"),
        "Too short": ("2020-01-02", "2020-01-03"),  # 5 days or fewer: skipped
    }
    pw = stress.per_window_corr_vs_bench(r, windows, "SPY")
    assert list(pw.columns) == ["Crisis", "Full period"]
    assert list(pw.index) == ["B", "C"]
    assert pw.loc["B", "Crisis"] < -0.9


def test_top_pair_changes_ranked_by_absolute_change():
    diff = pd.DataFrame(
        [[0.0, 0.1, -0.5], [0.1, 0.0, 0.3], [-0.5, 0.3, 0.0]],
        index=list("ABC"), columns=list("ABC"),
    )
    top = stress.top_pair_changes(diff, n=2)
    assert top["Pair"].tolist() == ["A–C", "B–C"]
    assert top["Change"].tolist() == pytest.approx([-0.5, 0.3])
