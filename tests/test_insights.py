import numpy as np
import pandas as pd

import config
import insights
import metrics

T = pd.Timestamp


def _summary(rows: dict) -> pd.DataFrame:
    """Mimic metrics.summary_table output: one row per ticker, mixed dtypes."""
    return pd.DataFrame(rows).T


BASE = {
    "AAA": {"Total return": 2.00, "CAGR": 0.15, "Volatility": 0.25, "Sharpe": 0.60,
            "Max drawdown": -0.30, "DD peak": T("2020-02-19"), "DD trough": T("2020-03-23"),
            "DD recovery": T("2020-08-10")},
    "BBB": {"Total return": 0.50, "CAGR": 0.05, "Volatility": 0.10, "Sharpe": 0.80,
            "Max drawdown": -0.45, "DD peak": T("2021-01-04"), "DD trough": T("2022-10-14"),
            "DD recovery": None},
    "SPY": {"Total return": 1.00, "CAGR": 0.10, "Volatility": 0.18, "Sharpe": 0.55,
            "Max drawdown": -0.34, "DD peak": T("2020-02-19"), "DD trough": T("2020-03-23"),
            "DD recovery": T("2020-08-18")},
}


def test_q1_names_best_non_benchmark_and_gap():
    text = insights.q1_highest_return(_summary(BASE), "SPY")
    assert text.startswith("**AAA** had the highest return: +200.0% total")
    assert "+15.0% a year" in text
    assert "so AAA beat it by 5.0 percentage points a year." in text


def test_q1_benchmark_beats_every_fund():
    rows = {**BASE, "SPY": {**BASE["SPY"], "Total return": 9.0, "CAGR": 0.30}}
    text = insights.q1_highest_return(_summary(rows), "SPY")
    assert text.startswith("**AAA**")  # still names the best fund, not the benchmark
    assert "so AAA trailed it by 15.0 percentage points a year" in text
    assert "none of the selected funds beat the benchmark" in text
    assert "beat it by" not in text and "-" not in text.split("so AAA")[1]


def test_q1_gap_that_rounds_to_zero():
    rows = {**BASE, "SPY": {**BASE["SPY"], "CAGR": 0.1502}}  # AAA is 0.02pp behind
    text = insights.q1_highest_return(_summary(rows), "SPY")
    assert "so AAA matched it, to within 0.1 percentage points a year." in text
    assert "beat it" not in text and "trailed" not in text


def test_q2_not_yet_recovered():
    assets = _summary(BASE).drop(index="SPY")
    text = insights.q2_worst_drawdown(assets)
    assert text.startswith("**BBB** had the worst drawdown: -45.0%")
    assert "04 Jan 2021" in text and "14 Oct 2022" in text
    assert "**not yet recovered**" in text


def test_q2_recovered():
    rows = {k: v for k, v in BASE.items() if k != "BBB"}
    text = insights.q2_worst_drawdown(_summary(rows).drop(index="SPY"))
    assert "got back to its old high on 10 Aug 2020" in text


def test_q3_no_when_leaders_differ():
    assets = _summary(BASE).drop(index="SPY")
    text = insights.q3_return_vs_sharpe(assets)
    assert text.startswith("**No.** AAA had the highest return")
    assert "ranks #2 of 2" in text
    assert "**BBB** had the best risk-adjusted result (Sharpe 0.80)" in text
    assert "25.0%, against 10.0% for BBB" in text


def test_q3_yes_when_same_asset_leads():
    rows = {**BASE, "BBB": {**BASE["BBB"], "Sharpe": 0.40}}
    text = insights.q3_return_vs_sharpe(_summary(rows).drop(index="SPY"))
    assert text.startswith("**Yes.** AAA had both the highest return and the highest Sharpe ratio (0.60)")


def _stress_returns():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=300)
    spy = rng.normal(0, 0.01, len(idx))
    stressed = (idx >= "2020-03-02") & (idx <= "2020-05-29")
    r = pd.DataFrame({
        "SPY": spy,
        "QQQ": np.where(stressed, spy, 0.3 * spy + rng.normal(0, 0.01, len(idx))),
        "TLT": np.where(stressed, -spy, rng.normal(0, 0.01, len(idx))),
    }, index=idx)
    return r, pd.Series(stressed, index=idx)


def test_q4_describes_regime_change():
    r, mask = _stress_returns()
    windows = {"Spring 2020": ("2020-03-02", "2020-05-29")}
    text = insights.q4_stress_correlations(r, mask, "SPY", windows, "test windows")
    assert "Using the **test windows** definition" in text
    assert f"({int(mask.sum())} stress days, {int((~mask).sum())} calm days)" in text
    assert "biggest rise was QQQ" in text
    assert "biggest fall was TLT" in text
    assert "TLT correlation with SPY by period: Spring 2020: -1.00" in text
    assert "Pairs that changed most:" in text


def test_q4_too_few_stress_days():
    r, _ = _stress_returns()
    mask = pd.Series(False, index=r.index)
    mask.iloc[:5] = True
    assert insights.q4_stress_correlations(r, mask, "SPY", {}, "x").startswith("Too few stress days (5)")


def test_answers_run_on_real_summary_table():
    """End to end: insights accept what metrics.summary_table really produces."""
    r, mask = _stress_returns()
    summary = metrics.summary_table(r, 0.0, "SPY")
    assets = summary.drop(index="SPY")
    for text in (insights.q1_highest_return(summary, "SPY"),
                 insights.q2_worst_drawdown(assets),
                 insights.q3_return_vs_sharpe(assets),
                 insights.q4_stress_correlations(r, mask, "SPY", {}, "x")):
        assert isinstance(text, str) and "nan" not in text.lower()


def test_q3_rank_with_three_way_tie_for_best_sharpe():
    rows = {
        "AAA": {**BASE["AAA"], "Sharpe": 0.50},
        "BBB": {**BASE["BBB"], "Sharpe": 0.90},
        "CCC": {**BASE["BBB"], "Total return": 0.4, "Sharpe": 0.90},
        "DDD": {**BASE["BBB"], "Total return": 0.3, "Sharpe": 0.90},
    }
    text = insights.q3_return_vs_sharpe(_summary(rows))
    assert "ranks #4 of 4" in text

    rows["AAA"]["Sharpe"] = 0.90  # now everyone ties for first
    assert insights.q3_return_vs_sharpe(_summary(rows)).startswith("**Yes.**")


def test_q4_hedges_come_from_config_or_argument(monkeypatch):
    r, mask = _stress_returns()
    windows = {"Spring 2020": ("2020-03-02", "2020-05-29")}
    monkeypatch.setattr(config, "HEDGE_ASSETS", ["QQQ"])
    text = insights.q4_stress_correlations(r, mask, "SPY", windows, "x")
    assert "QQQ correlation with SPY by period" in text
    assert "TLT correlation" not in text

    text = insights.q4_stress_correlations(r, mask, "SPY", windows, "x", hedges=[])
    assert "correlation with SPY by period" not in text
