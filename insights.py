"""Turns the computed metrics into plain-English answers to the four questions."""
from __future__ import annotations

import pandas as pd

import config
import stress


def _pct(x: float) -> str:
    return f"{x:+.1%}" if x == x else "n/a"


def _d(ts) -> str:
    return pd.Timestamp(ts).strftime("%d %b %Y") if ts is not None and ts == ts else "not yet recovered"


def q1_highest_return(summary: pd.DataFrame, bench: str) -> str:
    best = summary.drop(index=bench, errors="ignore")["Total return"].astype(float).idxmax()
    row = summary.loc[best]
    text = (f"**{best}** had the highest return: {_pct(row['Total return'])} total, "
            f"or {_pct(row['CAGR'])} a year (CAGR).")
    if bench in summary.index and best != bench:
        b = summary.loc[bench]
        gap_pp = (row["CAGR"] - b["CAGR"]) * 100
        text += f" The benchmark {bench} returned {_pct(b['Total return'])} ({_pct(b['CAGR'])} a year), so "
        if round(gap_pp, 1) > 0:
            text += f"{best} beat it by {gap_pp:.1f} percentage points a year."
        elif round(gap_pp, 1) < 0:
            text += (f"{best} trailed it by {-gap_pp:.1f} percentage points a year: "
                     f"none of the selected funds beat the benchmark.")
        else:
            text += f"{best} matched it, to within 0.1 percentage points a year."
    return text


def q2_worst_drawdown(summary: pd.DataFrame) -> str:
    worst = summary["Max drawdown"].astype(float).idxmin()
    row = summary.loc[worst]
    rec = row["DD recovery"]
    rec_text = (f"it got back to its old high on {_d(rec)}" if rec is not None and rec == rec
                else "it has **not yet recovered** to its old high")
    return (f"**{worst}** had the worst drawdown: {_pct(row['Max drawdown'])}, from a peak on "
            f"{_d(row['DD peak'])} to a low on {_d(row['DD trough'])}, and {rec_text}.")


def q3_return_vs_sharpe(summary: pd.DataFrame) -> str:
    s = summary.astype({"Total return": float, "Sharpe": float})
    best_ret = s["Total return"].idxmax()
    best_sharpe = s["Sharpe"].idxmax()
    ranks = s["Sharpe"].rank(ascending=False, method="min").astype(int)  # ties share the best rank
    if best_ret == best_sharpe:
        return (f"**Yes.** {best_ret} had both the highest return and the highest Sharpe "
                f"ratio ({s.loc[best_ret, 'Sharpe']:.2f}), so its extra return was not just "
                f"paid for with extra risk.")
    return (f"**No.** {best_ret} had the highest return, but its Sharpe ratio "
            f"({s.loc[best_ret, 'Sharpe']:.2f}) ranks #{ranks[best_ret]} of {len(s)}. "
            f"**{best_sharpe}** had the best risk-adjusted result (Sharpe "
            f"{s.loc[best_sharpe, 'Sharpe']:.2f}). "
            f"{best_ret}'s volatility was {s.loc[best_ret, 'Volatility']:.1%}, against "
            f"{s.loc[best_sharpe, 'Volatility']:.1%} for {best_sharpe}.")


def q4_stress_correlations(r: pd.DataFrame, mask: pd.Series, bench: str,
                           windows: dict, label: str, hedges: list[str] | None = None) -> str:
    """`hedges` defaults to config.HEDGE_ASSETS; each one present gets a per-window line."""
    rc = stress.regime_correlations(r, mask)
    if rc["n_stress"] < 10:
        return f"Too few stress days ({rc['n_stress']}) with the current settings to compare."
    calm_avg = stress.avg_pairwise_corr(rc["calm"])
    stress_avg = stress.avg_pairwise_corr(rc["stress"])
    direction = "rose" if stress_avg > calm_avg else "fell"
    lines = [
        f"Using the **{label}** definition ({rc['n_stress']} stress days, {rc['n_calm']} calm days), "
        f"the average correlation between pairs of assets {direction} from **{calm_avg:.2f}** "
        f"in calm periods to **{stress_avg:.2f}** in stress periods."
    ]
    if bench in r.columns:
        summ = stress.regime_summary(r, mask, bench)
        up = summ["Change"].idxmax()
        down = summ["Change"].idxmin()
        lines.append(
            f"Against {bench}, the biggest rise was {up} "
            f"({summ.loc[up, 'Calm corr vs bench']:.2f} → {summ.loc[up, 'Stress corr vs bench']:.2f}), "
            f"and the biggest fall was {down} "
            f"({summ.loc[down, 'Calm corr vs bench']:.2f} → {summ.loc[down, 'Stress corr vs bench']:.2f})."
        )
        pw = stress.per_window_corr_vs_bench(r, windows, bench)
        for t in [h for h in (config.HEDGE_ASSETS if hedges is None else hedges) if h in pw.index]:
            parts = ", ".join(f"{c}: {pw.loc[t, c]:+.2f}" for c in pw.columns)
            lines.append(f"{t} correlation with {bench} by period: {parts}.")
    top = stress.top_pair_changes(rc["diff"])
    lines.append("Pairs that changed most: " + ", ".join(
        f"{p} ({c:+.2f})" for p, c in zip(top["Pair"], top["Change"], strict=True)) + ".")
    return "\n\n".join(lines)
