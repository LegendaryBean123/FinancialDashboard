"""Market-stress detection and stress-vs-calm correlation comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd

import metrics


def named_window_mask(index: pd.DatetimeIndex, windows: dict[str, tuple[str, str]]) -> pd.Series:
    mask = pd.Series(False, index=index)
    for start, end in windows.values():
        mask |= (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))
    return mask


def window_label(index: pd.DatetimeIndex, windows: dict[str, tuple[str, str]]) -> pd.Series:
    label = pd.Series("Calm", index=index, dtype=object)
    for name, (start, end) in windows.items():
        label[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))] = name
    return label


def drawdown_mask(bench_returns: pd.Series, threshold: float = -0.10) -> pd.Series:
    """Stress = benchmark is more than |threshold| below its running peak."""
    return metrics.drawdown_series(bench_returns) <= threshold


def mask_to_periods(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous True runs -> list of (start, end), for shading charts."""
    periods, start, prev = [], None, None
    for ts, flag in mask.items():
        if flag and start is None:
            start = ts
        elif not flag and start is not None:
            periods.append((start, prev))
            start = None
        prev = ts
    if start is not None:
        periods.append((start, prev))
    return periods


def avg_pairwise_corr(corr: pd.DataFrame) -> float:
    vals = corr.values[np.triu_indices_from(corr.values, k=1)]
    return float(np.nanmean(vals)) if len(vals) else np.nan


def regime_correlations(r: pd.DataFrame, mask: pd.Series) -> dict:
    mask = mask.reindex(r.index).fillna(False).astype(bool)
    stress = r[mask].corr()
    calm = r[~mask].corr()
    return {
        "stress": stress,
        "calm": calm,
        "diff": stress - calm,
        "n_stress": int(mask.sum()),
        "n_calm": int((~mask).sum()),
    }


def regime_summary(r: pd.DataFrame, mask: pd.Series, bench: str) -> pd.DataFrame:
    """Correlation of each asset with the benchmark, stress vs calm."""
    rc = regime_correlations(r, mask)
    if bench not in r.columns:
        return pd.DataFrame()
    out = pd.DataFrame({
        "Calm corr vs bench": rc["calm"][bench],
        "Stress corr vs bench": rc["stress"][bench],
    }).drop(index=bench)
    out["Change"] = out["Stress corr vs bench"] - out["Calm corr vs bench"]
    return out


def per_window_corr_vs_bench(r: pd.DataFrame, windows: dict, bench: str) -> pd.DataFrame:
    """Correlation with the benchmark inside each named window, plus full-period."""
    cols = {}
    for name, (start, end) in windows.items():
        sub = r.loc[start:end]
        if len(sub) > 5:
            cols[name] = sub.corr()[bench]
    cols["Full period"] = r.corr()[bench]
    return pd.DataFrame(cols).drop(index=bench, errors="ignore")


def top_pair_changes(diff: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    idx = np.triu_indices_from(diff.values, k=1)
    pairs = pd.DataFrame({
        "Pair": [f"{diff.index[i]}–{diff.columns[j]}" for i, j in zip(*idx, strict=True)],
        "Change": diff.values[idx],
    })
    return pairs.reindex(pairs["Change"].abs().sort_values(ascending=False).index).head(n)
