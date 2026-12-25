from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def _paired_rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[np.abs(differences) > 1e-12]
    if not len(nonzero):
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    return float((positive - negative) / (positive + negative))


def paired_comparison(
    frame: pd.DataFrame,
    case_a: str,
    case_b: str,
    metrics: list[str],
    unit_columns: list[str],
) -> pd.DataFrame:
    rows = []
    hypothesis_count = max(len(metrics), 1)
    for metric in metrics:
        a = frame[frame["case"] == case_a][unit_columns + [metric]].rename(columns={metric: "a"})
        b = frame[frame["case"] == case_b][unit_columns + [metric]].rename(columns={metric: "b"})
        paired = a.merge(b, on=unit_columns, how="inner").dropna()
        diff = paired["b"].to_numpy(float) - paired["a"].to_numpy(float)
        if len(diff) >= 2:
            sem = stats.sem(diff)
            ci = stats.t.interval(0.95, len(diff) - 1, loc=np.mean(diff), scale=sem) if sem > 0 else (np.mean(diff), np.mean(diff))
        else:
            ci = (np.nan, np.nan)
        try:
            p = float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0
        except ValueError:
            p = np.nan
        rows.append(
            {
                "case_a": case_a,
                "case_b": case_b,
                "metric": metric,
                "matched_units": len(diff),
                "a_mean": float(paired["a"].mean()) if len(paired) else np.nan,
                "b_mean": float(paired["b"].mean()) if len(paired) else np.nan,
                "paired_difference_mean_b_minus_a": float(np.mean(diff)) if len(diff) else np.nan,
                "paired_difference_std": float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan,
                "paired_difference_median": float(np.median(diff)) if len(diff) else np.nan,
                "ci95_low": float(ci[0]),
                "ci95_high": float(ci[1]),
                "wilcoxon_p": p,
                "holm_conservative_threshold": 0.05 / hypothesis_count,
                "significant_after_bonferroni": bool(np.isfinite(p) and p <= 0.05 / hypothesis_count),
                "rank_biserial_effect": _paired_rank_biserial(diff),
            }
        )
    return pd.DataFrame(rows)

