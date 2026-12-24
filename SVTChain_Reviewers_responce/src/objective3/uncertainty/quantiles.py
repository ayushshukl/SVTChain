from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ResidualQuantiles:
    target: str
    horizon_step: int
    lower_residual: float
    upper_residual: float
    nominal_coverage: float
    validation_rows: int


def calibrate_residual_quantiles(
    residuals: pd.DataFrame,
    target: str,
    coverage: float = 0.90,
) -> dict[int, ResidualQuantiles]:
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be between zero and one")
    alpha = (1.0 - coverage) / 2.0
    result: dict[int, ResidualQuantiles] = {}
    for step, group in residuals.groupby("horizon_step"):
        values = group["residual"].to_numpy(float)
        if not np.isfinite(values).all() or not len(values):
            raise ValueError(f"No finite residuals for horizon {step}")
        result[int(step)] = ResidualQuantiles(
            target=target,
            horizon_step=int(step),
            lower_residual=float(np.quantile(values, alpha)),
            upper_residual=float(np.quantile(values, 1.0 - alpha)),
            nominal_coverage=coverage,
            validation_rows=len(values),
        )
    return result


def coverage_report(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for step, group in predictions.groupby("horizon_step"):
        covered = (group["actual"] >= group["lower_bound"]) & (group["actual"] <= group["upper_bound"])
        rows.append({"horizon_step": int(step), "rows": len(group), "empirical_coverage": float(covered.mean())})
    return pd.DataFrame(rows)

