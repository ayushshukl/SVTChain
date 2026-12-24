from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConformalCalibration:
    target: str
    microgrid_id: str
    horizon_step: int
    nominal_coverage: float
    lower_quantile: float
    upper_quantile: float
    adjustment: float
    calibration_rows: int


def _finite_sample_quantile(values: np.ndarray, coverage: float) -> float:
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("conformal scores must be non-empty and finite")
    # Split-conformal finite-sample rank: ceil((n + 1) * coverage) / n.
    rank = min(1.0, np.ceil((len(values) + 1) * coverage) / len(values))
    return float(np.quantile(values, rank, method="higher"))


def _wide_quantiles(
    frame: pd.DataFrame,
    lower_quantile: float,
    upper_quantile: float,
) -> pd.DataFrame:
    required = {
        "forecast_origin",
        "target_timestamp",
        "horizon_step",
        "target",
        "actual",
        "prediction",
        "quantile",
        "microgrid_id",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"probabilistic frame missing columns: {sorted(missing)}")
    subset = frame.loc[
        pd.to_numeric(frame["quantile"], errors="raise").isin(
            [float(lower_quantile), float(upper_quantile)]
        )
    ].copy()
    pivot = subset.pivot_table(
        index=[
            "forecast_origin",
            "target_timestamp",
            "horizon_step",
            "target",
            "microgrid_id",
            "actual",
        ],
        columns="quantile",
        values="prediction",
        aggfunc="first",
    ).reset_index()
    missing_quantiles = {
        float(lower_quantile),
        float(upper_quantile),
    }.difference(column for column in pivot.columns if isinstance(column, (float, np.floating)))
    if missing_quantiles:
        raise ValueError(f"missing quantile predictions: {sorted(missing_quantiles)}")
    return pivot.rename(
        columns={
            float(lower_quantile): "raw_lower",
            float(upper_quantile): "raw_upper",
        }
    )


def calibrate_horizonwise_conformal(
    validation_predictions: pd.DataFrame,
    *,
    coverage: float = 0.90,
    lower_quantile: float = 0.10,
    upper_quantile: float = 0.90,
) -> pd.DataFrame:
    """Calibrate two-sided intervals by target, microgrid, and horizon."""

    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must lie strictly between zero and one")
    if not 0.0 < lower_quantile < upper_quantile < 1.0:
        raise ValueError("quantile bounds must satisfy 0 < lower < upper < 1")
    wide = _wide_quantiles(validation_predictions, lower_quantile, upper_quantile)
    rows: list[dict[str, object]] = []
    for (target, microgrid, step), group in wide.groupby(
        ["target", "microgrid_id", "horizon_step"], sort=True
    ):
        actual = group["actual"].to_numpy(float)
        lower = group["raw_lower"].to_numpy(float)
        upper = group["raw_upper"].to_numpy(float)
        score = np.maximum.reduce([lower - actual, actual - upper, np.zeros_like(actual)])
        adjustment = _finite_sample_quantile(score, coverage)
        rows.append(
            {
                "target": str(target),
                "microgrid_id": str(microgrid),
                "horizon_step": int(step),
                "nominal_coverage": float(coverage),
                "lower_quantile": float(lower_quantile),
                "upper_quantile": float(upper_quantile),
                "adjustment": adjustment,
                "calibration_rows": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def apply_conformal_intervals(
    predictions: pd.DataFrame,
    calibration: pd.DataFrame,
) -> pd.DataFrame:
    """Apply pre-test calibration without consulting test actual values."""

    if calibration.empty:
        raise ValueError("calibration table cannot be empty")
    lower_quantile = float(calibration["lower_quantile"].iloc[0])
    upper_quantile = float(calibration["upper_quantile"].iloc[0])
    if not calibration["lower_quantile"].eq(lower_quantile).all() or not calibration[
        "upper_quantile"
    ].eq(upper_quantile).all():
        raise ValueError("one conformal table must use one quantile pair")
    wide = _wide_quantiles(predictions, lower_quantile, upper_quantile)
    merged = wide.merge(
        calibration,
        on=["target", "microgrid_id", "horizon_step"],
        how="left",
        validate="many_to_one",
    )
    if merged["adjustment"].isna().any():
        raise ValueError("missing conformal adjustment for one or more prediction rows")
    merged["lower_bound"] = np.clip(
        merged["raw_lower"].to_numpy(float) - merged["adjustment"].to_numpy(float),
        0.0,
        None,
    )
    merged["upper_bound"] = np.maximum(
        merged["lower_bound"].to_numpy(float),
        merged["raw_upper"].to_numpy(float) + merged["adjustment"].to_numpy(float),
    )
    merged["median_prediction"] = np.nan
    # If q50 exists, recover it without changing the calibration contract.
    q50 = predictions.loc[np.isclose(predictions["quantile"].astype(float), 0.5)].copy()
    if not q50.empty:
        merged = merged.drop(columns=["median_prediction"]).merge(
            q50[
                [
                    "forecast_origin",
                    "target_timestamp",
                    "horizon_step",
                    "target",
                    "microgrid_id",
                    "prediction",
                    "model_name",
                    "model_version",
                ]
            ].rename(columns={"prediction": "median_prediction"}),
            on=[
                "forecast_origin",
                "target_timestamp",
                "horizon_step",
                "target",
                "microgrid_id",
            ],
            how="left",
            validate="one_to_one",
        )
    merged["interval_width"] = merged["upper_bound"] - merged["lower_bound"]
    merged["safe_prediction"] = np.where(
        merged["target"].eq("pv_kw"),
        merged["lower_bound"],
        merged["upper_bound"],
    )
    merged["uncertainty_method"] = "horizonwise_split_conformal_quantile"
    return merged


def conformal_coverage_report(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "actual",
        "lower_bound",
        "upper_bound",
        "target",
        "microgrid_id",
        "horizon_step",
        "nominal_coverage",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"conformal frame missing columns: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    for key, group in frame.groupby(
        ["target", "microgrid_id", "horizon_step"], sort=True
    ):
        target, microgrid, step = key
        actual = group["actual"].to_numpy(float)
        covered = (
            (actual >= group["lower_bound"].to_numpy(float))
            & (actual <= group["upper_bound"].to_numpy(float))
        )
        nominal = float(group["nominal_coverage"].iloc[0])
        empirical = float(covered.mean())
        rows.append(
            {
                "target": str(target),
                "microgrid_id": str(microgrid),
                "horizon_step": int(step),
                "rows": int(len(group)),
                "nominal_coverage": nominal,
                "empirical_coverage": empirical,
                "coverage_error": empirical - nominal,
                "mean_interval_width": float(group["interval_width"].mean()),
            }
        )
    return pd.DataFrame(rows)
