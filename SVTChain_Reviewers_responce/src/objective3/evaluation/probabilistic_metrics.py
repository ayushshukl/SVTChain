from __future__ import annotations

import numpy as np
import pandas as pd

from objective3.forecasting.probabilistic import pinball_loss


def crps_from_quantiles(
    actual: np.ndarray,
    quantile_predictions: np.ndarray,
    quantiles: np.ndarray,
) -> float:
    """Approximate CRPS by integrating pinball loss across quantile levels."""

    actual = np.asarray(actual, dtype=float)
    predictions = np.asarray(quantile_predictions, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    if predictions.shape != (len(actual), len(quantiles)):
        raise ValueError("quantile prediction matrix has an invalid shape")
    order = np.argsort(quantiles)
    quantiles = quantiles[order]
    losses = np.array(
        [pinball_loss(actual, predictions[:, order[index]], quantile) for index, quantile in enumerate(quantiles)],
        dtype=float,
    )
    return float(2.0 * np.trapezoid(losses, quantiles))


def probabilistic_forecast_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "target",
        "microgrid_id",
        "horizon_step",
        "actual",
        "lower_bound",
        "upper_bound",
        "median_prediction",
        "nominal_coverage",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"probabilistic metrics frame missing columns: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    for key, group in frame.groupby(["target", "microgrid_id", "horizon_step"], sort=True):
        target, microgrid, step = key
        actual = group["actual"].to_numpy(float)
        median = group["median_prediction"].fillna(
            (group["lower_bound"] + group["upper_bound"]) / 2.0
        ).to_numpy(float)
        covered = (
            (actual >= group["lower_bound"].to_numpy(float))
            & (actual <= group["upper_bound"].to_numpy(float))
        )
        nominal = float(group["nominal_coverage"].iloc[0])
        lower_quantile = float(group.get("lower_quantile", pd.Series([0.1])).iloc[0])
        upper_quantile = float(group.get("upper_quantile", pd.Series([0.9])).iloc[0])
        lower = group["lower_bound"].to_numpy(float)
        upper = group["upper_bound"].to_numpy(float)
        quantiles = np.asarray([lower_quantile, 0.5, upper_quantile], dtype=float)
        prediction_matrix = np.column_stack([lower, median, upper])
        component_pinball = [
            pinball_loss(actual, prediction_matrix[:, index], quantile)
            for index, quantile in enumerate(quantiles)
        ]
        rows.append(
            {
                "target": target,
                "microgrid_id": microgrid,
                "horizon_step": int(step),
                "rows": len(group),
                "median_mae": float(np.mean(np.abs(actual - median))),
                "median_rmse": float(np.sqrt(np.mean((actual - median) ** 2))),
                "pinball_loss": float(np.mean(component_pinball)),
                "crps_approx": crps_from_quantiles(actual, prediction_matrix, quantiles),
                "empirical_coverage": float(covered.mean()),
                "nominal_coverage": nominal,
                "coverage_error": float(covered.mean()) - nominal,
                "mean_interval_width": float(
                    (group["upper_bound"] - group["lower_bound"]).mean()
                ),
            }
        )
    return pd.DataFrame(rows)
