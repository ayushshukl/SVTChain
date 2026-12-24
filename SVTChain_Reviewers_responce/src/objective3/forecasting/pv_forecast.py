from __future__ import annotations

import numpy as np
import pandas as pd


def pv_metrics(predictions: pd.DataFrame, daylight_threshold_kw: float = 0.02) -> pd.DataFrame:
    rows = []
    for (model, step), group in predictions.groupby(["model_name", "horizon_step"]):
        group = group.sort_values("forecast_origin")
        actual = group["actual"].to_numpy(float)
        pred = group["prediction"].to_numpy(float)
        error = pred - actual
        daylight = actual > daylight_threshold_kw
        actual_ramp = np.diff(actual, prepend=actual[0])
        predicted_ramp = np.diff(pred, prepend=pred[0])
        rows.append(
            {
                "target": "pv_kw",
                "model": model,
                "horizon_step": int(step),
                "MAE": float(np.mean(np.abs(error))),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "nRMSE": float(np.sqrt(np.mean(error**2)) / max(np.mean(np.abs(actual)), 1e-9)),
                "bias": float(np.mean(error)),
                "daylight_MAE": float(np.mean(np.abs(error[daylight]))) if daylight.any() else np.nan,
                "ramp_MAE": float(np.mean(np.abs(predicted_ramp - actual_ramp))),
            }
        )
    return pd.DataFrame(rows)
