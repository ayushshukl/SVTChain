from __future__ import annotations

import numpy as np
import pandas as pd


def _resolution_hours(group: pd.DataFrame, slot_minutes: int | None) -> float:
    if slot_minutes is not None:
        if slot_minutes <= 0:
            raise ValueError("slot_minutes must be positive")
        return slot_minutes / 60.0
    origins = pd.DatetimeIndex(pd.to_datetime(group["forecast_origin"])).sort_values().unique()
    deltas = pd.Series(origins).diff().dropna().dt.total_seconds().to_numpy(float)
    deltas = deltas[deltas > 0]
    if not len(deltas):
        raise ValueError("Cannot infer forecast resolution from fewer than two origins")
    return float(np.median(deltas) / 3600.0)


def ev_metrics(
    predictions: pd.DataFrame,
    nonzero_threshold_kw: float = 0.01,
    slot_minutes: int | None = None,
) -> pd.DataFrame:
    rows = []
    for (model, step), group in predictions.groupby(["model_name", "horizon_step"]):
        group = group.sort_values("forecast_origin")
        actual = group["actual"].to_numpy(float)
        pred = group["prediction"].to_numpy(float)
        error = pred - actual
        interval_hours = _resolution_hours(group, slot_minutes)
        actual_event = actual > nonzero_threshold_kw
        pred_event = pred > nonzero_threshold_kw
        tp = int(np.sum(actual_event & pred_event))
        fp = int(np.sum(~actual_event & pred_event))
        fn = int(np.sum(actual_event & ~pred_event))
        rows.append(
            {
                "target": "ev_kw",
                "model": model,
                "horizon_step": int(step),
                "MAE": float(np.mean(np.abs(error))),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "peak_error_kw": float(pred.max(initial=0.0) - actual.max(initial=0.0)),
                "energy_error_kwh": float(np.sum(error) * interval_hours),
                "event_precision": tp / max(tp + fp, 1),
                "event_recall": tp / max(tp + fn, 1),
            }
        )
    return pd.DataFrame(rows)
