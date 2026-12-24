from __future__ import annotations

import pandas as pd


def causal_residuals(validation_predictions: pd.DataFrame, selected_models: dict[int, str]) -> pd.DataFrame:
    parts = []
    for step, model in selected_models.items():
        group = validation_predictions[
            (validation_predictions["horizon_step"].astype(int) == int(step))
            & (validation_predictions["model_name"] == model)
        ].copy()
        group["residual"] = group["actual"] - group["prediction"]
        parts.append(group)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

