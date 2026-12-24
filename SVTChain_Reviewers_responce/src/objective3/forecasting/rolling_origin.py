from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .features import assert_causal_schema, causal_feature_frame, feature_columns
from .model_registry import create_model


@dataclass
class ForecastBundle:
    predictions: pd.DataFrame
    validation_predictions: pd.DataFrame
    selection: pd.DataFrame
    models: dict[tuple[int, str], object]


def _error_metrics(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = prediction - actual
    scale = max(float(np.mean(np.abs(actual))), 1e-9)
    return {
        "MAE": float(np.mean(np.abs(residual))),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "nRMSE": float(np.sqrt(np.mean(residual**2)) / scale),
        "bias": float(np.mean(residual)),
    }


def _fit_rows(
    supervised: pd.DataFrame,
    start: pd.Timestamp | None,
    end: pd.Timestamp,
) -> pd.DataFrame:
    mask = supervised["target_timestamp"] <= end
    if start is not None:
        mask &= supervised["target_timestamp"] >= start
    cols = feature_columns(supervised)
    return supervised.loc[mask].dropna(subset=cols + ["target"]).copy()


def fit_select_and_forecast(
    frame: pd.DataFrame,
    target: str,
    slot_minutes: int,
    horizon_steps: Iterable[int],
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    candidates: Iterable[str],
    seed: int,
    model_version: str = "objective3.forecast.v1",
    retain_models: bool = False,
) -> ForecastBundle:
    """Select direct-horizon models on validation data, then forecast a fixed test window."""
    all_predictions: list[pd.DataFrame] = []
    validation_predictions: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    models: dict[tuple[int, str], object] = {}
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    train_end = pd.Timestamp(train_end)
    validation_end = pd.Timestamp(validation_end)
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)
    if not train_end < validation_end < test_start <= test_end:
        raise ValueError("Expected train_end < validation_end < test_start <= test_end")
    candidates = tuple(candidates)
    if not candidates:
        raise ValueError("At least one candidate model is required")
    horizon_steps = tuple(int(step) for step in horizon_steps)
    if not horizon_steps or any(step < 1 for step in horizon_steps):
        raise ValueError("horizon_steps must contain positive integers")
    for step in horizon_steps:
        supervised = causal_feature_frame(frame, target, int(step), slot_minutes)
        assert_causal_schema(supervised)
        features = feature_columns(supervised)
        train = _fit_rows(supervised, None, train_end)
        validation = _fit_rows(supervised, train_end + pd.Timedelta(microseconds=1), validation_end)
        test = supervised[
            (supervised["forecast_origin"] >= test_start)
            & (supervised["forecast_origin"] <= test_end)
            & (supervised["target_timestamp"] <= test_end)
        ].dropna(subset=features + ["target"])
        if train.empty or validation.empty or test.empty:
            raise ValueError(f"Insufficient causal rows for {target}, horizon {step}")
        scores: list[tuple[float, str]] = []
        candidate_validation: dict[str, pd.DataFrame] = {}
        for name in candidates:
            model = create_model(name, seed + int(step))
            model.fit(train[features], train["target"].to_numpy(float))
            pred = np.clip(model.predict(validation[features]), 0.0, None)
            score = _error_metrics(validation["target"].to_numpy(float), pred)
            selection_rows.append({"target": target, "horizon_step": int(step), "model_name": name, **score})
            scores.append((score["RMSE"], name))
            candidate_validation[name] = pd.DataFrame(
                {
                    "forecast_origin": validation["forecast_origin"].to_numpy(),
                    "target_timestamp": validation["target_timestamp"].to_numpy(),
                    "horizon_step": int(step),
                    "target": target,
                    "actual": validation["target"].to_numpy(float),
                    "prediction": pred,
                    "model_name": name,
                    "model_version": model_version,
                }
            )
            # Release the estimator before fitting the next candidate. The
            # validation prediction vector is the only candidate artifact used
            # after model selection.
            del model
            gc.collect()
        selected = min(scores)[1]
        # Candidate comparison is retained in ``selection``; only the selected
        # validation residual series is needed for interval calibration. This
        # avoids holding four duplicate multi-year timestamp columns in memory.
        validation_predictions.append(candidate_validation[selected])
        del candidate_validation
        # Refit the selected model using training plus validation only.
        refit = _fit_rows(supervised, None, validation_end)
        model = create_model(selected, seed + int(step))
        model.fit(refit[features], refit["target"].to_numpy(float))
        pred = np.clip(model.predict(test[features]), 0.0, None)
        if retain_models:
            models[(int(step), selected)] = model
        all_predictions.append(
            pd.DataFrame(
                {
                    "forecast_origin": test["forecast_origin"].to_numpy(),
                    "target_timestamp": test["target_timestamp"].to_numpy(),
                    "horizon_step": int(step),
                    "target": target,
                    "actual": test["target"].to_numpy(float),
                    "prediction": pred,
                    "lower_bound": np.nan,
                    "upper_bound": np.nan,
                    "model_name": selected,
                    "model_version": model_version,
                }
            )
        )
        if not retain_models:
            del model
        del supervised, train, validation, test, refit
        gc.collect()
    return ForecastBundle(
        predictions=pd.concat(all_predictions, ignore_index=True).sort_values(["forecast_origin", "horizon_step"]),
        validation_predictions=pd.concat(validation_predictions, ignore_index=True),
        selection=pd.DataFrame(selection_rows),
        models=models,
    )


def forecast_vector_at_origin(
    predictions: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_slots: int,
    fallback: float = 0.0,
) -> np.ndarray:
    rows = predictions[pd.to_datetime(predictions["forecast_origin"]) == pd.Timestamp(origin)]
    by_step = dict(zip(rows["horizon_step"].astype(int), rows["prediction"].astype(float)))
    vector = np.empty(horizon_slots, dtype=float)
    last = float(fallback)
    for index in range(horizon_slots):
        step = index + 1
        if step in by_step:
            last = by_step[step]
        vector[index] = max(0.0, last)
    return vector
