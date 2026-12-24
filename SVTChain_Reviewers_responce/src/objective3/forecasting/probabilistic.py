from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .features import assert_causal_schema, causal_feature_frame, feature_columns
from .model_registry import create_quantile_model


@dataclass
class ProbabilisticForecastBundle:
    predictions: pd.DataFrame
    validation_predictions: pd.DataFrame
    selection: pd.DataFrame
    models: dict[tuple[int, float], object]


def pinball_loss(actual: np.ndarray, prediction: np.ndarray, quantile: float) -> float:
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if actual.shape != prediction.shape:
        raise ValueError("actual and prediction must have identical shapes")
    if not 0.0 < float(quantile) < 1.0:
        raise ValueError("quantile must lie strictly between zero and one")
    error = actual - prediction
    return float(np.mean(np.maximum(float(quantile) * error, (float(quantile) - 1.0) * error)))


def decision_weighted_pinball_loss(
    actual: np.ndarray,
    prediction: np.ndarray,
    quantile: float,
    timestamps: Iterable[object],
    *,
    target: str,
    pv_overforecast_multiplier: float = 2.0,
    ev_underforecast_multiplier: float = 2.0,
) -> float:
    """Validation-only asymmetric loss aligned with scheduling consequences.

    Time-of-use weights emphasize expensive intervals. PV over-forecasting and
    EV under-forecasting receive additional weight because they create the
    operationally dangerous shortage direction. This is a transparent
    decision-calibration proxy, not end-to-end differentiable training.
    """

    actual_values = np.asarray(actual, dtype=float)
    predictions = np.asarray(prediction, dtype=float)
    if actual_values.shape != predictions.shape:
        raise ValueError("actual and prediction must have identical shapes")
    # Retain the object path for general iterables. During seeded stress refits,
    # the target times are already parsed and preserve their local timezone.
    if isinstance(timestamps, (pd.DatetimeIndex, pd.Series)) and pd.api.types.is_datetime64_any_dtype(timestamps.dtype):
        times = pd.DatetimeIndex(timestamps)
    else:
        times = pd.DatetimeIndex(pd.to_datetime(list(timestamps)))
    if len(times) != len(actual_values):
        raise ValueError("timestamps must align with forecast rows")
    hours = times.hour.to_numpy()
    tariffs = np.where((hours >= 16) & (hours < 21), 0.28, np.where((hours >= 8) & (hours < 16), 0.18, 0.12))
    weights = 1.0 + tariffs / 0.28
    if target == "pv_kw":
        weights = weights * np.where(predictions > actual_values, 1.0 + float(pv_overforecast_multiplier), 1.0)
    elif target in {"ev_kw", "arrival_count", "arrival_energy_kwh", "mean_dwell_slots"}:
        weights = weights * np.where(actual_values > predictions, 1.0 + float(ev_underforecast_multiplier), 1.0)
    error = actual_values - predictions
    losses = np.maximum(float(quantile) * error, (float(quantile) - 1.0) * error)
    return float(np.average(losses, weights=weights))


def repair_quantile_monotonicity(
    frame: pd.DataFrame,
    *,
    quantile_column: str = "quantile",
    prediction_column: str = "prediction",
    group_columns: tuple[str, ...] = (
        "forecast_origin",
        "target_timestamp",
        "horizon_step",
        "target",
    ),
) -> pd.DataFrame:
    """Project quantile predictions onto a non-decreasing sequence.

    The projection is deterministic and only reorders values within one
    origin/target/horizon row. It never consults the realised target.
    """

    required = {*group_columns, quantile_column, prediction_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"quantile frame missing columns: {sorted(missing)}")
    result = frame.copy()
    result[quantile_column] = pd.to_numeric(result[quantile_column], errors="raise")
    result[prediction_column] = pd.to_numeric(result[prediction_column], errors="raise")
    if result.empty:
        return result
    order = [*group_columns, quantile_column]
    ordered = result.sort_values(order, kind="stable").copy()
    # Vectorized cumulative maximum is equivalent to projecting each ordered
    # quantile triplet onto a non-decreasing sequence, but avoids a Python
    # group loop over tens of thousands of forecast origins.
    ordered[prediction_column] = ordered.groupby(
        list(group_columns), sort=False, dropna=False
    )[prediction_column].cummax()
    return ordered.reset_index(drop=True)


def _fit_rows(
    supervised: pd.DataFrame,
    start: pd.Timestamp | None,
    end: pd.Timestamp,
) -> pd.DataFrame:
    mask = pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(end)
    if start is not None:
        mask &= pd.to_datetime(supervised["target_timestamp"]) >= pd.Timestamp(start)
    columns = feature_columns(supervised)
    return supervised.loc[mask].dropna(subset=columns + ["target"]).copy()


def fit_quantile_forecasts(
    frame: pd.DataFrame,
    target: str,
    slot_minutes: int,
    horizon_steps: Iterable[int],
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    quantiles: Iterable[float],
    seed: int,
    model_name: str | Iterable[str] = "gradient_boosting_quantile",
    model_version: str = "objective3.probabilistic-forecast.v1",
    retain_models: bool = False,
    selection_metric: str = "decision_weighted_pinball",
    pv_overforecast_multiplier: float = 2.0,
    ev_underforecast_multiplier: float = 2.0,
    positive_target_only: bool = False,
) -> ProbabilisticForecastBundle:
    """Fit causal direct-horizon quantile models and forecast an untouched test window."""

    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    train_end = pd.Timestamp(train_end)
    validation_end = pd.Timestamp(validation_end)
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)
    if not train_end < validation_end < test_start <= test_end:
        raise ValueError("Expected train_end < validation_end < test_start <= test_end")
    steps = tuple(int(step) for step in horizon_steps)
    if not steps or any(step < 1 for step in steps):
        raise ValueError("horizon_steps must contain positive integers")
    qs = tuple(sorted({float(value) for value in quantiles}))
    if not qs or any(not 0.0 < value < 1.0 for value in qs):
        raise ValueError("quantiles must lie strictly between zero and one")
    model_names = (model_name,) if isinstance(model_name, str) else tuple(str(value) for value in model_name)
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("model candidates must be non-empty and unique")
    if selection_metric not in {"pinball_loss", "decision_weighted_pinball"}:
        raise ValueError("unsupported probabilistic model selection metric")

    validation_parts: list[pd.DataFrame] = []
    prediction_parts: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    models: dict[tuple[int, float], object] = {}
    for step in steps:
        supervised = causal_feature_frame(frame, target, step, slot_minutes)
        assert_causal_schema(supervised)
        features = feature_columns(supervised)
        train = _fit_rows(supervised, None, train_end)
        validation = _fit_rows(
            supervised,
            train_end + pd.Timedelta(microseconds=1),
            validation_end,
        )
        if positive_target_only:
            train = train.loc[pd.to_numeric(train["target"], errors="raise").gt(0)].copy()
            validation = validation.loc[
                pd.to_numeric(validation["target"], errors="raise").gt(0)
            ].copy()
        test = supervised[
            (pd.to_datetime(supervised["forecast_origin"]) >= test_start)
            & (pd.to_datetime(supervised["forecast_origin"]) <= test_end)
            & (pd.to_datetime(supervised["target_timestamp"]) <= test_end)
        ].dropna(subset=features + ["target"])
        if train.empty or validation.empty or test.empty:
            raise ValueError(f"Insufficient causal rows for {target}, horizon {step}")
        refit = _fit_rows(supervised, None, validation_end)
        if positive_target_only:
            refit = refit.loc[pd.to_numeric(refit["target"], errors="raise").gt(0)].copy()
        for q_index, quantile in enumerate(qs):
            candidate_predictions: dict[str, np.ndarray] = {}
            candidate_scores: dict[str, float] = {}
            for model_index, candidate_name in enumerate(model_names):
                candidate = create_quantile_model(
                    candidate_name,
                    quantile,
                    int(seed) + step * 10_000 + q_index * 100 + model_index,
                )
                candidate.fit(train[features], train["target"].to_numpy(float))
                candidate_prediction = np.clip(
                    candidate.predict(validation[features]), 0.0, None
                )
                ordinary_loss = pinball_loss(
                    validation["target"].to_numpy(float),
                    candidate_prediction,
                    quantile,
                )
                weighted_loss = decision_weighted_pinball_loss(
                    validation["target"].to_numpy(float),
                    candidate_prediction,
                    quantile,
                    validation["target_timestamp"],
                    target=target,
                    pv_overforecast_multiplier=pv_overforecast_multiplier,
                    ev_underforecast_multiplier=ev_underforecast_multiplier,
                )
                candidate_predictions[candidate_name] = candidate_prediction
                candidate_scores[candidate_name] = (
                    ordinary_loss
                    if selection_metric == "pinball_loss"
                    else weighted_loss
                )
                selection_rows.append(
                    {
                        "target": target,
                        "horizon_step": int(step),
                        "model_name": candidate_name,
                        "quantile": quantile,
                        "pinball_loss": ordinary_loss,
                        "decision_weighted_pinball": weighted_loss,
                        "selection_metric": selection_metric,
                        "selection_score": candidate_scores[candidate_name],
                        "validation_rows": len(validation),
                        "conditional_on_positive_target": bool(positive_target_only),
                    }
                )
                del candidate
            selected_name = min(
                model_names, key=lambda name: (candidate_scores[name], name)
            )
            validation_prediction = candidate_predictions[selected_name]
            validation_parts.append(
                pd.DataFrame(
                    {
                        "forecast_origin": validation["forecast_origin"].to_numpy(),
                        "target_timestamp": validation["target_timestamp"].to_numpy(),
                        "horizon_step": int(step),
                        "target": target,
                        "actual": validation["target"].to_numpy(float),
                        "prediction": validation_prediction,
                        "quantile": quantile,
                        "model_name": selected_name,
                        "model_version": model_version,
                        "selection_metric": selection_metric,
                    }
                )
            )
            # Refit the validation-selected candidate on all pre-test rows only.
            model = create_quantile_model(
                selected_name,
                quantile,
                int(seed) + step * 10_000 + q_index * 100 + 99,
            )
            model.fit(refit[features], refit["target"].to_numpy(float))
            test_prediction = np.clip(model.predict(test[features]), 0.0, None)
            prediction_parts.append(
                pd.DataFrame(
                    {
                        "forecast_origin": test["forecast_origin"].to_numpy(),
                        "target_timestamp": test["target_timestamp"].to_numpy(),
                        "horizon_step": int(step),
                        "target": target,
                        "actual": test["target"].to_numpy(float),
                        "prediction": test_prediction,
                        "quantile": quantile,
                        "model_name": selected_name,
                        "model_version": model_version,
                        "selection_metric": selection_metric,
                    }
                )
            )
            if retain_models:
                models[(int(step), quantile)] = model
            else:
                del model
            del candidate_predictions, candidate_scores
            gc.collect()
        del supervised, train, validation, test, refit
        gc.collect()

    predictions = repair_quantile_monotonicity(pd.concat(prediction_parts, ignore_index=True))
    validation_predictions = repair_quantile_monotonicity(
        pd.concat(validation_parts, ignore_index=True)
    )
    return ProbabilisticForecastBundle(
        predictions=predictions.sort_values(
            ["forecast_origin", "horizon_step", "quantile"]
        ).reset_index(drop=True),
        validation_predictions=validation_predictions.sort_values(
            ["forecast_origin", "horizon_step", "quantile"]
        ).reset_index(drop=True),
        selection=pd.DataFrame(selection_rows),
        models=models,
    )


def quantile_wide_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row per origin/horizon with qXX columns."""

    required = {
        "forecast_origin",
        "target_timestamp",
        "horizon_step",
        "target",
        "actual",
        "prediction",
        "quantile",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"probabilistic frame missing columns: {sorted(missing)}")
    index = ["forecast_origin", "target_timestamp", "horizon_step", "target", "actual"]
    wide = frame.pivot_table(
        index=index,
        columns="quantile",
        values="prediction",
        aggfunc="first",
    ).reset_index()
    rename = {
        column: f"q{int(round(float(column) * 100)):02d}"
        for column in wide.columns
        if isinstance(column, (float, np.floating))
    }
    return wide.rename(columns=rename)


def _fit_grouped_rows(
    supervised: pd.DataFrame,
    features: list[str],
    start: pd.Timestamp | None,
    end: pd.Timestamp,
) -> pd.DataFrame:
    mask = pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(end)
    if start is not None:
        mask &= pd.to_datetime(supervised["target_timestamp"]) >= pd.Timestamp(start)
    return supervised.loc[mask].dropna(subset=features + ["target"]).copy()


def fit_grouped_quantile_forecasts(
    frame: pd.DataFrame,
    target: str,
    group_column: str,
    slot_minutes: int,
    horizon_steps: Iterable[int],
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    quantiles: Iterable[float],
    seed: int,
    model_name: str | Iterable[str] = "hist_gradient_boosting_quantile",
    model_version: str = "objective3.pooled-probabilistic-forecast.v1",
    retain_models: bool = False,
    selection_metric: str = "decision_weighted_pinball",
    pv_overforecast_multiplier: float = 2.0,
    ev_underforecast_multiplier: float = 2.0,
    positive_target_only: bool = False,
) -> ProbabilisticForecastBundle:
    """Fit one shared causal quantile model across logical microgrids.

    Group-specific lag/rolling histories remain isolated.  Deterministic
    one-hot group indicators allow a pooled model to share calendar and shape
    information without assuming that the logical microgrids are physically
    synchronized nodes.  The pooling reduces the full C8-C12 training burden
    while strengthening the multi-task forecasting contribution.
    """

    from .features import causal_grouped_feature_frame, grouped_feature_columns

    work = frame.copy()
    required = {"timestamp", target, group_column}
    missing = required.difference(work.columns)
    if missing:
        raise ValueError(f"grouped probabilistic frame missing columns: {sorted(missing)}")
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    train_end = pd.Timestamp(train_end)
    validation_end = pd.Timestamp(validation_end)
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)
    if not train_end < validation_end < test_start <= test_end:
        raise ValueError("Expected train_end < validation_end < test_start <= test_end")
    steps = tuple(int(step) for step in horizon_steps)
    if not steps or any(step < 1 for step in steps):
        raise ValueError("horizon_steps must contain positive integers")
    qs = tuple(sorted({float(value) for value in quantiles}))
    if not qs or any(not 0.0 < value < 1.0 for value in qs):
        raise ValueError("quantiles must lie strictly between zero and one")
    model_names = (
        (model_name,) if isinstance(model_name, str)
        else tuple(str(value) for value in model_name)
    )
    if not model_names or len(set(model_names)) != len(model_names):
        raise ValueError("model candidates must be non-empty and unique")
    if selection_metric not in {"pinball_loss", "decision_weighted_pinball"}:
        raise ValueError("unsupported probabilistic model selection metric")

    validation_parts: list[pd.DataFrame] = []
    prediction_parts: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    models: dict[tuple[int, float], object] = {}
    monotonic_groups = (
        "forecast_origin",
        "target_timestamp",
        "horizon_step",
        "target",
        group_column,
    )
    for step in steps:
        supervised = causal_grouped_feature_frame(
            work,
            target,
            group_column,
            step,
            slot_minutes,
        )
        features = grouped_feature_columns(supervised)
        train = _fit_grouped_rows(supervised, features, None, train_end)
        validation = _fit_grouped_rows(
            supervised,
            features,
            train_end + pd.Timedelta(microseconds=1),
            validation_end,
        )
        if positive_target_only:
            train = train.loc[pd.to_numeric(train["target"], errors="raise").gt(0)].copy()
            validation = validation.loc[
                pd.to_numeric(validation["target"], errors="raise").gt(0)
            ].copy()
        test = supervised[
            (pd.to_datetime(supervised["forecast_origin"]) >= test_start)
            & (pd.to_datetime(supervised["forecast_origin"]) <= test_end)
            & (pd.to_datetime(supervised["target_timestamp"]) <= test_end)
        ].dropna(subset=features + ["target"])
        if train.empty or validation.empty or test.empty:
            raise ValueError(f"Insufficient grouped causal rows for {target}, horizon {step}")
        refit = _fit_grouped_rows(supervised, features, None, validation_end)
        if positive_target_only:
            refit = refit.loc[pd.to_numeric(refit["target"], errors="raise").gt(0)].copy()
        for q_index, quantile in enumerate(qs):
            candidate_predictions: dict[str, np.ndarray] = {}
            candidate_scores: dict[str, float] = {}
            for model_index, candidate_name in enumerate(model_names):
                candidate = create_quantile_model(
                    candidate_name,
                    quantile,
                    int(seed) + step * 10_000 + q_index * 100 + model_index,
                )
                candidate.fit(train[features], train["target"].to_numpy(float))
                candidate_prediction = np.clip(
                    candidate.predict(validation[features]), 0.0, None
                )
                ordinary_loss = pinball_loss(
                    validation["target"].to_numpy(float),
                    candidate_prediction,
                    quantile,
                )
                weighted_loss = decision_weighted_pinball_loss(
                    validation["target"].to_numpy(float),
                    candidate_prediction,
                    quantile,
                    validation["target_timestamp"],
                    target=target,
                    pv_overforecast_multiplier=pv_overforecast_multiplier,
                    ev_underforecast_multiplier=ev_underforecast_multiplier,
                )
                candidate_predictions[candidate_name] = candidate_prediction
                candidate_scores[candidate_name] = (
                    ordinary_loss if selection_metric == "pinball_loss" else weighted_loss
                )
                selection_rows.append(
                    {
                        "target": target,
                        "horizon_step": int(step),
                        "model_name": candidate_name,
                        "quantile": quantile,
                        "pinball_loss": ordinary_loss,
                        "decision_weighted_pinball": weighted_loss,
                        "selection_metric": selection_metric,
                        "selection_score": candidate_scores[candidate_name],
                        "validation_rows": len(validation),
                        "conditional_on_positive_target": bool(positive_target_only),
                        "training_scope": "pooled_logical_microgrid_shared_model",
                        "group_column": group_column,
                    }
                )
                del candidate
            selected_name = min(
                model_names, key=lambda name: (candidate_scores[name], name)
            )
            validation_prediction = candidate_predictions[selected_name]
            validation_parts.append(
                pd.DataFrame(
                    {
                        "forecast_origin": validation["forecast_origin"].to_numpy(),
                        "target_timestamp": validation["target_timestamp"].to_numpy(),
                        "horizon_step": int(step),
                        "target": target,
                        group_column: validation[group_column].astype(str).to_numpy(),
                        "actual": validation["target"].to_numpy(float),
                        "prediction": validation_prediction,
                        "quantile": quantile,
                        "model_name": selected_name,
                        "model_version": model_version,
                        "selection_metric": selection_metric,
                        "training_scope": "pooled_logical_microgrid_shared_model",
                    }
                )
            )
            model = create_quantile_model(
                selected_name,
                quantile,
                int(seed) + step * 10_000 + q_index * 100 + 99,
            )
            model.fit(refit[features], refit["target"].to_numpy(float))
            test_prediction = np.clip(model.predict(test[features]), 0.0, None)
            prediction_parts.append(
                pd.DataFrame(
                    {
                        "forecast_origin": test["forecast_origin"].to_numpy(),
                        "target_timestamp": test["target_timestamp"].to_numpy(),
                        "horizon_step": int(step),
                        "target": target,
                        group_column: test[group_column].astype(str).to_numpy(),
                        "actual": test["target"].to_numpy(float),
                        "prediction": test_prediction,
                        "quantile": quantile,
                        "model_name": selected_name,
                        "model_version": model_version,
                        "selection_metric": selection_metric,
                        "training_scope": "pooled_logical_microgrid_shared_model",
                    }
                )
            )
            if retain_models:
                models[(int(step), quantile)] = model
            else:
                del model
            del candidate_predictions, candidate_scores
            gc.collect()
        del supervised, train, validation, test, refit
        gc.collect()

    predictions = repair_quantile_monotonicity(
        pd.concat(prediction_parts, ignore_index=True),
        group_columns=monotonic_groups,
    )
    validation_predictions = repair_quantile_monotonicity(
        pd.concat(validation_parts, ignore_index=True),
        group_columns=monotonic_groups,
    )
    sort_columns = ["forecast_origin", group_column, "horizon_step", "quantile"]
    return ProbabilisticForecastBundle(
        predictions=predictions.sort_values(sort_columns, kind="stable").reset_index(drop=True),
        validation_predictions=validation_predictions.sort_values(
            sort_columns, kind="stable"
        ).reset_index(drop=True),
        selection=pd.DataFrame(selection_rows),
        models=models,
    )


def fit_grouped_residual_quantile_forecasts(
    frame: pd.DataFrame,
    target: str,
    group_column: str,
    slot_minutes: int,
    horizon_steps: Iterable[int],
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    quantiles: Iterable[float],
    seed: int,
    *,
    train_start: pd.Timestamp | None = None,
    candidates: Iterable[str] = (
        "ridge_residual_quantile",
        "persistence_residual_quantile",
    ),
    calibration_fraction: float = 0.5,
    model_version: str = "objective3.pooled-residual-quantile.v1",
    retain_models: bool = False,
    selection_metric: str = "decision_weighted_pinball",
    pv_overforecast_multiplier: float = 2.0,
    ev_underforecast_multiplier: float = 2.0,
    positive_target_only: bool = False,
) -> ProbabilisticForecastBundle:
    """Fast pooled probabilistic forecasting with validation-isolated calibration.

    Each direct horizon compares a pooled Ridge point model with a causal
    persistence point model.  Training residual quantiles convert the point
    forecast to q10/q50/q90 predictions.  The earlier portion of the pre-test
    validation window selects the candidate using decision-weighted pinball
    loss; the later portion is reserved exclusively for conformal calibration.
    This is computationally light enough for five-seed stress experiments and
    is accurately described as decision-calibrated residual-quantile
    forecasting, not end-to-end differentiable learning.
    """

    from .features import causal_grouped_feature_frame, grouped_feature_columns
    from .model_registry import create_model

    if not 0.0 < float(calibration_fraction) < 1.0:
        raise ValueError("calibration_fraction must lie strictly between zero and one")
    candidate_names = tuple(str(value) for value in candidates)
    allowed = {"ridge_residual_quantile", "persistence_residual_quantile"}
    if not candidate_names or set(candidate_names).difference(allowed):
        raise ValueError(f"residual-quantile candidates must be drawn from {sorted(allowed)}")
    if len(set(candidate_names)) != len(candidate_names):
        raise ValueError("residual-quantile candidates must be unique")
    if selection_metric not in {"pinball_loss", "decision_weighted_pinball"}:
        raise ValueError("unsupported residual-quantile selection metric")
    qs = tuple(sorted({float(value) for value in quantiles}))
    if not qs or any(not 0.0 < value < 1.0 for value in qs):
        raise ValueError("quantiles must lie strictly between zero and one")
    train_end = pd.Timestamp(train_end)
    validation_end = pd.Timestamp(validation_end)
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)
    train_start_ts = pd.Timestamp(train_start) if train_start is not None else None
    if not train_end < validation_end < test_start <= test_end:
        raise ValueError("Expected train_end < validation_end < test_start <= test_end")

    def point_prediction(
        name: str,
        train_frame: pd.DataFrame,
        prediction_frame: pd.DataFrame,
        features: list[str],
        *,
        fit_seed: int,
    ) -> tuple[np.ndarray, object | None]:
        if name == "persistence_residual_quantile":
            return np.clip(
                pd.to_numeric(prediction_frame["lag_0"], errors="raise").to_numpy(float),
                0.0,
                None,
            ), None
        model = create_model("ridge", fit_seed)
        model.fit(train_frame[features], train_frame["target"].to_numpy(float))
        return np.clip(model.predict(prediction_frame[features]), 0.0, None), model

    def residual_offsets(
        name: str,
        fit_frame: pd.DataFrame,
        features: list[str],
        *,
        fit_seed: int,
    ) -> tuple[dict[float, float], object | None]:
        fitted, model = point_prediction(
            name,
            fit_frame,
            fit_frame,
            features,
            fit_seed=fit_seed,
        )
        residual = fit_frame["target"].to_numpy(float) - fitted
        offsets = {quantile: float(np.quantile(residual, quantile)) for quantile in qs}
        return offsets, model

    prediction_parts: list[pd.DataFrame] = []
    calibration_parts: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    models: dict[tuple[int, float], object] = {}
    monotonic_groups = (
        "forecast_origin",
        "target_timestamp",
        "horizon_step",
        "target",
        group_column,
    )
    for step in (int(value) for value in horizon_steps):
        step_prediction_parts: list[pd.DataFrame] = []
        step_calibration_parts: list[pd.DataFrame] = []
        supervised = causal_grouped_feature_frame(
            frame,
            target,
            group_column,
            step,
            slot_minutes,
        )
        features = grouped_feature_columns(supervised)
        target_times = pd.to_datetime(supervised["target_timestamp"])
        train_mask = target_times.le(train_end)
        if train_start_ts is not None:
            train_mask &= target_times.ge(train_start_ts)
        train = supervised.loc[train_mask].dropna(subset=features + ["target"]).copy()
        validation_all = supervised.loc[
            target_times.gt(train_end) & target_times.le(validation_end)
        ].dropna(subset=features + ["target"]).copy()
        if positive_target_only:
            train = train.loc[pd.to_numeric(train["target"], errors="raise").gt(0)].copy()
            validation_all = validation_all.loc[
                pd.to_numeric(validation_all["target"], errors="raise").gt(0)
            ].copy()
        test = supervised.loc[
            pd.to_datetime(supervised["forecast_origin"]).ge(test_start)
            & pd.to_datetime(supervised["forecast_origin"]).le(test_end)
            & target_times.le(test_end)
        ].dropna(subset=features + ["target"]).copy()
        if train.empty or validation_all.empty or test.empty:
            raise ValueError(f"insufficient residual-quantile rows for {target}, horizon {step}")
        ordered_times = np.sort(pd.to_datetime(validation_all["target_timestamp"]).unique())
        split_index = max(1, min(len(ordered_times) - 1, int(np.floor(len(ordered_times) * (1.0 - calibration_fraction)))))
        split_time = pd.Timestamp(ordered_times[split_index - 1])
        selection = validation_all.loc[
            pd.to_datetime(validation_all["target_timestamp"]).le(split_time)
        ].copy()
        calibration = validation_all.loc[
            pd.to_datetime(validation_all["target_timestamp"]).gt(split_time)
        ].copy()
        if selection.empty or calibration.empty:
            raise ValueError("validation window cannot be split into selection and calibration subsets")

        candidate_scores: dict[str, float] = {}
        candidate_quantile_scores: dict[tuple[str, float], tuple[float, float]] = {}
        for candidate_index, candidate in enumerate(candidate_names):
            offsets, model = residual_offsets(
                candidate,
                train,
                features,
                fit_seed=int(seed) + step * 1_000 + candidate_index,
            )
            selection_point, _ = point_prediction(
                candidate,
                train,
                selection,
                features,
                fit_seed=int(seed) + step * 1_000 + candidate_index,
            )
            scores: list[float] = []
            for quantile in qs:
                predicted = np.clip(selection_point + offsets[quantile], 0.0, None)
                ordinary = pinball_loss(selection["target"].to_numpy(float), predicted, quantile)
                weighted = decision_weighted_pinball_loss(
                    selection["target"].to_numpy(float),
                    predicted,
                    quantile,
                    selection["target_timestamp"],
                    target=target,
                    pv_overforecast_multiplier=pv_overforecast_multiplier,
                    ev_underforecast_multiplier=ev_underforecast_multiplier,
                )
                candidate_quantile_scores[(candidate, quantile)] = (ordinary, weighted)
                scores.append(ordinary if selection_metric == "pinball_loss" else weighted)
            candidate_scores[candidate] = float(np.mean(scores))
            del model
        selected = min(candidate_names, key=lambda name: (candidate_scores[name], name))
        refit = pd.concat([train, selection], ignore_index=True, sort=False)
        selected_offsets, selected_model = residual_offsets(
            selected,
            refit,
            features,
            fit_seed=int(seed) + step * 1_000 + 999,
        )
        calibration_point, _ = point_prediction(
            selected,
            refit,
            calibration,
            features,
            fit_seed=int(seed) + step * 1_000 + 999,
        )
        test_point, _ = point_prediction(
            selected,
            refit,
            test,
            features,
            fit_seed=int(seed) + step * 1_000 + 999,
        )
        for candidate in candidate_names:
            for quantile in qs:
                ordinary, weighted = candidate_quantile_scores[(candidate, quantile)]
                selection_rows.append(
                    {
                        "target": target,
                        "horizon_step": step,
                        "model_name": candidate,
                        "quantile": quantile,
                        "pinball_loss": ordinary,
                        "decision_weighted_pinball": weighted,
                        "selection_metric": selection_metric,
                        "selection_score": candidate_scores[candidate],
                        "selected": candidate == selected,
                        "selection_rows": len(selection),
                        "calibration_rows": len(calibration),
                        "training_rows": len(train),
                        "training_scope": "pooled_logical_microgrid_shared_residual_quantile",
                        "group_column": group_column,
                        "conditional_on_positive_target": bool(positive_target_only),
                    }
                )
        for quantile in qs:
            step_calibration_parts.append(
                pd.DataFrame(
                    {
                        "forecast_origin": calibration["forecast_origin"].to_numpy(),
                        "target_timestamp": calibration["target_timestamp"].to_numpy(),
                        "horizon_step": step,
                        "target": target,
                        group_column: calibration[group_column].astype(str).to_numpy(),
                        "actual": calibration["target"].to_numpy(float),
                        "prediction": np.clip(
                            calibration_point + selected_offsets[quantile], 0.0, None
                        ),
                        "quantile": quantile,
                        "model_name": selected,
                        "model_version": model_version,
                        "selection_metric": selection_metric,
                        "training_scope": "pooled_logical_microgrid_shared_residual_quantile",
                    }
                )
            )
            step_prediction_parts.append(
                pd.DataFrame(
                    {
                        "forecast_origin": test["forecast_origin"].to_numpy(),
                        "target_timestamp": test["target_timestamp"].to_numpy(),
                        "horizon_step": step,
                        "target": target,
                        group_column: test[group_column].astype(str).to_numpy(),
                        "actual": test["target"].to_numpy(float),
                        "prediction": np.clip(test_point + selected_offsets[quantile], 0.0, None),
                        "quantile": quantile,
                        "model_name": selected,
                        "model_version": model_version,
                        "selection_metric": selection_metric,
                        "training_scope": "pooled_logical_microgrid_shared_residual_quantile",
                    }
                )
            )
        if retain_models and selected_model is not None:
            models[(step, 0.5)] = selected_model
        elif selected_model is not None:
            del selected_model
        # Repair and compact one horizon at a time so the full 30-day output
        # never requires a second multi-million-row working copy.
        prediction_parts.append(
            repair_quantile_monotonicity(
                pd.concat(step_prediction_parts, ignore_index=True),
                group_columns=monotonic_groups,
            )
        )
        calibration_parts.append(
            repair_quantile_monotonicity(
                pd.concat(step_calibration_parts, ignore_index=True),
                group_columns=monotonic_groups,
            )
        )
        del (
            supervised, train, validation_all, selection, calibration, test, refit,
            calibration_point, test_point, step_prediction_parts, step_calibration_parts,
        )

    predictions = pd.concat(prediction_parts, ignore_index=True)
    calibration_predictions = pd.concat(calibration_parts, ignore_index=True)
    return ProbabilisticForecastBundle(
        predictions=predictions.reset_index(drop=True),
        validation_predictions=calibration_predictions.reset_index(drop=True),
        selection=pd.DataFrame(selection_rows),
        models=models,
    )
