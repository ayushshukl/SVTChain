from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, precision_recall_fscore_support

from .features import assert_causal_schema, causal_feature_frame, feature_columns
from .model_registry import create_event_classifier
from .probabilistic import ProbabilisticForecastBundle, fit_quantile_forecasts


@dataclass(frozen=True)
class EVEventTargets:
    frame: pd.DataFrame
    metadata: dict[str, object]


@dataclass
class StructuredEVForecastBundle:
    arrival_probability: pd.DataFrame
    arrival_metrics: pd.DataFrame
    arrival_count: dict[str, ProbabilisticForecastBundle]
    arrival_energy: dict[str, ProbabilisticForecastBundle]
    dwell: dict[str, ProbabilisticForecastBundle]
    target_frame: pd.DataFrame


def build_ev_event_targets(
    sessions: pd.DataFrame,
    timeline: pd.DatetimeIndex,
    microgrids: Iterable[str],
    slot_minutes: int,
) -> EVEventTargets:
    """Construct aggregate EV-arrival targets without exposing future identities."""

    required = {
        "session_id",
        "microgrid_id",
        "arrival",
        "departure",
        "requested_energy_kwh",
    }
    missing = required.difference(sessions.columns)
    if missing:
        raise ValueError(f"session frame missing EV-event fields: {sorted(missing)}")
    if slot_minutes <= 0:
        raise ValueError("slot_minutes must be positive")
    timeline = pd.DatetimeIndex(pd.to_datetime(timeline)).sort_values()
    if timeline.empty or timeline.has_duplicates:
        raise ValueError("timeline must be non-empty and unique")
    microgrid_ids = tuple(str(value) for value in microgrids)
    if not microgrid_ids or len(set(microgrid_ids)) != len(microgrid_ids):
        raise ValueError("microgrids must be non-empty and unique")

    work = sessions.copy()
    work["arrival"] = pd.to_datetime(work["arrival"])
    work["departure"] = pd.to_datetime(work["departure"])
    if work["microgrid_id"].astype(str).isin(microgrid_ids).sum() != len(work):
        raise ValueError("session frame references an unknown microgrid")
    # Sessions supplied by the canonical pipeline are already aligned.  Floor
    # only for defensive compatibility with raw source frames.
    freq = f"{int(slot_minutes)}min"
    work["arrival_slot"] = work["arrival"].dt.floor(freq)
    work["dwell_slots"] = np.maximum(
        1.0,
        np.ceil(
            (work["departure"] - work["arrival"]).dt.total_seconds()
            / (slot_minutes * 60.0)
        ),
    )
    base = pd.MultiIndex.from_product(
        [timeline, microgrid_ids], names=["timestamp", "microgrid_id"]
    ).to_frame(index=False)
    aggregated = (
        work.groupby(["arrival_slot", "microgrid_id"], as_index=False)
        .agg(
            arrival_count=("session_id", "count"),
            arrival_energy_kwh=("requested_energy_kwh", "sum"),
            mean_dwell_slots=("dwell_slots", "mean"),
        )
        .rename(columns={"arrival_slot": "timestamp"})
    )
    frame = base.merge(
        aggregated,
        on=["timestamp", "microgrid_id"],
        how="left",
        validate="one_to_one",
    )
    frame["arrival_count"] = frame["arrival_count"].fillna(0).astype(int)
    frame["arrival_energy_kwh"] = frame["arrival_energy_kwh"].fillna(0.0)
    frame["mean_dwell_slots"] = frame["mean_dwell_slots"].fillna(0.0)
    frame["arrival_event"] = frame["arrival_count"].gt(0).astype(int)
    return EVEventTargets(
        frame=frame,
        metadata={
            "schema_version": "objective3.ev-event-targets.v1",
            "slot_minutes": int(slot_minutes),
            "microgrids": list(microgrid_ids),
            "sessions": int(len(work)),
            "event_rows": int(frame["arrival_event"].sum()),
            "identity_exposure": "aggregate_targets_only",
        },
    )


def fit_event_probability_forecasts(
    frame: pd.DataFrame,
    *,
    slot_minutes: int,
    horizon_steps: Iterable[int],
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    seed: int,
    classifier_name: str = "hist_gradient_boosting_classifier",
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit direct-horizon arrival-event probabilities using causal features."""

    if not 0.0 < threshold < 1.0:
        raise ValueError("event probability threshold must lie in (0, 1)")
    parts: list[pd.DataFrame] = []
    metrics: list[dict[str, object]] = []
    for step in (int(value) for value in horizon_steps):
        supervised = causal_feature_frame(
            frame[["timestamp", "arrival_event"]],
            "arrival_event",
            step,
            slot_minutes,
        )
        assert_causal_schema(supervised)
        features = feature_columns(supervised)
        train = supervised[
            pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(train_end)
        ].dropna(subset=features + ["target"])
        validation = supervised[
            (pd.to_datetime(supervised["target_timestamp"]) > pd.Timestamp(train_end))
            & (pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(validation_end))
        ].dropna(subset=features + ["target"])
        test = supervised[
            (pd.to_datetime(supervised["forecast_origin"]) >= pd.Timestamp(test_start))
            & (pd.to_datetime(supervised["forecast_origin"]) <= pd.Timestamp(test_end))
            & (pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(test_end))
        ].dropna(subset=features + ["target"])
        if train.empty or validation.empty or test.empty:
            raise ValueError(f"insufficient EV-event rows for horizon {step}")
        # Degenerate sites/horizons are represented by a constant empirical rate.
        unique = np.unique(train["target"].to_numpy(int))
        if len(unique) < 2:
            probability = float(unique[0])
            validation_probability = np.full(len(validation), probability)
            test_probability = np.full(len(test), probability)
        else:
            model = create_event_classifier(classifier_name, int(seed) + step)
            model.fit(train[features], train["target"].to_numpy(int))
            validation_probability = model.predict_proba(validation[features])[:, 1]
            # Refit using training plus validation while preserving the untouched test.
            refit = supervised[
                pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(validation_end)
            ].dropna(subset=features + ["target"])
            model = create_event_classifier(classifier_name, int(seed) + step)
            model.fit(refit[features], refit["target"].to_numpy(int))
            test_probability = model.predict_proba(test[features])[:, 1]
        actual = validation["target"].to_numpy(int)
        labels = (validation_probability >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual,
            labels,
            average="binary",
            zero_division=0,
        )
        metrics.append(
            {
                "horizon_step": step,
                "classifier": classifier_name,
                "validation_rows": len(validation),
                "event_rate": float(actual.mean()),
                "brier_score": float(brier_score_loss(actual, validation_probability)),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "threshold": float(threshold),
            }
        )
        parts.append(
            pd.DataFrame(
                {
                    "forecast_origin": test["forecast_origin"].to_numpy(),
                    "target_timestamp": test["target_timestamp"].to_numpy(),
                    "horizon_step": step,
                    "actual": test["target"].to_numpy(int),
                    "arrival_probability": np.clip(test_probability, 0.0, 1.0),
                    "classifier": classifier_name,
                    "model_version": "objective3.structured-ev.v1",
                }
            )
        )
    return pd.concat(parts, ignore_index=True), pd.DataFrame(metrics)


def fit_structured_ev_forecasts(
    target_frame: pd.DataFrame,
    *,
    microgrids: Iterable[str],
    slot_minutes: int,
    horizon_steps: Iterable[int],
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    quantiles: Iterable[float],
    seed: int,
    classifier_name: str,
    threshold: float,
    quantile_model_names: Iterable[str] | str = "gradient_boosting_quantile",
    selection_metric: str = "decision_weighted_pinball",
    pv_overforecast_multiplier: float = 2.0,
    ev_underforecast_multiplier: float = 2.0,
) -> StructuredEVForecastBundle:
    probability_parts: list[pd.DataFrame] = []
    metric_parts: list[pd.DataFrame] = []
    count: dict[str, ProbabilisticForecastBundle] = {}
    energy: dict[str, ProbabilisticForecastBundle] = {}
    dwell: dict[str, ProbabilisticForecastBundle] = {}
    for mg_index, microgrid in enumerate(microgrids):
        frame = target_frame.loc[
            target_frame["microgrid_id"].astype(str).eq(str(microgrid))
        ].sort_values("timestamp")
        probability, event_metrics = fit_event_probability_forecasts(
            frame,
            slot_minutes=slot_minutes,
            horizon_steps=horizon_steps,
            train_end=train_end,
            validation_end=validation_end,
            test_start=test_start,
            test_end=test_end,
            seed=int(seed) + mg_index * 1000,
            classifier_name=classifier_name,
            threshold=threshold,
        )
        probability["microgrid_id"] = microgrid
        event_metrics["microgrid_id"] = microgrid
        probability_parts.append(probability)
        metric_parts.append(event_metrics)
        for target, store in (
            ("arrival_count", count),
            ("arrival_energy_kwh", energy),
            ("mean_dwell_slots", dwell),
        ):
            store[str(microgrid)] = fit_quantile_forecasts(
                frame[["timestamp", target]],
                target,
                slot_minutes,
                horizon_steps,
                train_end,
                validation_end,
                test_start,
                test_end,
                quantiles,
                int(seed) + mg_index * 1000 + 100,
                model_name=quantile_model_names,
                retain_models=False,
                selection_metric=selection_metric,
                pv_overforecast_multiplier=pv_overforecast_multiplier,
                ev_underforecast_multiplier=ev_underforecast_multiplier,
                positive_target_only=True,
            )
    return StructuredEVForecastBundle(
        arrival_probability=pd.concat(probability_parts, ignore_index=True),
        arrival_metrics=pd.concat(metric_parts, ignore_index=True),
        arrival_count=count,
        arrival_energy=energy,
        dwell=dwell,
        target_frame=target_frame.copy(),
    )


def fit_grouped_event_probability_forecasts(
    frame: pd.DataFrame,
    *,
    group_column: str,
    slot_minutes: int,
    horizon_steps: Iterable[int],
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    seed: int,
    classifier_name: str = "hist_gradient_boosting_classifier",
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one shared causal EV-arrival classifier across logical microgrids."""

    from .features import causal_grouped_feature_frame, grouped_feature_columns

    if not 0.0 < threshold < 1.0:
        raise ValueError("event probability threshold must lie in (0, 1)")
    required = {"timestamp", group_column, "arrival_event"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"grouped event frame missing columns: {sorted(missing)}")
    parts: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    for step in (int(value) for value in horizon_steps):
        supervised = causal_grouped_feature_frame(
            frame[["timestamp", group_column, "arrival_event"]],
            "arrival_event",
            group_column,
            step,
            slot_minutes,
        )
        features = grouped_feature_columns(supervised)
        train = supervised[
            pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(train_end)
        ].dropna(subset=features + ["target"])
        validation = supervised[
            (pd.to_datetime(supervised["target_timestamp"]) > pd.Timestamp(train_end))
            & (pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(validation_end))
        ].dropna(subset=features + ["target"])
        test = supervised[
            (pd.to_datetime(supervised["forecast_origin"]) >= pd.Timestamp(test_start))
            & (pd.to_datetime(supervised["forecast_origin"]) <= pd.Timestamp(test_end))
            & (pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(test_end))
        ].dropna(subset=features + ["target"])
        if train.empty or validation.empty or test.empty:
            raise ValueError(f"insufficient grouped EV-event rows for horizon {step}")
        unique = np.unique(train["target"].to_numpy(int))
        if len(unique) < 2:
            probability = float(unique[0])
            validation_probability = np.full(len(validation), probability)
            test_probability = np.full(len(test), probability)
        else:
            model = create_event_classifier(classifier_name, int(seed) + step)
            model.fit(train[features], train["target"].to_numpy(int))
            validation_probability = model.predict_proba(validation[features])[:, 1]
            refit = supervised[
                pd.to_datetime(supervised["target_timestamp"]) <= pd.Timestamp(validation_end)
            ].dropna(subset=features + ["target"])
            model = create_event_classifier(classifier_name, int(seed) + step)
            model.fit(refit[features], refit["target"].to_numpy(int))
            test_probability = model.predict_proba(test[features])[:, 1]
        validation_scored = validation[[group_column, "target"]].copy()
        validation_scored["probability"] = np.clip(validation_probability, 0.0, 1.0)
        for group, scored in validation_scored.groupby(group_column, sort=True):
            actual = scored["target"].to_numpy(int)
            probability_values = scored["probability"].to_numpy(float)
            labels = (probability_values >= threshold).astype(int)
            precision, recall, f1, _ = precision_recall_fscore_support(
                actual,
                labels,
                average="binary",
                zero_division=0,
            )
            metric_rows.append(
                {
                    group_column: str(group),
                    "horizon_step": step,
                    "classifier": classifier_name,
                    "validation_rows": len(scored),
                    "event_rate": float(actual.mean()),
                    "brier_score": float(brier_score_loss(actual, probability_values)),
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1": float(f1),
                    "threshold": float(threshold),
                    "training_scope": "pooled_logical_microgrid_shared_model",
                }
            )
        parts.append(
            pd.DataFrame(
                {
                    "forecast_origin": test["forecast_origin"].to_numpy(),
                    "target_timestamp": test["target_timestamp"].to_numpy(),
                    "horizon_step": step,
                    group_column: test[group_column].astype(str).to_numpy(),
                    "actual": test["target"].to_numpy(int),
                    "arrival_probability": np.clip(test_probability, 0.0, 1.0),
                    "classifier": classifier_name,
                    "model_version": "objective3.pooled-structured-ev.v1",
                    "training_scope": "pooled_logical_microgrid_shared_model",
                }
            )
        )
    return pd.concat(parts, ignore_index=True), pd.DataFrame(metric_rows)


def fit_pooled_structured_ev_forecasts(
    target_frame: pd.DataFrame,
    *,
    microgrids: Iterable[str],
    slot_minutes: int,
    horizon_steps: Iterable[int],
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    quantiles: Iterable[float],
    seed: int,
    classifier_name: str,
    threshold: float,
    quantile_model_names: Iterable[str] | str = "hist_gradient_boosting_quantile",
    residual_quantile_candidates: Iterable[str] = (
        "ridge_residual_quantile",
        "persistence_residual_quantile",
    ),
    use_residual_quantiles: bool = True,
    train_start: pd.Timestamp | None = None,
    calibration_fraction: float = 0.5,
    selection_metric: str = "decision_weighted_pinball",
    pv_overforecast_multiplier: float = 2.0,
    ev_underforecast_multiplier: float = 2.0,
) -> StructuredEVForecastBundle:
    """Fit shared multi-task EV event/count/energy/dwell models.

    The output contract remains per-microgrid so downstream evidence and
    reporting code stay compatible.  Model fitting itself is pooled, which is
    both computationally tractable and a stronger shared-representation
    contribution than five independent copies of the same model.
    """

    from .probabilistic import (
        fit_grouped_quantile_forecasts,
        fit_grouped_residual_quantile_forecasts,
    )

    microgrid_ids = tuple(str(value) for value in microgrids)
    probability, event_metrics = fit_grouped_event_probability_forecasts(
        target_frame,
        group_column="microgrid_id",
        slot_minutes=slot_minutes,
        horizon_steps=horizon_steps,
        train_end=train_end,
        validation_end=validation_end,
        test_start=test_start,
        test_end=test_end,
        seed=seed,
        classifier_name=classifier_name,
        threshold=threshold,
    )
    stores: dict[str, dict[str, ProbabilisticForecastBundle]] = {
        "arrival_count": {},
        "arrival_energy_kwh": {},
        "mean_dwell_slots": {},
    }
    for target in stores:
        common_args = dict(
            frame=target_frame[["timestamp", "microgrid_id", target]],
            target=target,
            group_column="microgrid_id",
            slot_minutes=slot_minutes,
            horizon_steps=horizon_steps,
            train_end=train_end,
            validation_end=validation_end,
            test_start=test_start,
            test_end=test_end,
            quantiles=quantiles,
            seed=int(seed) + 100,
            retain_models=False,
            selection_metric=selection_metric,
            pv_overforecast_multiplier=pv_overforecast_multiplier,
            ev_underforecast_multiplier=ev_underforecast_multiplier,
            positive_target_only=True,
        )
        if use_residual_quantiles:
            pooled = fit_grouped_residual_quantile_forecasts(
                **common_args,
                train_start=train_start,
                candidates=residual_quantile_candidates,
                calibration_fraction=calibration_fraction,
            )
        else:
            pooled = fit_grouped_quantile_forecasts(
                **common_args,
                model_name=quantile_model_names,
            )
        for microgrid in microgrid_ids:
            stores[target][microgrid] = ProbabilisticForecastBundle(
                predictions=pooled.predictions.loc[
                    pooled.predictions["microgrid_id"].astype(str).eq(microgrid)
                ].reset_index(drop=True),
                validation_predictions=pooled.validation_predictions.loc[
                    pooled.validation_predictions["microgrid_id"].astype(str).eq(microgrid)
                ].reset_index(drop=True),
                selection=pooled.selection.assign(microgrid_id=microgrid),
                models={},
            )
    return StructuredEVForecastBundle(
        arrival_probability=probability,
        arrival_metrics=event_metrics,
        arrival_count=stores["arrival_count"],
        arrival_energy=stores["arrival_energy_kwh"],
        dwell=stores["mean_dwell_slots"],
        target_frame=target_frame.copy(),
    )
