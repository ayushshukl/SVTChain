"""Leakage-safe rare-event EV-arrival classifier benchmarks.

This module is deliberately separate from the operational C8--C12 forecast
pipeline.  It answers the reviewer-facing diagnostic question without
silently changing the schedules already reported in the submitted paper.
Every estimator is frozen before the scored January 2019 window.  Probability
calibration and decision-threshold selection use two disjoint, chronologically
ordered pre-test blocks.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from objective3.data.acn_loader import load_acn_sessions
from objective3.data.scenario_builder import (
    MICROGRID_IDS,
    bootstrap_ev_sessions,
)
from objective3.experiments import (
    PreparedExperiment,
    chronological_ev_source_partition,
)
from objective3.forecasting.features import (
    causal_grouped_feature_frame,
    grouped_feature_columns,
)
from objective3.forecasting.structured_ev import build_ev_event_targets
from objective3.paths import DATASETS
from objective3.scheduling.state import align_sessions_to_control_grid


MODEL_VERSION = "objective3.reviewer-revision.ev-event-benchmark.v2"
KEY_COLUMNS = [
    "forecast_origin",
    "target_timestamp",
    "microgrid_id",
    "horizon_step",
]


@dataclass(frozen=True)
class ChronologicalEventSplit:
    train: pd.DataFrame
    calibration: pd.DataFrame
    threshold: pd.DataFrame
    test: pd.DataFrame
    feature_columns: tuple[str, ...]
    audit: dict[str, object]


@dataclass(frozen=True)
class PlattCalibrator:
    """Small deterministic Platt map fitted on a held-out temporal block."""

    intercept: float
    coefficient: float
    identity: bool = False

    def transform(self, probability: Sequence[float] | np.ndarray) -> np.ndarray:
        values = np.clip(np.asarray(probability, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.identity:
            return values
        logits = np.log(values / (1.0 - values))
        score = np.clip(self.intercept + self.coefficient * logits, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-score))


class SeasonalClimatology:
    """Causal group/day/slot empirical-rate baseline with beta smoothing."""

    def __init__(self, smoothing: float = 8.0) -> None:
        if not np.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("seasonal smoothing must be finite and positive")
        self.smoothing = float(smoothing)
        self.global_rate = 0.0
        self.rates: dict[tuple[str, int, int], tuple[int, int]] = {}

    @staticmethod
    def _keys(frame: pd.DataFrame) -> list[tuple[str, int, int]]:
        target = pd.to_datetime(frame["target_timestamp"])
        slot = target.dt.hour * 4 + target.dt.minute // 15
        return list(
            zip(
                frame["microgrid_id"].astype(str),
                target.dt.dayofweek.astype(int),
                slot.astype(int),
                strict=True,
            )
        )

    def fit(self, frame: pd.DataFrame, target: np.ndarray) -> "SeasonalClimatology":
        actual = np.asarray(target, dtype=int)
        if len(frame) != len(actual) or len(actual) == 0:
            raise ValueError("seasonal baseline requires aligned non-empty data")
        self.global_rate = float(actual.mean())
        counts: dict[tuple[str, int, int], list[int]] = {}
        for key, value in zip(self._keys(frame), actual, strict=True):
            aggregate = counts.setdefault(key, [0, 0])
            aggregate[0] += int(value)
            aggregate[1] += 1
        self.rates = {key: (values[0], values[1]) for key, values in counts.items()}
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        values: list[float] = []
        for key in self._keys(frame):
            positive, total = self.rates.get(key, (0, 0))
            probability = (
                positive + self.smoothing * self.global_rate
            ) / (total + self.smoothing)
            values.append(float(probability))
        positive = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
        return np.column_stack([1.0 - positive, positive])


def partition_event_sources(
    canonical: pd.DataFrame,
    *,
    training_days: int,
    calibration_days: int,
    threshold_days: int,
    holdout_fraction: float = 0.30,
) -> pd.DataFrame:
    """Assign complete native arrival days before independently resampling each block.

    Preserve the original operational test pool. Native date collisions across
    different sites are reserved for the later phase. Earlier-site observations
    sharing such a date are quarantined, never moved across cutoffs.
    """
    if not canonical.session_id.is_unique or canonical.session_id.isna().any():
        raise ValueError("Native ACN session IDs must be present and unique")
    if min(training_days, calibration_days, threshold_days) <= 0:
        raise ValueError("Every source block must have positive duration")
    training, test, _ = chronological_ev_source_partition(
        canonical, holdout_fraction=holdout_fraction
    )
    labels = ["train", "calibration", "threshold", "test"]
    total = training_days + calibration_days + threshold_days
    pieces = []
    for site, data in training.groupby("source_site", sort=True):
        g = data.copy()
        days = sorted(g.arrival.dt.date.unique())
        n = len(days)
        if n < 3:
            raise ValueError(f"{site} has insufficient native days for three independent blocks")
        n_tune = min(n - 2, max(1, round(n * threshold_days / total)))
        n_cal = min(n - n_tune - 1, max(1, round(n * calibration_days / total)))
        g["block_index"] = np.searchsorted(
            [days[-n_tune - n_cal], days[-n_tune]], g.arrival.dt.date, side="right"
        )
        pieces.append(g)
    work = pd.concat([*pieces, test.assign(block_index=3)], ignore_index=True)
    work["source_day"] = work.arrival.dt.date.astype(str)
    work["assigned_block"] = work.block_index.map(dict(enumerate(labels)))
    conflict = work.block_index < work.groupby("source_day").block_index.transform("max")
    work["block"] = work.assigned_block.mask(conflict, "quarantine")
    used = work.loc[~conflict]
    if used.groupby("source_day").block.nunique().max() > 1:
        raise AssertionError("A native day belongs to multiple blocks")
    for site, group in used.groupby("source_site"):
        if set(group.block) != set(labels) or not group.sort_values("source_day").block_index.is_monotonic_increasing:
            raise ValueError(f"{site} lacks a valid chronological block after date quarantine")
    return work.drop(columns="block_index").sort_values(
        ["arrival", "source_site", "session_id"], kind="stable"
    ).reset_index(drop=True)


def build_revision_event_frame(
    prepared: PreparedExperiment,
    *,
    slot_minutes: int,
    history_days: int,
    seed: int,
    training_days: int = 180,
    calibration_days: int = 30,
    threshold_days: int = 30,
    source_outputs: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Predict entry into the first full eligible charging slot in every block."""
    test_start = pd.Timestamp(prepared.timeline.min())
    test_end = pd.Timestamp(prepared.timeline.max()) + pd.Timedelta(minutes=slot_minutes)
    if history_days < training_days + calibration_days + threshold_days + 2:
        raise ValueError("History needs at least two days of training-feature warmup")
    history_start = test_start - pd.Timedelta(days=history_days)
    threshold_start = test_start - pd.Timedelta(days=threshold_days)
    calibration_start = threshold_start - pd.Timedelta(days=calibration_days)
    canonical = load_acn_sessions(DATASETS)
    sources = partition_event_sources(
        canonical,
        training_days=training_days,
        calibration_days=calibration_days,
        threshold_days=threshold_days,
        holdout_fraction=float(prepared.scenario.metadata["ev_source_holdout_fraction"]),
    )
    bounds = {
        "train": (history_start, calibration_start),
        "calibration": (calibration_start, threshold_start),
        "threshold": (threshold_start, test_start),
        "test": (test_start, test_end),
    }
    event_parts = []
    lineage = []
    for index, (block, (start, end)) in enumerate(bounds.items()):
        pool = sources.loc[sources.block.eq(block)]
        if block == "test":
            included = prepared.sessions.copy()
            excluded = prepared.excluded_sessions.copy()
        else:
            sampled, _ = bootstrap_ev_sessions(
                pool, start=start, end=end, seed=int(seed) + 7_310_003 + index
            )
            included, excluded = align_sessions_to_control_grid(sampled, slot_minutes)
        both = pd.concat(
            [included.assign(included=True), excluded.assign(included=False)],
            ignore_index=True,
        )
        valid_sources = pool.set_index("session_id")
        if not both.source_session_id.isin(valid_sources.index).all():
            raise AssertionError(f"Unexpected native IDs in {block}")
        for key in ["source_site", "source_day"]:
            if not both[key].eq(both.source_session_id.map(valid_sources[key])).all():
                raise AssertionError(f"Invalid {key} in {block}")
        freq = f"{slot_minutes}min"
        if not (
            both.arrival.eq(pd.to_datetime(both.source_arrival, utc=True).dt.ceil(freq))
            & both.departure.eq(pd.to_datetime(both.source_departure, utc=True).dt.floor(freq))
        ).all():
            raise AssertionError(f"Misaligned targets in {block}")
        if not (included.arrival.ge(start) & included.departure.le(end)).all():
            raise AssertionError(f"Out-of-block assigned session in {block}")
        both["block"] = block
        both["instance_id"] = block + ":" + both.session_id
        lineage.append(both[[
            "block", "instance_id", "source_site", "source_day", "source_session_id",
            "microgrid_id", "scenario_seed", "source_arrival", "source_departure",
            "arrival", "departure", "requested_energy_kwh", "max_charging_kw",
            "included", "exclusion_reason",
        ]].rename(columns={"source_arrival": "rebased_arrival", "source_departure": "rebased_departure"}))
        timeline = pd.date_range(start, end, freq=freq, inclusive="left")
        events = build_ev_event_targets(
            included, timeline, MICROGRID_IDS, slot_minutes
        ).frame
        if int(events.arrival_count.sum()) != len(included):
            raise AssertionError(f"Missed aligned arrivals in {block}")
        events["data_partition"] = block
        event_parts.append(events)
    combined = pd.concat(event_parts, ignore_index=True).sort_values(
        ["timestamp", "microgrid_id"], kind="stable"
    ).reset_index(drop=True)
    sessions = pd.concat(lineage, ignore_index=True)
    if not sessions.instance_id.is_unique:
        raise AssertionError("Session instances must have unique block-qualified IDs")
    if source_outputs is not None:
        source_outputs["ev_event_source_pool.csv"] = sources[[
            "session_id", "source_site", "source_day", "arrival", "departure",
            "source_file", "assigned_block", "block",
        ]].rename(columns={"session_id": "source_session_id", "arrival": "native_arrival",
                           "departure": "native_departure"})
        source_outputs["ev_event_session_lineage.csv"] = sessions
        source_outputs["ev_event_targets.csv"] = combined[[
            "timestamp", "microgrid_id", "arrival_count", "arrival_event", "data_partition"
        ]]
    combined.attrs["source_partition"] = {
        "method": "within_site_native_arrival_day_then_cross_site_date_quarantine",
        "canonical_source_ids": int(len(sources)),
        "source_pool_sizes": {str(k): int(v) for k, v in sources.block.value_counts().items()},
        "source_id_overlaps": int((sessions.groupby("source_session_id").block.nunique() > 1).sum()),
        "source_date_overlaps": int((sessions.groupby("source_day").block.nunique() > 1).sum()),
        "aligned_inclusions": {str(k): int(v) for k, v in sessions.groupby("block").included.sum().items()},
        "source_order_scope": "chronological within each site, simulated across sites",
    }
    combined.attrs["test_start"] = test_start.isoformat()
    return combined


def prepare_chronological_split(
    event_frame: pd.DataFrame,
    *,
    horizon_step: int,
    slot_minutes: int,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    training_days: int,
    calibration_days: int,
    threshold_days: int,
) -> ChronologicalEventSplit:
    """Use origins and targets inside each block while allowing causal lag history."""

    supervised = causal_grouped_feature_frame(
        event_frame[["timestamp", "microgrid_id", "arrival_event"]],
        "arrival_event",
        "microgrid_id",
        int(horizon_step),
        int(slot_minutes),
    )
    features = tuple(grouped_feature_columns(supervised))
    supervised = supervised.dropna(subset=[*features, "target"]).copy()
    supervised["forecast_origin"] = pd.to_datetime(supervised["forecast_origin"])
    supervised["target_timestamp"] = pd.to_datetime(supervised["target_timestamp"])

    start = pd.Timestamp(test_start)
    end = pd.Timestamp(test_end)
    threshold_start = start - pd.Timedelta(days=int(threshold_days))
    calibration_start = threshold_start - pd.Timedelta(days=int(calibration_days))
    training_start = calibration_start - pd.Timedelta(days=int(training_days))
    target = supervised["target_timestamp"]
    origin = supervised["forecast_origin"]

    train = supervised.loc[
        origin.ge(training_start) & target.lt(calibration_start)
    ].copy()
    calibration = supervised.loc[
        origin.ge(calibration_start) & target.lt(threshold_start)
    ].copy()
    threshold = supervised.loc[origin.ge(threshold_start) & target.lt(start)].copy()
    test = supervised.loc[
        origin.ge(start) & target.le(end)
    ].copy()
    blocks = {
        "train": train,
        "calibration": calibration,
        "threshold": threshold,
        "test": test,
    }
    for label, frame in blocks.items():
        if frame.empty:
            raise ValueError(f"{label} block is empty for horizon {horizon_step}")
        labels = frame["target"].to_numpy(int)
        if len(np.unique(labels)) < 2:
            raise ValueError(
                f"{label} block lacks both classes for horizon {horizon_step}"
            )
        if not (frame["target_timestamp"] > frame["forecast_origin"]).all():
            raise AssertionError(f"{label} contains a non-future target")
    if not train["target_timestamp"].max() < calibration["forecast_origin"].min():
        raise AssertionError("training/calibration blocks overlap")
    if not calibration["target_timestamp"].max() < threshold["forecast_origin"].min():
        raise AssertionError("calibration/threshold blocks overlap")
    if not threshold["target_timestamp"].max() < test["forecast_origin"].min():
        raise AssertionError("threshold/test blocks overlap")

    audit: dict[str, object] = {
        "horizon_step": int(horizon_step),
        "training_start": training_start.isoformat(),
        "calibration_start": calibration_start.isoformat(),
        "threshold_start": threshold_start.isoformat(),
        "test_start": start.isoformat(),
        "test_end": end.isoformat(),
        "strict_chronology": True,
        "feature_policy": "origin-or-earlier_lags_and_rolling_windows",
    }
    for label, frame in blocks.items():
        audit[f"{label}_first_origin"] = frame["forecast_origin"].min().isoformat()
        audit[f"{label}_rows"] = int(len(frame))
        audit[f"{label}_events"] = int(frame["target"].sum())
        audit[f"{label}_event_rate"] = float(frame["target"].mean())
        audit[f"{label}_first_target"] = frame["target_timestamp"].min().isoformat()
        audit[f"{label}_last_target"] = frame["target_timestamp"].max().isoformat()
    return ChronologicalEventSplit(
        train=train,
        calibration=calibration,
        threshold=threshold,
        test=test,
        feature_columns=features,
        audit=audit,
    )


def _balanced_sample_weights(target: np.ndarray) -> np.ndarray:
    actual = np.asarray(target, dtype=int)
    counts = np.bincount(actual, minlength=2).astype(float)
    if (counts == 0).any():
        raise ValueError("balanced weights require both classes")
    weights = len(actual) / (2.0 * counts)
    return weights[actual]


def _build_model(name: str, config: Mapping[str, object], seed: int):
    if name == "seasonal_climatology_platt":
        return SeasonalClimatology(float(config["seasonal_smoothing"]))
    if name == "balanced_logistic_platt":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                random_state=int(seed),
                max_iter=1500,
            ),
        )
    if name == "balanced_random_forest_platt":
        return RandomForestClassifier(
            n_estimators=int(config["random_forest_estimators"]),
            max_depth=int(config["random_forest_max_depth"]),
            min_samples_leaf=int(config["random_forest_min_samples_leaf"]),
            class_weight="balanced_subsample",
            random_state=int(seed),
            n_jobs=1,
        )
    if name in {"balanced_hgb_platt", "legacy_hgb_fixed_0p5"}:
        return HistGradientBoostingClassifier(
            random_state=int(seed),
            max_iter=int(config["hgb_max_iter"]),
            max_leaf_nodes=int(config["hgb_max_leaf_nodes"]),
            min_samples_leaf=int(config["hgb_min_samples_leaf"]),
            learning_rate=0.05,
            l2_regularization=0.1,
        )
    raise KeyError(f"unknown reviewer EV model: {name}")


def _fit_platt(probability: np.ndarray, target: np.ndarray, seed: int) -> PlattCalibrator:
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(target, dtype=int)
    if len(np.unique(y)) < 2 or np.allclose(p, p[0]):
        return PlattCalibrator(0.0, 1.0, identity=True)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    model = LogisticRegression(C=1.0, random_state=int(seed), max_iter=1000)
    model.fit(logits, y)
    return PlattCalibrator(
        intercept=float(model.intercept_[0]),
        coefficient=float(model.coef_[0, 0]),
    )


def _predict_positive(model, frame: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    if isinstance(model, SeasonalClimatology):
        probability = model.predict_proba(frame)[:, 1]
    else:
        probability = model.predict_proba(frame[list(features)])[:, 1]
    values = np.asarray(probability, dtype=float)
    if not np.isfinite(values).all():
        raise AssertionError("classifier returned non-finite probabilities")
    return np.clip(values, 0.0, 1.0)


def _ece(target: np.ndarray, probability: np.ndarray, bins: np.ndarray) -> float:
    actual = np.asarray(target, dtype=int)
    predicted = np.asarray(probability, dtype=float)
    indices = np.clip(np.digitize(predicted, bins[1:-1], right=False), 0, len(bins) - 2)
    total = len(actual)
    score = 0.0
    for index in range(len(bins) - 1):
        mask = indices == index
        if mask.any():
            score += float(mask.mean()) * abs(float(predicted[mask].mean()) - float(actual[mask].mean()))
    return float(score if total else np.nan)


def binary_metrics(
    target: Sequence[int] | np.ndarray,
    probability: Sequence[float] | np.ndarray,
    threshold: float,
    *,
    calibration_bins: Sequence[float],
) -> dict[str, float | int]:
    actual = np.asarray(target, dtype=int)
    predicted_probability = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    label = (predicted_probability >= float(threshold)).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, label, average="binary", zero_division=0
    )
    tp = int(((actual == 1) & (label == 1)).sum())
    fp = int(((actual == 0) & (label == 1)).sum())
    fn = int(((actual == 1) & (label == 0)).sum())
    tn = int(((actual == 0) & (label == 0)).sum())
    event_rate = float(actual.mean()) if len(actual) else float("nan")
    mean_probability = float(predicted_probability.mean()) if len(actual) else float("nan")
    return {
        "rows": int(len(actual)),
        "events": int(actual.sum()),
        "event_rate": event_rate,
        "predicted_positive_rows": int(label.sum()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "brier_score": float(brier_score_loss(actual, predicted_probability)),
        "mean_probability": mean_probability,
        "calibration_in_the_large_error": float(mean_probability - event_rate),
        "absolute_calibration_error": float(abs(mean_probability - event_rate)),
        "expected_calibration_error": _ece(
            actual, predicted_probability, np.asarray(calibration_bins, dtype=float)
        ),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
    }


def select_validation_threshold(
    target: Sequence[int] | np.ndarray,
    probability: Sequence[float] | np.ndarray,
    threshold_grid: Iterable[float],
    *,
    calibration_bins: Sequence[float],
) -> tuple[float, dict[str, float | int]]:
    """Select only on the tuning block; deterministic tie-breaking is explicit."""

    candidates = sorted({float(value) for value in threshold_grid})
    if not candidates or candidates[0] <= 0.0 or candidates[-1] >= 1.0:
        raise ValueError("threshold grid must be non-empty and strictly within (0, 1)")
    scored: list[tuple[float, dict[str, float | int]]] = []
    for threshold in candidates:
        scored.append(
            (
                threshold,
                binary_metrics(
                    target,
                    probability,
                    threshold,
                    calibration_bins=calibration_bins,
                ),
            )
        )
    threshold, metrics = sorted(
        scored,
        key=lambda item: (
            -float(item[1]["f1"]),
            -float(item[1]["recall"]),
            float(item[1]["brier_score"]),
            float(item[0]),
        ),
    )[0]
    return float(threshold), metrics


def _fit_one_model(
    name: str,
    split: ChronologicalEventSplit,
    config: Mapping[str, object],
    *,
    horizon_step: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    features = split.feature_columns
    model = _build_model(name, config, int(seed) + int(horizon_step) * 100)
    y_train = split.train["target"].to_numpy(int)
    if isinstance(model, SeasonalClimatology):
        model.fit(split.train, y_train)
    elif name == "balanced_hgb_platt":
        model.fit(
            split.train[list(features)],
            y_train,
            sample_weight=_balanced_sample_weights(y_train),
        )
    else:
        model.fit(split.train[list(features)], y_train)

    calibration_raw = _predict_positive(model, split.calibration, features)
    threshold_raw = _predict_positive(model, split.threshold, features)
    test_raw = _predict_positive(model, split.test, features)
    legacy = name == "legacy_hgb_fixed_0p5"
    calibrator = (
        PlattCalibrator(0.0, 1.0, identity=True)
        if legacy
        else _fit_platt(
            calibration_raw,
            split.calibration["target"].to_numpy(int),
            int(seed) + int(horizon_step) * 100 + 1,
        )
    )
    calibration_probability = calibrator.transform(calibration_raw)
    threshold_probability = calibrator.transform(threshold_raw)
    test_probability = calibrator.transform(test_raw)
    if legacy:
        threshold = 0.5
        tuning_metrics = binary_metrics(
            split.threshold["target"].to_numpy(int),
            threshold_probability,
            threshold,
            calibration_bins=config["calibration_bins"],
        )
        threshold_policy = "fixed_0.5_legacy_reference"
    else:
        threshold, tuning_metrics = select_validation_threshold(
            split.threshold["target"].to_numpy(int),
            threshold_probability,
            config["threshold_grid"],
            calibration_bins=config["calibration_bins"],
        )
        threshold_policy = "validation_only_maximum_f1"

    output = split.test[KEY_COLUMNS + ["target"]].copy()
    output = output.rename(columns={"target": "actual"})
    output["raw_probability"] = test_raw
    output["calibrated_probability"] = test_probability
    output["threshold"] = float(threshold)
    output["predicted_label"] = (test_probability >= threshold).astype(int)
    output["model"] = name
    output["component_model"] = name
    output["validation_selected"] = False
    output["model_version"] = MODEL_VERSION
    output["training_policy"] = "class_balanced" if "balanced" in name else "unweighted"

    calibration_before = binary_metrics(
        split.calibration["target"].to_numpy(int),
        calibration_raw,
        0.5,
        calibration_bins=config["calibration_bins"],
    )
    calibration_after = binary_metrics(
        split.calibration["target"].to_numpy(int),
        calibration_probability,
        0.5,
        calibration_bins=config["calibration_bins"],
    )
    audit: dict[str, object] = {
        "model": name,
        "horizon_step": int(horizon_step),
        "threshold": float(threshold),
        "threshold_policy": threshold_policy,
        "platt_identity": bool(calibrator.identity),
        "platt_intercept": float(calibrator.intercept),
        "platt_coefficient": float(calibrator.coefficient),
        "calibration_rows": int(len(split.calibration)),
        "threshold_tuning_rows": int(len(split.threshold)),
        "calibration_brier_before": calibration_before["brier_score"],
        "calibration_brier_after": calibration_after["brier_score"],
        **{f"validation_{key}": value for key, value in tuning_metrics.items()},
    }
    return output, audit


def _select_models_by_horizon(thresholds: pd.DataFrame) -> dict[int, str]:
    selection: dict[int, str] = {}
    for horizon, group in thresholds.groupby("horizon_step", sort=True):
        ordered = group.sort_values(
            ["validation_f1", "validation_recall", "validation_brier_score", "model"],
            ascending=[False, False, True, True],
            kind="stable",
        )
        selection[int(horizon)] = str(ordered.iloc[0]["model"])
    return selection


def run_event_benchmarks(
    event_frame: pd.DataFrame,
    config: Mapping[str, object],
    *,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> dict[str, pd.DataFrame | dict[str, object]]:
    prediction_parts: list[pd.DataFrame] = []
    threshold_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    for horizon in [int(value) for value in config["horizon_steps"]]:
        print(f"Starting 15-minute horizon step {horizon}", flush=True)
        split = prepare_chronological_split(
            event_frame,
            horizon_step=horizon,
            slot_minutes=int(config["slot_minutes"]),
            test_start=test_start,
            test_end=test_end,
            training_days=int(config["training_days"]),
            calibration_days=int(config["probability_calibration_days"]),
            threshold_days=int(config["threshold_tuning_days"]),
        )
        split_rows.append(split.audit)
        for model_index, name in enumerate(config["models"]):
            predictions, threshold_audit = _fit_one_model(
                str(name),
                split,
                config,
                horizon_step=horizon,
                seed=int(config["seed"]) + model_index * 10_000,
            )
            prediction_parts.append(predictions)
            threshold_rows.append(threshold_audit)

    base_predictions = pd.concat(prediction_parts, ignore_index=True)
    thresholds = pd.DataFrame(threshold_rows)
    selected = _select_models_by_horizon(thresholds)
    selected_parts: list[pd.DataFrame] = []
    for horizon, model in selected.items():
        part = base_predictions.loc[
            base_predictions["horizon_step"].eq(horizon)
            & base_predictions["model"].eq(model)
        ].copy()
        part["component_model"] = model
        part["model"] = "validation_selected_ensemble"
        part["validation_selected"] = True
        selected_parts.append(part)
    predictions = pd.concat(
        [base_predictions, *selected_parts], ignore_index=True
    ).sort_values(["model", *KEY_COLUMNS], kind="stable").reset_index(drop=True)

    if predictions["calibrated_probability"].isna().any():
        raise AssertionError("benchmark predictions contain missing probabilities")
    ensemble = predictions.loc[
        predictions["model"].eq("validation_selected_ensemble")
    ]
    if ensemble.empty or ensemble["actual"].nunique() != 2:
        raise AssertionError("selected ensemble test output is vacuous")
    metadata = {
        "schema_version": MODEL_VERSION,
        "model_selection": {str(key): value for key, value in selected.items()},
        "test_rows_per_model": int(len(ensemble)),
        "test_events": int(ensemble["actual"].sum()),
        "test_event_rate": float(ensemble["actual"].mean()),
        "leakage_policy": (
            "train < probability calibration < threshold tuning < untouched test; "
            "all predictors use values available at or before forecast origin"
        ),
        "probability_classification": "predicted_probability",
        "target_classification": "first_eligible_full_control_slot_arrival",
        "source_partition": event_frame.attrs.get("source_partition", {}),
        "selected_policy_has_both_labels": bool(ensemble["predicted_label"].nunique() == 2),
        "microgrid_semantics": "logical_bootstrapped_behavior_pools_not_synchronized_sites",
    }
    return {
        "predictions": predictions,
        "thresholds": thresholds,
        "splits": pd.DataFrame(split_rows),
        "metadata": metadata,
    }


def summarize_predictions(
    predictions: pd.DataFrame,
    *,
    calibration_bins: Sequence[float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    per_rows: list[dict[str, object]] = []
    for (model, microgrid, horizon), group in predictions.groupby(
        ["model", "microgrid_id", "horizon_step"], sort=True
    ):
        threshold_values = group["threshold"].unique()
        if len(threshold_values) != 1:
            raise AssertionError("one model/horizon must have one selected threshold")
        metrics = binary_metrics(
            group["actual"].to_numpy(int),
            group["calibrated_probability"].to_numpy(float),
            float(threshold_values[0]),
            calibration_bins=calibration_bins,
        )
        per_rows.append(
            {
                "model": model,
                "microgrid_id": microgrid,
                "horizon_step": int(horizon),
                "threshold": float(threshold_values[0]),
                **metrics,
            }
        )
    per_group = pd.DataFrame(per_rows)

    aggregate_rows: list[dict[str, object]] = []
    for model, group in predictions.groupby("model", sort=True):
        metric = binary_metrics(
            group["actual"].to_numpy(int),
            group["calibrated_probability"].to_numpy(float),
            0.5,
            calibration_bins=calibration_bins,
        )
        # Labels were generated by horizon-specific validation thresholds, so
        # recompute confusion-derived metrics from those frozen labels.
        actual = group["actual"].to_numpy(int)
        label = group["predicted_label"].to_numpy(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, label, average="binary", zero_division=0
        )
        metric.update(
            {
                "predicted_positive_rows": int(label.sum()),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "true_positive": int(((actual == 1) & (label == 1)).sum()),
                "false_positive": int(((actual == 0) & (label == 1)).sum()),
                "false_negative": int(((actual == 1) & (label == 0)).sum()),
                "true_negative": int(((actual == 0) & (label == 0)).sum()),
            }
        )
        macro = per_group.loc[per_group["model"].eq(model)]
        aggregate_rows.append(
            {
                "model": model,
                **metric,
                "macro_precision": float(macro["precision"].mean()),
                "macro_recall": float(macro["recall"].mean()),
                "macro_f1": float(macro["f1"].mean()),
                "macro_brier_score": float(macro["brier_score"].mean()),
                "macro_expected_calibration_error": float(
                    macro["expected_calibration_error"].mean()
                ),
            }
        )
    aggregate = pd.DataFrame(aggregate_rows).sort_values(
        ["f1", "brier_score", "model"], ascending=[False, True, True]
    ).reset_index(drop=True)

    bins = np.asarray(calibration_bins, dtype=float)
    bin_rows: list[dict[str, object]] = []
    for model, group in predictions.groupby("model", sort=True):
        probabilities = group["calibrated_probability"].to_numpy(float)
        actual = group["actual"].to_numpy(int)
        indices = np.clip(np.digitize(probabilities, bins[1:-1]), 0, len(bins) - 2)
        for index in range(len(bins) - 1):
            mask = indices == index
            if not mask.any():
                continue
            bin_rows.append(
                {
                    "model": model,
                    "bin_index": index,
                    "bin_lower": float(bins[index]),
                    "bin_upper": float(bins[index + 1]),
                    "rows": int(mask.sum()),
                    "events": int(actual[mask].sum()),
                    "mean_probability": float(probabilities[mask].mean()),
                    "observed_event_rate": float(actual[mask].mean()),
                    "absolute_gap": float(
                        abs(probabilities[mask].mean() - actual[mask].mean())
                    ),
                }
            )
    return per_group, aggregate, pd.DataFrame(bin_rows)


def paired_day_bootstrap(
    predictions: pd.DataFrame,
    *,
    baseline_model: str,
    replicates: int,
    confidence: float,
    seed: int,
) -> pd.DataFrame:
    """Paired nonparametric bootstrap over target local-day clusters."""

    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    if not 0.0 < confidence < 1.0:
        raise ValueError("bootstrap confidence must lie in (0, 1)")
    baseline = predictions.loc[predictions["model"].eq(baseline_model)].copy()
    if baseline.empty:
        raise ValueError(f"baseline model {baseline_model!r} is absent")
    baseline = baseline.rename(
        columns={
            "calibrated_probability": "baseline_probability",
            "predicted_label": "baseline_label",
            "actual": "baseline_actual",
        }
    )
    alpha = (1.0 - float(confidence)) / 2.0
    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, object]] = []
    for candidate_name in sorted(set(predictions["model"]) - {baseline_model}):
        candidate = predictions.loc[predictions["model"].eq(candidate_name)].copy()
        paired = candidate.merge(
            baseline[
                KEY_COLUMNS
                + ["baseline_probability", "baseline_label", "baseline_actual"]
            ],
            on=KEY_COLUMNS,
            how="inner",
            validate="one_to_one",
        )
        if len(paired) != len(candidate) or len(paired) != len(baseline) or not (
            paired["actual"].to_numpy(int) == paired["baseline_actual"].to_numpy(int)
        ).all():
            raise AssertionError(f"unpaired prediction rows for {candidate_name}")
        target_time = pd.to_datetime(paired["target_timestamp"])
        paired["target_local_day"] = target_time.dt.strftime("%Y-%m-%d")
        days = np.asarray(sorted(paired["target_local_day"].unique()), dtype=object)
        # Sampling daily sufficient statistics is algebraically equivalent to
        # resampling every row of each selected day, including all horizons.
        actual = paired["actual"].to_numpy(int)
        candidate_label = paired["predicted_label"].to_numpy(int)
        baseline_label = paired["baseline_label"].to_numpy(int)
        daily = pd.DataFrame({
            "n": np.ones(len(actual), dtype=int),
            "events": actual,
            "ct": actual * candidate_label,
            "bt": actual * baseline_label,
            "cp": candidate_label,
            "bp": baseline_label,
            "brier_gain": (
                (actual - paired["baseline_probability"].to_numpy(float)) ** 2
                - (actual - paired["calibrated_probability"].to_numpy(float)) ** 2
            ),
        }).groupby(paired["target_local_day"].to_numpy()).sum().loc[days]
        samples = rng.choice(len(days), size=(int(replicates), len(days)), replace=True)
        sums = daily.to_numpy()[samples].sum(axis=1)
        n, events, ct, bt, cp, bp, gain = sums.T
        def safe_div(a, b):
            return np.divide(a, b, out=np.zeros_like(a), where=b != 0)
        values = {
            "f1_difference": safe_div(2 * ct, cp + events) - safe_div(2 * bt, bp + events),
            "recall_difference": safe_div(ct - bt, events),
            "brier_reduction": gain / n,
        }
        for metric, samples in values.items():
            array = np.asarray(samples, dtype=float)
            rows.append(
                {
                    "candidate_model": candidate_name,
                    "baseline_model": baseline_model,
                    "metric": metric,
                    "bootstrap_replicates": int(replicates),
                    "cluster_count": int(len(days)),
                    "estimate_mean": float(array.mean()),
                    "ci_lower": float(np.quantile(array, alpha)),
                    "ci_upper": float(np.quantile(array, 1.0 - alpha)),
                    "confidence": float(confidence),
                    "paired_cluster_policy": "target_local_day",
                }
            )
    return pd.DataFrame(rows)


def _short_label(name: str) -> str:
    return {
        "legacy_hgb_fixed_0p5": "Legacy HGB\n0.5 cutoff",
        "seasonal_climatology_platt": "Seasonal\nclimatology",
        "balanced_logistic_platt": "Balanced\nlogistic",
        "balanced_random_forest_platt": "Balanced\nrandom forest",
        "balanced_hgb_platt": "Balanced\nHGB",
        "validation_selected_ensemble": "Validation-selected\npolicy",
    }.get(name, name)


def create_plots(
    predictions: pd.DataFrame,
    per_group: pd.DataFrame,
    aggregate: pd.DataFrame,
    calibration: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    ordered = list(aggregate.sort_values("f1", ascending=False)["model"])

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    labels = [_short_label(value) for value in ordered]
    x = np.arange(len(ordered))
    for axis, metric, title in (
        (axes[0], "recall", "Recall (higher is better)"),
        (axes[1], "f1", "F1 score (higher is better)"),
        (axes[2], "brier_score", "Brier score (lower is better)"),
    ):
        values = aggregate.set_index("model").loc[ordered, metric].to_numpy(float)
        axis.bar(x, values, color="#2878b5")
        axis.set_title(title)
        axis.set_xticks(x, labels, rotation=25, ha="right", fontsize=8)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("EV arrival prediction on the held-out source-day block")
    fig.tight_layout()
    path = output_dir / "Figure_R2_EV_event_model_comparison.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.8))
    for ax, upper, title in zip(
        axes, [1.0, 0.10], ["Full probability range", "Detail near zero"], strict=True
    ):
        for model, group in calibration.groupby("model", sort=True):
            group = group.sort_values("mean_probability")
            ax.plot(
                group["mean_probability"], group["observed_event_rate"],
                marker="o", markersize=4, linewidth=1.35,
                linestyle="--" if model == "validation_selected_ensemble" else "-",
                label=_short_label(str(model)).replace("\n", " "),
            )
        ax.plot([0, upper], [0, upper], "k:", linewidth=1.1, label="Perfect calibration")
        ax.set_xlim(-0.01 * upper, 1.01 * upper)
        ax.set_ylim(-0.01 * upper, 1.01 * upper)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Mean forecast probability")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed frequency")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.2)
    fig.tight_layout(rect=(0.0, 0.095, 1.0, 1.0))
    path = output_dir / "Figure_R2_EV_event_reliability.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    ensemble = per_group.loc[
        per_group["model"].eq("validation_selected_ensemble")
    ].copy()
    matrix = ensemble.pivot(index="microgrid_id", columns="horizon_step", values="f1")
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    image = ax.imshow(matrix.to_numpy(float), aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(np.arange(len(matrix.columns)), matrix.columns)
    ax.set_yticks(np.arange(len(matrix.index)), matrix.index)
    ax.set_xlabel("Forecast horizon (15-minute steps)")
    ax.set_ylabel("Logical microgrid")
    ax.set_title("Test F1 of the selected policy by microgrid and horizon")
    fig.colorbar(image, ax=ax, label="F1")
    fig.tight_layout()
    path = output_dir / "Figure_R2_EV_event_F1_heatmap.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)
    return paths


def write_latex_table(aggregate: pd.DataFrame, path: Path) -> None:
    columns = ["model", "precision", "recall", "f1", "brier_score", "expected_calibration_error"]
    table = aggregate[columns].copy()
    table["model"] = table["model"].map(lambda value: _short_label(str(value)).replace("\n", " "))
    table = table.rename(
        columns={
            "model": "Model",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "brier_score": "Brier",
            "expected_calibration_error": "ECE",
        }
    )
    def escape(value: object) -> str:
        return (
            str(value)
            .replace("\\", r"\textbackslash{}")
            .replace("&", r"\&")
            .replace("%", r"\%")
            .replace("$", r"\$")
            .replace("#", r"\#")
            .replace("_", r"\_")
            .replace("{", r"\{")
            .replace("}", r"\}")
        )

    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        "Model & Precision & Recall & F1 & Brier & ECE \\\\",
        r"\midrule",
    ]
    for row in table.itertuples(index=False, name=None):
        label, *values = row
        rendered = " & ".join(f"{float(value):.4f}" for value in values)
        lines.append(f"{escape(label)} & {rendered} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def sha256_path(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_results(
    results: Mapping[str, pd.DataFrame | dict[str, object]],
    output_dir: Path,
    *,
    config: Mapping[str, object],
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = results["predictions"]
    thresholds = results["thresholds"]
    splits = results["splits"]
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions result must be a DataFrame")
    per_group, aggregate, calibration = summarize_predictions(
        predictions,
        calibration_bins=config["calibration_bins"],
    )
    bootstrap = paired_day_bootstrap(
        predictions,
        baseline_model="legacy_hgb_fixed_0p5",
        replicates=int(config["bootstrap_replicates"]),
        confidence=float(config["bootstrap_confidence"]),
        seed=int(config["seed"]) + 991,
    )
    frames = {
        "ev_event_predictions.csv": predictions,
        "ev_event_validation_thresholds.csv": thresholds,
        "ev_event_split_audit.csv": splits,
        "ev_event_metrics_per_mg_horizon.csv": per_group,
        "ev_event_metrics_aggregate.csv": aggregate,
        "ev_event_calibration_bins.csv": calibration,
        "ev_event_paired_day_bootstrap.csv": bootstrap,
        "Table_R2_EV_event_benchmarks.csv": aggregate[
            [
                "model",
                "precision",
                "recall",
                "f1",
                "brier_score",
                "expected_calibration_error",
                "macro_f1",
            ]
        ],
    }
    for key in ("ev_event_source_pool.csv", "ev_event_session_lineage.csv", "ev_event_targets.csv"):
        if key in results:
            frames[key] = results[key]
    paths: list[Path] = []
    for filename, frame in frames.items():
        path = output_dir / filename
        frame.to_csv(path, index=False)
        paths.append(path)
    latex_path = output_dir / "Table_R2_EV_event_benchmarks.tex"
    write_latex_table(aggregate, latex_path)
    paths.append(latex_path)
    paths.extend(create_plots(predictions, per_group, aggregate, calibration, output_dir))
    manifest = pd.DataFrame(
        [
            {
                "path": path.name,
                "sha256": sha256_path(path),
                "bytes": int(path.stat().st_size),
            }
            for path in sorted(paths)
        ]
    )
    manifest_path = output_dir / "artifact_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    metadata = dict(results["metadata"])
    metadata.update(
        {
            "output_artifact_count_excluding_metadata": int(len(paths) + 1),
            "artifact_manifest_sha256": sha256_path(manifest_path),
            "aggregate_metrics": aggregate.to_dict(orient="records"),
            "paired_uncertainty_method": (
                f"{config['bootstrap_replicates']}-replicate paired nonparametric "
                "bootstrap over target local-day clusters"
            ),
        }
    )
    return metadata


def canonical_json_hash(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(encoded.encode("utf-8")).hexdigest()
