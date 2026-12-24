from __future__ import annotations

import gc
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_HALF_UP
from math import acos, tan
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd

from .config import config_hash, load_config
from .data.acn_loader import load_acn_sessions
from .data.nsrdb_loader import load_nsrdb
from .data.scenario_builder import (
    MICROGRID_IDS,
    Scenario,
    bootstrap_ev_sessions,
    build_five_microgrid_scenario,
    build_uncontrolled_ev_profile,
    scenario_fingerprint,
)
from .evaluation.metrics import summarize_case
from .forecasting.ev_forecast import ev_metrics
from .forecasting.pv_forecast import pv_metrics
from .forecasting.rolling_origin import ForecastBundle, fit_select_and_forecast
from .market.fairness import FairnessWeights
from .market.matching import BuyerBid, SellerOffer, match_trades
from .market.mpc_consistent import (
    mpc_consistent_buyer_quantity,
    mpc_consistent_seller_quantity,
)
from .market.pricing import P2PPricePolicy, RiskAwarePricePolicy
from .network.gauss_seidel import ReferenceRadialNetwork
from .network.screening import screen_trades
from .paths import DATASETS, INTERMEDIATE, ROOT, ensure_result_dirs
from .reproducibility import seed_everything
from .scheduling.baselines import uncontrolled_profile
from .scheduling.receding_horizon import (
    AGGREGATE_EARLIEST_CHARGE,
    CurrentStateBoundary,
    DECISION_PATH_ORDER,
    DECISION_PATH_SCHEMA_VERSION,
    EXACT_FUTURE_ARRIVALS_ONLY,
    ForecastProvider,
    PostDeliveryDecisionConsumer,
    PreDeliveryDecision,
    RUNTIME_DATA_CLASSIFICATION,
    RUNTIME_MEASUREMENT_METHOD,
    simulate_receding_horizon,
)
from .scheduling.state import EVSession, align_sessions_to_control_grid, sessions_from_frame
from .settlement.accounting import settle_delivered_trade
from .settlement.delivered_energy import meter_approved_trade
from .uncertainty.adaptive_guard import apply_asymmetric_guard
from .uncertainty.quantiles import calibrate_residual_quantiles, coverage_report
from .uncertainty.residuals import causal_residuals


CASE_NAMES = (
    "C0_GRID_UNCONTROLLED",
    "C1_REACTIVE_P2P",
    "C2_PV_FORECAST",
    "C3_JOINT_FORECAST",
    "C4_PROPOSED",
    "C5_NO_AC",
    "C6_ORACLE",
    "C7_FULL_DIGITAL_TESTBED",
)


FORECAST_HISTORY_POLICY = "chronological_source_day_holdout_v2"
FORECAST_MODEL_VERSION = "objective3.forecast.chronological-holdout.v2"
EV_SOURCE_HOLDOUT_FRACTION = 0.30
EV_HISTORY_DAYS = 365


@dataclass
class PreparedExperiment:
    scenario: Scenario
    sessions: pd.DataFrame
    excluded_sessions: pd.DataFrame
    timeline: pd.DatetimeIndex
    actual_ev_kw: pd.DataFrame
    historical_pv_kw: pd.DataFrame
    historical_ev_kw: pd.DataFrame


@dataclass
class ForecastArtifacts:
    pv: dict[str, ForecastBundle]
    ev: dict[str, ForecastBundle]
    predictions: pd.DataFrame
    validation: pd.DataFrame
    selection: pd.DataFrame
    coverage: pd.DataFrame


@dataclass
class CaseRunArtifacts:
    intervals: pd.DataFrame
    sessions: pd.DataFrame
    metrics: pd.DataFrame
    network: pd.DataFrame
    settlement: pd.DataFrame
    runtime: pd.DataFrame


@dataclass(frozen=True)
class MatchedCaseRunConfig:
    """Per-run scheduler and synthetic reference-network stress settings."""

    scheduler_grid_limit_kw_per_mg: float | None = None
    scheduler_exchange_limit_kw_per_mg: float | None = None
    reference_branch_limit_scale: float = 1.0
    reference_outaged_branch_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "scheduler_grid_limit_kw_per_mg",
            "scheduler_exchange_limit_kw_per_mg",
        ):
            raw = getattr(self, field_name)
            if raw is None:
                continue
            value = float(raw)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be finite and positive")
            object.__setattr__(self, field_name, value)
        branch_scale = float(self.reference_branch_limit_scale)
        if not np.isfinite(branch_scale) or branch_scale <= 0:
            raise ValueError("reference_branch_limit_scale must be finite and positive")
        object.__setattr__(self, "reference_branch_limit_scale", branch_scale)
        outages = tuple(str(branch_id).strip() for branch_id in self.reference_outaged_branch_ids)
        if any(not branch_id for branch_id in outages):
            raise ValueError("reference outage branch IDs cannot be empty")
        if len(set(outages)) != len(outages):
            raise ValueError("reference outage branch IDs must be unique")
        object.__setattr__(self, "reference_outaged_branch_ids", outages)

    def resolved_scheduler_config(self, base_config: dict[str, object]) -> dict[str, object]:
        config = dict(base_config)
        if self.scheduler_grid_limit_kw_per_mg is not None:
            config["grid_limit_kw_per_mg"] = self.scheduler_grid_limit_kw_per_mg
        if self.scheduler_exchange_limit_kw_per_mg is not None:
            config["exchange_limit_kw_per_mg"] = self.scheduler_exchange_limit_kw_per_mg
        return config

    def as_dict(self) -> dict[str, object]:
        return {
            "scheduler_grid_limit_kw_per_mg": self.scheduler_grid_limit_kw_per_mg,
            "scheduler_exchange_limit_kw_per_mg": self.scheduler_exchange_limit_kw_per_mg,
            "reference_branch_limit_scale": self.reference_branch_limit_scale,
            "reference_outaged_branch_ids": list(self.reference_outaged_branch_ids),
        }


def _fit_forecast_job(arguments: tuple) -> ForecastBundle:
    """Top-level worker entry so Windows spawn can isolate estimator memory."""

    return fit_select_and_forecast(*arguments, retain_models=False)


def _fit_forecast_series(arguments: tuple, isolated_worker: bool) -> ForecastBundle:
    if not isolated_worker:
        return _fit_forecast_job(arguments)
    # Some scikit-learn estimators retain native allocator arenas after fit.
    # A fresh one-task worker bounds memory across the ten independent MG/target
    # series without changing any numerical input or model-selection rule.
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as executor:
        return executor.submit(_fit_forecast_job, arguments).result()


def _timezone_index(series: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(series, utc=True)).tz_convert("America/Los_Angeles")


def _day_digest(days: list[object]) -> str:
    payload = "\n".join(str(day) for day in sorted(days))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chronological_ev_source_partition(
    canonical_sessions: pd.DataFrame,
    *,
    holdout_fraction: float = EV_SOURCE_HOLDOUT_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]]]:
    """Split each ACN site by native source day before scenario bootstrapping.

    The later source-day block is the only pool available to the scored
    scenario.  The earlier block is the only pool available to forecast
    history construction.  Partitioning whole arrival-day clusters avoids
    leaking sessions from a scored cluster into training.
    """

    if not 0.0 < float(holdout_fraction) < 1.0:
        raise ValueError("holdout_fraction must lie strictly between zero and one")
    required = {"source_site", "arrival", "session_id"}
    missing = required.difference(canonical_sessions.columns)
    if missing:
        raise ValueError(f"canonical sessions missing partition fields: {sorted(missing)}")
    work = canonical_sessions.copy()
    work["_source_day"] = pd.to_datetime(work["arrival"], errors="raise").dt.date
    training_parts: list[pd.DataFrame] = []
    scored_parts: list[pd.DataFrame] = []
    audit: dict[str, dict[str, object]] = {}
    for source_site, group in work.groupby("source_site", sort=True):
        days = sorted(group["_source_day"].unique())
        if len(days) < 3:
            raise ValueError(
                f"source site {source_site!r} needs at least three native days for a causal split"
            )
        holdout_days = max(1, int(np.ceil(len(days) * float(holdout_fraction))))
        holdout_days = min(holdout_days, len(days) - 2)
        cutoff = days[-holdout_days]
        training = group.loc[group["_source_day"] < cutoff].copy()
        scored = group.loc[group["_source_day"] >= cutoff].copy()
        if training.empty or scored.empty:
            raise AssertionError(f"empty chronological source partition for {source_site!r}")
        training_days = sorted(training["_source_day"].unique())
        scored_days = sorted(scored["_source_day"].unique())
        if max(training_days) >= min(scored_days):
            raise AssertionError(f"non-causal source-day split for {source_site!r}")
        if set(training["session_id"]).intersection(scored["session_id"]):
            raise AssertionError(f"session leakage across source partitions for {source_site!r}")
        audit[str(source_site)] = {
            "training_day_count": len(training_days),
            "training_first_source_day": str(min(training_days)),
            "training_last_source_day": str(max(training_days)),
            "training_source_day_sha256": _day_digest(training_days),
            "scored_day_count": len(scored_days),
            "scored_first_source_day": str(min(scored_days)),
            "scored_last_source_day": str(max(scored_days)),
            "scored_source_day_sha256": _day_digest(scored_days),
            "strictly_chronological": True,
        }
        training_parts.append(training.drop(columns="_source_day"))
        scored_parts.append(scored.drop(columns="_source_day"))
    training_frame = pd.concat(training_parts, ignore_index=True).sort_values(
        ["arrival", "source_site", "session_id"], kind="stable"
    ).reset_index(drop=True)
    scored_frame = pd.concat(scored_parts, ignore_index=True).sort_values(
        ["arrival", "source_site", "session_id"], kind="stable"
    ).reset_index(drop=True)
    training_frame.attrs.update(canonical_sessions.attrs)
    scored_frame.attrs.update(canonical_sessions.attrs)
    training_frame.attrs["forecast_partition"] = "earlier_native_source_days_only"
    scored_frame.attrs["forecast_partition"] = "later_native_source_days_scored_only"
    return training_frame, scored_frame, audit


def chronological_pv_source_partition(
    source: pd.DataFrame,
    *,
    scored_start: pd.Timestamp,
    scored_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Use pre-window NSRDB days for history and the native window for scoring."""

    if "timestamp" not in source:
        raise ValueError("PV source requires timestamp")
    start = pd.Timestamp(scored_start)
    end = pd.Timestamp(scored_end)
    if end <= start:
        raise ValueError("scored_end must be later than scored_start")
    timestamps = pd.DatetimeIndex(pd.to_datetime(source["timestamp"], errors="raise"))
    if timestamps.tz is None:
        start_cmp = start.tz_localize(None) if start.tzinfo is not None else start
        end_cmp = end.tz_localize(None) if end.tzinfo is not None else end
    else:
        timezone = timestamps.tz
        start_cmp = start.tz_localize(timezone) if start.tzinfo is None else start.tz_convert(timezone)
        end_cmp = end.tz_localize(timezone) if end.tzinfo is None else end.tz_convert(timezone)
    history_mask = timestamps < start_cmp
    scored_mask = (timestamps >= start_cmp) & (timestamps < end_cmp)
    history = source.loc[history_mask].copy().reset_index(drop=True)
    scored = source.loc[scored_mask].copy().reset_index(drop=True)
    if history.empty or scored.empty:
        raise ValueError("PV source lacks a non-empty chronological history/scored partition")
    expected_days = {
        stamp.date()
        for stamp in pd.date_range(start_cmp.normalize(), end_cmp.normalize(), freq="D", inclusive="left")
    }
    scored_days = set(pd.DatetimeIndex(pd.to_datetime(scored["timestamp"])).date)
    missing_days = expected_days.difference(scored_days)
    if missing_days:
        raise ValueError(f"PV scored source window is missing days: {sorted(missing_days)[:5]}")
    history_days = sorted(set(pd.DatetimeIndex(pd.to_datetime(history["timestamp"])).date))
    ordered_scored_days = sorted(scored_days)
    if max(history_days) >= min(ordered_scored_days):
        raise AssertionError("PV training source days are not strictly earlier than scored source days")
    history.attrs.update(source.attrs)
    scored.attrs.update(source.attrs)
    history.attrs["forecast_partition"] = "earlier_native_source_days_only"
    scored.attrs["forecast_partition"] = "native_scored_window_only"
    audit = {
        "training_day_count": len(history_days),
        "training_first_source_day": str(min(history_days)),
        "training_last_source_day": str(max(history_days)),
        "training_source_day_sha256": _day_digest(history_days),
        "scored_day_count": len(ordered_scored_days),
        "scored_first_source_day": str(min(ordered_scored_days)),
        "scored_last_source_day": str(max(ordered_scored_days)),
        "scored_source_day_sha256": _day_digest(ordered_scored_days),
        "strictly_chronological": True,
    }
    return history, scored, audit


def build_causal_ev_history(
    training_sessions: pd.DataFrame,
    *,
    history_end: pd.Timestamp,
    seed: int,
    slot_minutes: int,
    history_days: int = EV_HISTORY_DAYS,
) -> pd.DataFrame:
    """Build a regular pre-test EV history solely from the earlier ACN pool."""

    if history_days <= 0:
        raise ValueError("history_days must be positive")
    end = pd.Timestamp(history_end)
    if end.tzinfo is None:
        end = end.tz_localize("America/Los_Angeles")
    else:
        end = end.tz_convert("America/Los_Angeles")
    start = end - pd.Timedelta(days=int(history_days))
    bootstrapped, _ = bootstrap_ev_sessions(
        training_sessions,
        start=start,
        end=end,
        seed=int(seed) + 2_000_003,
    )
    history = build_uncontrolled_ev_profile(
        bootstrapped,
        start=start,
        end=end,
        resolution_minutes=int(slot_minutes),
    )
    source_days = pd.to_datetime(bootstrapped["source_day"], errors="raise").dt.date
    history.attrs.update(
        {
            "unit": "kW interval-average",
            "provenance": (
                "derived_bootstrap_of_chronologically_prior_acn_source_day_clusters"
            ),
            "forecast_history_policy": FORECAST_HISTORY_POLICY,
            "history_window_start": start.isoformat(),
            "history_window_end_exclusive": end.isoformat(),
            "training_source_day_sha256": _day_digest(sorted(source_days.unique())),
            "heldout_target_values_reused": False,
        }
    )
    return history


def _history_plus_scored_window(
    history: pd.DataFrame,
    scored: pd.DataFrame,
    *,
    value_column: str,
    test_start: pd.Timestamp,
) -> pd.DataFrame:
    """Join disjoint history and scored truth for causal rolling-origin evaluation."""

    for label, frame in (("history", history), ("scored", scored)):
        if not {"timestamp", value_column}.issubset(frame.columns):
            raise ValueError(f"{label} frame lacks timestamp/{value_column}")
    history_ready = history[["timestamp", value_column]].copy()
    scored_ready = scored[["timestamp", value_column]].copy()
    history_ready["timestamp"] = pd.to_datetime(history_ready["timestamp"], utc=True)
    scored_ready["timestamp"] = pd.to_datetime(scored_ready["timestamp"], utc=True)
    boundary = pd.Timestamp(test_start)
    boundary = boundary.tz_localize("UTC") if boundary.tzinfo is None else boundary.tz_convert("UTC")
    if history_ready.empty or history_ready["timestamp"].max() >= boundary:
        raise ValueError("forecast history must end strictly before the scored test window")
    if scored_ready.empty or scored_ready["timestamp"].min() < boundary:
        raise ValueError("scored forecast targets must not precede the test window")
    if set(history_ready["timestamp"]).intersection(scored_ready["timestamp"]):
        raise AssertionError("forecast history and scored window have overlapping timestamps")
    return pd.concat([history_ready, scored_ready], ignore_index=True).sort_values(
        "timestamp", kind="stable"
    ).reset_index(drop=True)


def prepare_experiment(seed: int | None = None) -> PreparedExperiment:
    base = load_config("base")
    scenario_cfg = load_config("scenarios")
    forecast_cfg = load_config("forecasting")
    if forecast_cfg.get("source_partition_policy") != FORECAST_HISTORY_POLICY:
        raise ValueError(
            "forecasting.source_partition_policy must match the implemented causal-history policy"
        )
    seed = int(seed if seed is not None else base["project_seed"])
    seed_everything(seed)
    canonical = load_acn_sessions(DATASETS)
    nsrdb = load_nsrdb(DATASETS, mode="prototype_15min")
    start = pd.Timestamp("2019-01-01T00:00:00-08:00")
    end = start + pd.Timedelta(days=int(base["evaluation_days"]))
    ev_training_source, ev_scored_source, ev_partition = chronological_ev_source_partition(
        canonical,
        holdout_fraction=float(forecast_cfg["ev_source_holdout_fraction"]),
    )
    pv_training_source, pv_scored_source, pv_partition = chronological_pv_source_partition(
        nsrdb,
        scored_start=start,
        scored_end=end,
    )
    scenario = build_five_microgrid_scenario(
        ev_scored_source,
        pv_scored_source,
        start=start,
        end=end,
        seed=seed,
        resolution_minutes=int(base["slot_minutes"]),
        capacity_kw_by_mg={key: float(value) for key, value in scenario_cfg["pv_capacity_kw"].items()},
    )
    scenario_metadata = dict(scenario.metadata)
    scenario_metadata.pop("fingerprint_sha256", None)
    scenario_metadata.update(
        {
            "forecast_history_policy": FORECAST_HISTORY_POLICY,
            "forecast_training_target_realization_reuse": False,
            "ev_source_holdout_fraction": float(forecast_cfg["ev_source_holdout_fraction"]),
            "ev_history_days": int(forecast_cfg["ev_history_days"]),
            "ev_source_day_partition_by_site": ev_partition,
            "pv_source_day_partition": pv_partition,
        }
    )
    scenario_metadata["fingerprint_sha256"] = scenario_fingerprint(
        scenario.sessions,
        scenario.pv,
        scenario_metadata,
        scenario.ev,
    )
    scenario = replace(scenario, metadata=scenario_metadata)
    aligned, excluded = align_sessions_to_control_grid(scenario.sessions, int(base["slot_minutes"]))
    sessions = sessions_from_frame(aligned)
    timeline = _timezone_index(scenario.pv["timestamp"])
    actual_ev = uncontrolled_profile(sessions, timeline, list(MICROGRID_IDS), int(base["slot_minutes"]))
    # The scored scenario is the exact control-grid-eligible session set used
    # by every matched case, not the larger pre-alignment bootstrap preview.
    # Persist a new content fingerprint over those executable inputs so every
    # downstream stage can fail closed on cross-revision/cross-denominator use.
    executable_metadata = dict(scenario.metadata)
    raw_fingerprint = executable_metadata.pop("fingerprint_sha256", None)
    executable_metadata.update(
        {
            "raw_bootstrapped_scenario_fingerprint_sha256": raw_fingerprint,
            "control_grid_alignment": "arrival_ceiling_departure_floor",
            "included_session_count": int(len(aligned)),
            "excluded_session_count": int(len(excluded)),
            "requested_energy_kwh": float(
                pd.to_numeric(aligned["requested_energy_kwh"], errors="raise").sum()
            ),
            "scored_session_policy": "only_full_causal_control_slots",
        }
    )
    executable_metadata["fingerprint_sha256"] = scenario_fingerprint(
        aligned,
        scenario.pv,
        executable_metadata,
        actual_ev,
    )
    scenario = replace(
        scenario,
        sessions=aligned.copy(),
        ev=actual_ev.copy(),
        metadata=executable_metadata,
    )
    # Forecast histories and scored scenarios use disjoint native source-day
    # pools.  Scored truth is appended only inside ``train_forecasts`` for
    # origin-keyed evaluation and is never copied into pre-test rows.
    source_ts = pd.DatetimeIndex(pd.to_datetime(pv_training_source["timestamp"]))
    if source_ts.tz is None:
        source_ts = source_ts.tz_localize("America/Los_Angeles")
    else:
        source_ts = source_ts.tz_convert("America/Los_Angeles")
    historical_pv = pd.DataFrame({"timestamp": source_ts})
    normalized = (
        pv_training_source["ghi_w_m2"].astype(float).clip(lower=0.0) / 1000.0
    ).clip(upper=1.0)
    capacities = scenario_cfg["pv_capacity_kw"]
    for mg in MICROGRID_IDS:
        historical_pv[mg] = normalized.to_numpy() * float(capacities[mg])
    historical_pv.attrs.update(
        {
            "provenance": "capacity_scaled_chronologically_prior_native_nsrdb",
            "forecast_history_policy": FORECAST_HISTORY_POLICY,
            "source_partition": pv_partition,
            "heldout_target_values_reused": False,
        }
    )
    historical_ev = build_causal_ev_history(
        ev_training_source,
        history_end=start,
        seed=seed,
        slot_minutes=int(base["slot_minutes"]),
        history_days=int(forecast_cfg["ev_history_days"]),
    )
    return PreparedExperiment(scenario, aligned, excluded, timeline, actual_ev, historical_pv, historical_ev)


def _selected_models(bundle: ForecastBundle) -> dict[int, str]:
    return {
        int(step): group.sort_values(["RMSE", "model_name"]).iloc[0]["model_name"]
        for step, group in bundle.selection.groupby("horizon_step")
    }


def train_forecasts(
    prepared: PreparedExperiment,
    *,
    retain_bundles: bool = False,
    isolated_workers: bool = True,
) -> ForecastArtifacts:
    base = load_config("base")
    cfg = load_config("forecasting")
    slot = int(base["slot_minutes"])
    steps = [int(x) for x in cfg["scheduler_horizon_steps"]]
    candidates = list(cfg["models"])
    test_start, test_end = prepared.timeline.min(), prepared.timeline.max()
    validation_end = test_start - pd.Timedelta(minutes=slot)
    train_end = validation_end - pd.Timedelta(days=45)
    pv_bundles: dict[str, ForecastBundle] = {}
    ev_bundles: dict[str, ForecastBundle] = {}
    predictions = []
    validation = []
    selections = []
    coverage_rows = []
    for mg_index, mg in enumerate(MICROGRID_IDS):
        pv_frame = _history_plus_scored_window(
            prepared.historical_pv_kw,
            prepared.scenario.pv,
            value_column=mg,
            test_start=test_start,
        )
        pv_frame["timestamp"] = pd.to_datetime(pv_frame["timestamp"], utc=True).dt.tz_convert("America/Los_Angeles")
        pv_bundle = _fit_forecast_series(
            (
                pv_frame.rename(columns={mg: "pv_kw"}), "pv_kw", slot, steps,
                train_end, validation_end, test_start, test_end, candidates,
                int(cfg["random_seed"]) + mg_index, FORECAST_MODEL_VERSION,
            ),
            isolated_workers,
        )
        pv_selected = _selected_models(pv_bundle)
        pv_residual = causal_residuals(pv_bundle.validation_predictions, pv_selected)
        pv_quantiles = calibrate_residual_quantiles(pv_residual, "pv_kw")
        pv_guarded = apply_asymmetric_guard(pv_bundle.predictions, pv_quantiles, "pv_overforecast")
        pv_guarded["microgrid_id"] = mg
        if retain_bundles:
            pv_bundles[mg] = pv_bundle
        predictions.append(pv_guarded)
        coverage_rows.append(coverage_report(pv_guarded).assign(target="pv_kw", microgrid_id=mg))
        val = pv_bundle.validation_predictions.copy(); val["microgrid_id"] = mg; validation.append(val)
        sel = pv_bundle.selection.copy(); sel["microgrid_id"] = mg; selections.append(sel)
        del pv_bundle, pv_frame, pv_residual, pv_quantiles, pv_guarded
        gc.collect()
        ev_frame = _history_plus_scored_window(
            prepared.historical_ev_kw,
            prepared.actual_ev_kw,
            value_column=mg,
            test_start=test_start,
        ).rename(columns={mg: "ev_kw"})
        ev_frame["timestamp"] = pd.to_datetime(ev_frame["timestamp"], utc=True).dt.tz_convert("America/Los_Angeles")
        ev_train_end = test_start - pd.Timedelta(days=90)
        ev_validation_end = test_start - pd.Timedelta(minutes=slot)
        ev_bundle = _fit_forecast_series(
            (
                ev_frame, "ev_kw", slot, steps, ev_train_end, ev_validation_end,
                test_start, test_end, candidates, int(cfg["random_seed"]) + 100 + mg_index,
                FORECAST_MODEL_VERSION,
            ),
            isolated_workers,
        )
        ev_selected = _selected_models(ev_bundle)
        ev_residual = causal_residuals(ev_bundle.validation_predictions, ev_selected)
        ev_quantiles = calibrate_residual_quantiles(ev_residual, "ev_kw")
        ev_guarded = apply_asymmetric_guard(ev_bundle.predictions, ev_quantiles, "ev_underforecast")
        ev_guarded["microgrid_id"] = mg
        if retain_bundles:
            ev_bundles[mg] = ev_bundle
        predictions.append(ev_guarded)
        coverage_rows.append(coverage_report(ev_guarded).assign(target="ev_kw", microgrid_id=mg))
        val = ev_bundle.validation_predictions.copy(); val["microgrid_id"] = mg; validation.append(val)
        sel = ev_bundle.selection.copy(); sel["microgrid_id"] = mg; selections.append(sel)
        del ev_bundle, ev_frame, ev_residual, ev_quantiles, ev_guarded
        gc.collect()
    return ForecastArtifacts(
        pv_bundles,
        ev_bundles,
        pd.concat(predictions, ignore_index=True),
        pd.concat(validation, ignore_index=True),
        pd.concat(selections, ignore_index=True),
        pd.concat(coverage_rows, ignore_index=True),
    )


def _matrix_from_predictions(
    predictions: pd.DataFrame,
    target: str,
    origin: pd.Timestamp,
    horizon: int,
    column: str,
) -> np.ndarray:
    output = np.zeros((len(MICROGRID_IDS), horizon), dtype=float)
    origin_utc = pd.Timestamp(origin).tz_convert("UTC")
    for row_index, mg in enumerate(MICROGRID_IDS):
        rows = predictions[(predictions["target"] == target) & (predictions["microgrid_id"] == mg)].copy()
        rows["origin_utc"] = pd.to_datetime(rows["forecast_origin"], utc=True)
        rows = rows[rows["origin_utc"] == origin_utc]
        mapping = dict(zip(rows["horizon_step"].astype(int), rows[column].astype(float)))
        last = 0.0
        for step in range(1, horizon + 1):
            last = mapping.get(step, last)
            output[row_index, step - 1] = max(0.0, last)
    return output


def _prediction_matrix_cache(
    predictions: pd.DataFrame,
    target: str,
    column: str,
    horizon: int,
) -> dict[int, np.ndarray]:
    """Index forecast vectors once; closed-loop queries must remain O(1)."""

    if column not in predictions:
        raise ValueError(f"forecast artifact has no {column!r} column")
    subset = predictions.loc[
        predictions["target"].eq(target),
        ["microgrid_id", "forecast_origin", "horizon_step", column],
    ].copy()
    subset["origin_key"] = pd.to_datetime(subset["forecast_origin"], utc=True).astype("int64")
    mg_index = {mg: index for index, mg in enumerate(MICROGRID_IDS)}
    cache: dict[int, np.ndarray] = {}
    for row in subset.itertuples(index=False):
        step = int(row.horizon_step)
        mg = str(row.microgrid_id)
        if mg not in mg_index or step < 1 or step > horizon:
            continue
        matrix = cache.setdefault(
            int(row.origin_key),
            np.full((len(MICROGRID_IDS), horizon), np.nan, dtype=float),
        )
        matrix[mg_index[mg], step - 1] = max(0.0, float(getattr(row, column)))
    for matrix in cache.values():
        for mg_row in range(len(MICROGRID_IDS)):
            last = 0.0
            for step in range(horizon):
                value = matrix[mg_row, step]
                if np.isfinite(value):
                    last = value
                else:
                    matrix[mg_row, step] = last
    return cache


def _cached_vector(cache: dict[int, np.ndarray], origin: pd.Timestamp, horizon: int) -> np.ndarray:
    origin_timestamp = pd.Timestamp(origin)
    if origin_timestamp.tzinfo is None:
        origin_timestamp = origin_timestamp.tz_localize("America/Los_Angeles")
    key = int(origin_timestamp.tz_convert("UTC").value)
    matrix = cache.get(key)
    if matrix is None:
        return np.zeros((len(MICROGRID_IDS), horizon))
    if horizon <= matrix.shape[1]:
        return matrix[:, :horizon].copy()
    output = np.empty((len(MICROGRID_IDS), horizon), dtype=float)
    output[:, : matrix.shape[1]] = matrix
    output[:, matrix.shape[1] :] = matrix[:, [-1]]
    return output


def _exact_future_arrival_ev_kw(
    sessions: tuple[EVSession, ...] | list[EVSession],
    origin: pd.Timestamp,
    horizon_slots: int,
    microgrids: tuple[str, ...] | list[str],
    slot_minutes: int,
) -> np.ndarray:
    """Return strict-future earliest-charge demand for future arrivals only.

    This helper is reserved for the C6 oracle provider. Session identities with
    ``arrival <= origin`` are excluded even if their controlled charging now
    differs from an uncontrolled reference profile. Each selected future
    session is projected from its own pristine energy state, so overlapping
    incumbent demand cannot be subtracted from or misattributed to arrivals.
    """

    if horizon_slots <= 0 or slot_minutes <= 0:
        raise ValueError("oracle horizon and slot duration must be positive")
    if not microgrids or len(set(microgrids)) != len(microgrids):
        raise ValueError("oracle microgrid identifiers must be non-empty and unique")
    origin_timestamp = pd.Timestamp(origin)
    index = {microgrid: row for row, microgrid in enumerate(microgrids)}
    state: list[EVSession] = []
    for session in sessions:
        if session.microgrid_id not in index:
            raise ValueError(f"oracle session references unknown microgrid {session.microgrid_id!r}")
        if pd.Timestamp(session.arrival) <= origin_timestamp:
            continue
        if abs(float(session.remaining_energy_kwh) - float(session.requested_energy_kwh)) > 1e-9:
            raise ValueError("future-arrival oracle requires pristine future session states")
        state.append(session.copy())

    interval_hours = slot_minutes / 60.0
    output = np.zeros((len(microgrids), horizon_slots), dtype=float)
    for step in range(1, horizon_slots + 1):
        timestamp = origin_timestamp + pd.Timedelta(minutes=step * slot_minutes)
        for session in state:
            if not session.is_connected(timestamp):
                continue
            delivered = session.deliver(
                min(
                    float(session.remaining_energy_kwh),
                    session.max_charging_kw * interval_hours,
                ),
                interval_hours,
            )
            output[index[session.microgrid_id], step - 1] += delivered / interval_hours
    return output


def forecast_provider(
    artifacts: ForecastArtifacts,
    case: str,
    prepared: PreparedExperiment,
) -> ForecastProvider:
    pred = artifacts.predictions
    pv_column = "safe_prediction" if case in {"C4_PROPOSED", "C5_NO_AC", "C7_FULL_DIGITAL_TESTBED"} else "prediction"
    ev_column = "safe_prediction" if case in {"C4_PROPOSED", "C5_NO_AC", "C7_FULL_DIGITAL_TESTBED"} else "prediction"
    if case == "C6_ORACLE":
        slot_minutes = int(load_config("base")["slot_minutes"])
        pv_idx = prepared.scenario.pv.copy(); pv_idx["timestamp"] = prepared.timeline; pv_idx = pv_idx.set_index("timestamp")
        oracle_sessions = tuple(sessions_from_frame(prepared.sessions))
        def pv_oracle(origin: pd.Timestamp, h: int) -> np.ndarray:
            idx = pd.date_range(
                origin + pd.Timedelta(minutes=slot_minutes),
                periods=h,
                freq=f"{slot_minutes}min",
            )
            return pv_idx.reindex(idx).fillna(0.0)[list(MICROGRID_IDS)].to_numpy(float).T
        def ev_oracle(origin: pd.Timestamp, h: int) -> np.ndarray:
            return _exact_future_arrival_ev_kw(
                oracle_sessions,
                origin,
                h,
                list(MICROGRID_IDS),
                slot_minutes,
            )
        return ForecastProvider(
            pv_oracle,
            ev_oracle,
            "oracle_future_truth_upper_bound",
            ev_semantics=EXACT_FUTURE_ARRIVALS_ONLY,
        )
    cache_horizon = int(load_config("base")["horizon_slots"])
    pv_cache = _prediction_matrix_cache(pred, "pv_kw", pv_column, cache_horizon)
    ev_cache = _prediction_matrix_cache(pred, "ev_kw", ev_column, cache_horizon)
    def pv_fn(origin: pd.Timestamp, h: int) -> np.ndarray:
        return _cached_vector(pv_cache, origin, h)
    def ev_fn(origin: pd.Timestamp, h: int) -> np.ndarray:
        if case == "C2_PV_FORECAST":
            return np.zeros((len(MICROGRID_IDS), h))
        return _cached_vector(ev_cache, origin, h)
    return ForecastProvider(pv_fn, ev_fn, case.lower())


def _physical_base_state(
    group: pd.DataFrame,
    interval_hours: float,
    ev_power_factor_lagging: float,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
]:
    """Build the complete pre-trade state without duplicating buyer load.

    Every scheduled EV load and only PV already used locally are in the base.
    Unsold surplus is curtailed. A screened trade may therefore add seller PV
    injection, while the buyer's scheduled demand stays fixed in the base and
    the slack bus supplies remaining net demand.
    """

    if interval_hours <= 0:
        raise ValueError("interval_hours must be positive")
    if not 0 < ev_power_factor_lagging <= 1:
        raise ValueError("EV power factor must lie in (0, 1]")
    required = {
        "microgrid_id",
        "scheduled_kwh",
        "pv_available_kwh",
        "local_pv_used_kwh",
    }
    missing = required.difference(group.columns)
    if missing:
        raise ValueError(f"interval rows are missing physical state fields: {sorted(missing)}")
    if group["microgrid_id"].duplicated().any():
        raise ValueError("an interval may contain only one row per microgrid")
    base_active_kw: dict[str, float] = {}
    base_reactive_kvar: dict[str, float] = {}
    pv_available_kw: dict[str, float] = {}
    scheduled_ev_kw: dict[str, float] = {}
    local_pv_used_kw: dict[str, float] = {}
    reactive_ratio = tan(acos(ev_power_factor_lagging))
    for row in group.itertuples():
        microgrid = str(row.microgrid_id)
        scheduled_kwh = float(row.scheduled_kwh)
        available_kwh = float(row.pv_available_kwh)
        local_pv_kwh = float(row.local_pv_used_kwh)
        values = np.asarray([scheduled_kwh, available_kwh, local_pv_kwh], dtype=float)
        if not np.isfinite(values).all() or (values < -1e-10).any():
            raise ValueError("scheduled EV and PV interval energy must be finite and non-negative")
        if local_pv_kwh > available_kwh + 1e-8:
            raise ValueError("local PV use cannot exceed available PV")
        scheduled_kw = max(0.0, scheduled_kwh) / interval_hours
        local_pv_kw = max(0.0, local_pv_kwh) / interval_hours
        base_active_kw[microgrid] = local_pv_kw - scheduled_kw
        # PV is unity PF. EV Q remains present even where local PV offsets P.
        base_reactive_kvar[microgrid] = -scheduled_kw * reactive_ratio
        pv_available_kw[microgrid] = max(0.0, available_kwh) / interval_hours
        scheduled_ev_kw[microgrid] = scheduled_kw
        local_pv_used_kw[microgrid] = local_pv_kw
    return (
        base_active_kw,
        base_reactive_kvar,
        pv_available_kw,
        scheduled_ev_kw,
        local_pv_used_kw,
    )


def _screening_evidence(
    screened: object | None,
    *,
    interval_hours: float,
    base_active_kw: dict[str, float],
    base_reactive_kvar: dict[str, float],
    pv_available_kw: dict[str, float],
    scheduled_ev_kw: dict[str, float],
    local_pv_used_kw: dict[str, float],
    ev_power_factor_lagging: float,
) -> dict[str, object]:
    common: dict[str, object] = {
        "base_active_kw_json": json.dumps(base_active_kw, sort_keys=True, separators=(",", ":")),
        "base_reactive_kvar_json": json.dumps(base_reactive_kvar, sort_keys=True, separators=(",", ":")),
        "pv_available_kw_json": json.dumps(pv_available_kw, sort_keys=True, separators=(",", ":")),
        "scheduled_ev_kw_json": json.dumps(scheduled_ev_kw, sort_keys=True, separators=(",", ":")),
        "local_pv_used_kw_json": json.dumps(local_pv_used_kw, sort_keys=True, separators=(",", ":")),
        "pretrade_grid_import_kw_json": json.dumps(
            {microgrid: max(0.0, -value) for microgrid, value in base_active_kw.items()},
            sort_keys=True,
            separators=(",", ":"),
        ),
        "buyer_demand_in_base": True,
        "operating_state_model": "scheduled_ev_and_local_pv_in_base_plus_seller_trade_injection",
        "ev_power_factor_lagging": ev_power_factor_lagging,
        "pv_power_factor": 1.0,
        "full_state_loss_source": "derived_full_operating_state_branch_i2r",
        "trade_loss_source": "derived_nonnegative_incremental_full_state_branch_i2r",
    }
    if screened is None:
        return {
            **common,
            "network_screening_executed": False,
            "base_network_feasible": False,
            "base_converged": False,
            "base_min_voltage_pu": np.nan,
            "base_max_voltage_pu": np.nan,
            "base_max_current_a": np.nan,
            "base_voltage_violations": np.nan,
            "base_current_violations": np.nan,
            "pre_converged": False,
            "pre_min_voltage_pu": np.nan,
            "pre_max_voltage_pu": np.nan,
            "pre_max_current_a": np.nan,
            "pre_voltage_violations": np.nan,
            "pre_current_violations": np.nan,
            "post_converged": False,
            "post_min_voltage_pu": np.nan,
            "post_max_voltage_pu": np.nan,
            "post_max_current_a": np.nan,
            "post_voltage_violations": np.nan,
            "post_current_violations": np.nan,
            "network_interval_feasible": False,
            "network_runtime_ms": 0.0,
            "network_id": "NOT_SCREENED_C5_ABLATION",
            "topology_status": "not_screened_ablation",
            "network_decision_reason": "AC screening intentionally disabled for ablation",
            "base_solver_message": "not evaluated",
            "pre_solver_message": "not evaluated",
            "post_solver_message": "not evaluated",
            "base_total_i2r_loss_kwh": np.nan,
            "full_state_total_i2r_loss_kwh": np.nan,
            "base_power_balance_residual_kwh": np.nan,
            "post_power_balance_residual_kwh": np.nan,
        }
    return {
        **common,
        "network_screening_executed": True,
        "base_network_feasible": bool(screened.base_network_feasible),
        "base_converged": bool(screened.base_result.converged),
        "base_min_voltage_pu": screened.base_min_voltage_pu,
        "base_max_voltage_pu": screened.base_max_voltage_pu,
        "base_max_current_a": screened.base_max_current_a,
        "base_voltage_violations": screened.base_voltage_violations,
        "base_current_violations": screened.base_current_violations,
        "pre_converged": bool(screened.pre_result.converged),
        "pre_min_voltage_pu": screened.pre_min_voltage_pu,
        "pre_max_voltage_pu": screened.pre_max_voltage_pu,
        "pre_max_current_a": screened.pre_max_current_a,
        "pre_voltage_violations": screened.pre_voltage_violations,
        "pre_current_violations": screened.pre_current_violations,
        "post_converged": bool(screened.post_result.converged),
        "post_min_voltage_pu": screened.post_min_voltage_pu,
        "post_max_voltage_pu": screened.post_max_voltage_pu,
        "post_max_current_a": screened.post_max_current_a,
        "post_voltage_violations": screened.post_voltage_violations,
        "post_current_violations": screened.post_current_violations,
        "network_interval_feasible": bool(screened.feasible),
        "network_runtime_ms": screened.network_runtime_ms,
        "network_id": screened.network_id,
        "topology_status": screened.topology_status,
        "network_decision_reason": screened.reason,
        "base_solver_message": screened.base_result.message,
        "pre_solver_message": screened.pre_result.message,
        "post_solver_message": screened.post_result.message,
        "base_total_i2r_loss_kwh": screened.base_result.total_loss_kw * interval_hours,
        "full_state_total_i2r_loss_kwh": screened.post_result.total_loss_kw * interval_hours,
        "base_power_balance_residual_kwh": abs(
            screened.base_result.active_power_balance_residual_kw()
        ) * interval_hours,
        "post_power_balance_residual_kwh": abs(
            screened.post_result.active_power_balance_residual_kw()
        ) * interval_hours,
    }


def _bounded_historical_service_ratio(
    delivered_kwh: float,
    deficit_kwh: float,
    *,
    tolerance_kwh: float = 1e-9,
) -> float:
    """Return a physically bounded cumulative service ratio.

    Trade conservation guarantees that delivered energy cannot materially
    exceed accumulated buyer deficit. Binary floating-point summation can
    nevertheless produce boundary values such as
    ``0.30000000000000004 / 0.3``. Sub-tolerance round-off is clamped to one,
    while material over-delivery remains a hard research-integrity failure.
    """

    delivered = float(delivered_kwh)
    deficit = float(deficit_kwh)
    tolerance = float(tolerance_kwh)
    if not np.isfinite(delivered) or not np.isfinite(deficit):
        raise ValueError("market history must be finite")
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance_kwh must be finite and positive")
    if delivered < -tolerance or deficit < -tolerance:
        raise ValueError("market history cannot be negative")
    delivered = max(0.0, delivered)
    deficit = max(0.0, deficit)
    if deficit <= tolerance:
        if delivered > tolerance:
            raise RuntimeError(
                "cumulative buyer delivery exists without cumulative deficit"
            )
        return 1.0

    allowed_overflow = max(tolerance, abs(deficit) * 1e-12)
    overflow = delivered - deficit
    if overflow > allowed_overflow:
        raise RuntimeError(
            "cumulative buyer delivery exceeds cumulative deficit by "
            f"{overflow:.12g} kWh"
        )
    return min(1.0, max(0.0, delivered / deficit))


def _apply_p2p_and_network(
    intervals: pd.DataFrame,
    case: str,
    use_ac: bool,
    slot_minutes: int,
    *,
    use_fairness: bool,
    enable_trading: bool = True,
    cumulative_buyer_deficit: dict[str, float] | None = None,
    cumulative_buyer_delivery: dict[str, float] | None = None,
    create_settlement: bool = True,
    run_config: MatchedCaseRunConfig | None = None,
    trade_cap_mode: str = "physical",
    risk_pricing: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    market_cfg = load_config("market")
    if trade_cap_mode not in {"physical", "mpc_consistent"}:
        raise ValueError("trade_cap_mode must be 'physical' or 'mpc_consistent'")
    risk_market_cfg = load_config("risk_market") if risk_pricing else {}
    resolved_run_config = run_config or MatchedCaseRunConfig()
    network = ReferenceRadialNetwork(
        branch_limit_scale=resolved_run_config.reference_branch_limit_scale,
        outaged_branch_ids=resolved_run_config.reference_outaged_branch_ids,
    )
    pricing = P2PPricePolicy.from_mapping(market_cfg)
    risk_price_policy = (
        RiskAwarePricePolicy.from_mapping(market_cfg, risk_market_cfg)
        if risk_pricing
        else None
    )
    fairness = (
        FairnessWeights.from_mapping(market_cfg["fairness_weights"])
        if use_fairness
        else FairnessWeights(
            current_deficit=1.0,
            departure_urgency=0.0,
            historical_under_service=0.0,
            forecast_requirement=0.0,
        )
    )
    market_policy = (
        "mpc_consistent_confidence_weighted_water_filling"
        if trade_cap_mode == "mpc_consistent"
        else (
            "causal_fairness_weighted_water_filling"
            if use_fairness
            else (
                "reactive_deficit_proportional"
                if enable_trading
                else "grid_only_no_trade"
            )
        )
    )
    ev_power_factor = float(network.config["assumptions"]["ev_power_factor_lagging"])
    rows = intervals.copy()
    network_rows: list[dict[str, object]] = []
    settlement_rows: list[dict[str, object]] = []
    if cumulative_buyer_deficit is None:
        cumulative_buyer_deficit = {mg: 0.0 for mg in MICROGRID_IDS}
    if cumulative_buyer_delivery is None:
        cumulative_buyer_delivery = {mg: 0.0 for mg in MICROGRID_IDS}
    if set(cumulative_buyer_deficit) != set(MICROGRID_IDS) or set(
        cumulative_buyer_delivery
    ) != set(MICROGRID_IDS):
        raise ValueError("market history must contain every configured microgrid")
    dt = slot_minutes / 60.0
    base_config_tolerance = float(load_config("base")["numeric_tolerance"])
    for timestamp, group in rows.groupby("timestamp", sort=True):
        market_network_started = perf_counter()
        local_hour = pd.Timestamp(timestamp).hour
        tariff_name = (
            "peak" if 16 <= local_hour < 21 else "shoulder" if 8 <= local_hour < 16 else "off_peak"
        )
        interval_grid_tariff = float(market_cfg["grid_tariff_usd_per_kwh"][tariff_name])
        (
            base_active_kw,
            base_reactive_kvar,
            pv_available_kw,
            scheduled_ev_kw,
            local_pv_used_kw,
        ) = _physical_base_state(group, dt, ev_power_factor)
        seller_rows = [
            row for row in group.itertuples()
            if enable_trading and float(row.pretrade_surplus_kwh) > 1e-10
        ]
        sellers = [
            SellerOffer(
                row.microgrid_id,
                (
                    mpc_consistent_seller_quantity(row)
                    if trade_cap_mode == "mpc_consistent"
                    else float(row.pretrade_surplus_kwh)
                ),
                float(market_cfg["feed_in_tariff_usd_per_kwh"]),
                bus_id=row.microgrid_id,
            )
            for row in seller_rows
            if (
                mpc_consistent_seller_quantity(row)
                if trade_cap_mode == "mpc_consistent"
                else float(row.pretrade_surplus_kwh)
            ) > 1e-10
        ]
        prior_service_ratio = {
            mg: _bounded_historical_service_ratio(
                cumulative_buyer_delivery[mg],
                cumulative_buyer_deficit[mg],
                tolerance_kwh=max(1e-9, base_config_tolerance),
            )
            for mg in MICROGRID_IDS
        }
        buyer_rows = [
            row for row in group.itertuples()
            if enable_trading and float(row.pretrade_deficit_kwh) > 1e-10
        ]
        buyers = [
            BuyerBid(
                row.microgrid_id,
                (
                    mpc_consistent_buyer_quantity(row)
                    if trade_cap_mode == "mpc_consistent"
                    else float(row.pretrade_deficit_kwh)
                ),
                interval_grid_tariff,
                urgency=float(getattr(row, "buyer_urgency", 0.0)),
                historical_service_ratio=prior_service_ratio[str(row.microgrid_id)],
                forecast_requirement_kwh=float(getattr(row, "planned_buy_kwh", 0.0)),
                bus_id=row.microgrid_id,
            )
            for row in buyer_rows
            if (
                mpc_consistent_buyer_quantity(row)
                if trade_cap_mode == "mpc_consistent"
                else float(row.pretrade_deficit_kwh)
            ) > 1e-10
        ]
        row_by_microgrid = {str(row.microgrid_id): row for row in group.itertuples()}

        def risk_price(seller: SellerOffer, buyer: BuyerBid) -> float:
            if risk_price_policy is None:
                return pricing.clear_price(
                    interval_grid_tariff,
                    seller_min_price=seller.minimum_price,
                    buyer_max_price=buyer.maximum_price,
                )
            seller_row = row_by_microgrid[seller.seller_id]
            buyer_row = row_by_microgrid[buyer.buyer_id]
            return risk_price_policy.clear_price(
                interval_grid_tariff,
                seller_uncertainty_width_kwh=float(
                    getattr(seller_row, "forecast_uncertainty_width_kwh", 0.0)
                ),
                buyer_uncertainty_width_kwh=float(
                    getattr(buyer_row, "forecast_uncertainty_width_kwh", 0.0)
                ),
                seller_min_price=seller.minimum_price,
                buyer_max_price=buyer.maximum_price,
            )

        raw_proposals = (
            match_trades(
                sellers,
                buyers,
                price_policy=pricing,
                fairness_weights=fairness,
                grid_import_tariff=interval_grid_tariff,
                pricing_function=risk_price if risk_pricing else None,
            )
            if sellers and buyers
            else []
        )
        stamp = pd.Timestamp(timestamp)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("America/Los_Angeles")
        stamp_id = stamp.tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")
        proposals = [
            {
                "trade_id": f"{case}-{stamp_id}-{proposal.trade_id}",
                "seller_id": proposal.seller_id,
                "buyer_id": proposal.buyer_id,
                "proposed_kwh": proposal.proposed_kwh,
                "seller_bus": proposal.seller_bus,
                "buyer_bus": proposal.buyer_bus,
                "unit_energy_price": proposal.unit_energy_price,
                "grid_import_tariff": interval_grid_tariff,
                "feed_in_tariff": float(market_cfg["feed_in_tariff_usd_per_kwh"]),
                "buyer_priority": proposal.buyer_priority,
                "buyer_historical_service_ratio": prior_service_ratio[proposal.buyer_id],
            }
            for proposal in raw_proposals
        ]
        if use_ac:
            screened = screen_trades(
                network,
                proposals,
                interval_hours=dt,
                base_active_kw=base_active_kw,
                base_reactive_kvar=base_reactive_kvar,
                buyer_demand_in_base=True,
                ev_power_factor_lagging=ev_power_factor,
            )
            approved = list(screened.approved_trades)
        else:
            screened = None
            approved = []
            for proposal in proposals:
                approved.append(type("Approved", (), {"trade_id":proposal["trade_id"],"seller_id":proposal["seller_id"],"buyer_id":proposal["buyer_id"],"proposed_kwh":proposal["proposed_kwh"],"approved_sent_kwh":proposal["proposed_kwh"],"received_kwh":proposal["proposed_kwh"],"loss_kwh":0.0,"loss_pct":0.0,"backoff_factor":1.0,"seller_bus":proposal["seller_bus"],"buyer_bus":proposal["buyer_bus"]})())
        evidence = _screening_evidence(
            screened,
            interval_hours=dt,
            base_active_kw=base_active_kw,
            base_reactive_kvar=base_reactive_kvar,
            pv_available_kw=pv_available_kw,
            scheduled_ev_kw=scheduled_ev_kw,
            local_pv_used_kw=local_pv_used_kw,
            ev_power_factor_lagging=ev_power_factor,
        )
        evidence.update(
            {
                "reference_branch_limit_scale": resolved_run_config.reference_branch_limit_scale,
                "reference_outaged_branch_ids_json": json.dumps(
                    resolved_run_config.reference_outaged_branch_ids,
                    separators=(",", ":"),
                ),
                "reference_line_outage_active": bool(
                    resolved_run_config.reference_outaged_branch_ids
                ),
            }
        )
        network_rows.append(
            {
                "timestamp": timestamp,
                "case": case,
                "network_record_type": "interval_state",
                "trade_id": f"{case}-{stamp_id}-NETWORK_STATE",
                "seller_id": "",
                "buyer_id": "",
                "seller_bus": "",
                "buyer_bus": "",
                "proposed_kwh": 0.0,
                "unit_energy_price": np.nan,
                "buyer_priority": np.nan,
                "approved_sent_kwh": 0.0,
                "received_kwh": 0.0,
                "loss_kwh": 0.0,
                "loss_pct": 0.0,
                "backoff_factor": screened.backoff_factor if screened else np.nan,
                "interval_hours": dt,
                "market_policy": market_policy,
                "fairness_enabled": bool(use_fairness),
                "trade_cap_mode": trade_cap_mode,
                "risk_pricing_enabled": bool(risk_pricing),
                **evidence,
            }
        )
        by_buyer = {mg: 0.0 for mg in MICROGRID_IDS}; by_seller = {mg: 0.0 for mg in MICROGRID_IDS}
        for item in approved:
            by_seller[item.seller_id] += item.approved_sent_kwh; by_buyer[item.buyer_id] += item.received_kwh
            proposal = next(p for p in proposals if p["trade_id"] == item.trade_id)
            if create_settlement:
                _sent_observation, _received_observation, delivery = meter_approved_trade(
                    item,
                    pd.Timestamp(timestamp).to_pydatetime(),
                    source_kind="derived",
                )
                settled = settle_delivered_trade(delivery, unit_energy_price=proposal["unit_energy_price"], network_charge_per_kwh=market_cfg["network_charge_usd_per_kwh"], grid_import_tariff=interval_grid_tariff, feed_in_tariff=market_cfg["feed_in_tariff_usd_per_kwh"])
                settlement_rows.append({"timestamp":timestamp,"case":case,**settled.__dict__,"buyer_payment":settled.buyer_payment,"seller_credit":settled.seller_credit,"network_charge":settled.network_charge,"settlement_residual":settled.settlement_residual})
            trade_evidence = dict(evidence)
            trade_evidence["base_total_i2r_loss_kwh"] = np.nan
            trade_evidence["full_state_total_i2r_loss_kwh"] = np.nan
            trade_evidence["base_power_balance_residual_kwh"] = np.nan
            trade_evidence["post_power_balance_residual_kwh"] = np.nan
            network_rows.append(
                {
                    "timestamp": timestamp,
                    "case": case,
                    "network_record_type": "trade",
                    "trade_id": item.trade_id,
                    "seller_id": item.seller_id,
                    "buyer_id": item.buyer_id,
                    "seller_bus": item.seller_bus,
                    "buyer_bus": item.buyer_bus,
                    "proposed_kwh": item.proposed_kwh,
                    "unit_energy_price": proposal["unit_energy_price"],
                    "grid_import_tariff": interval_grid_tariff,
                    "feed_in_tariff": float(market_cfg["feed_in_tariff_usd_per_kwh"]),
                    "buyer_priority": proposal["buyer_priority"],
                    "buyer_historical_service_ratio": proposal[
                        "buyer_historical_service_ratio"
                    ],
                    "approved_sent_kwh": item.approved_sent_kwh,
                    "received_kwh": item.received_kwh,
                    "loss_kwh": item.loss_kwh,
                    "loss_pct": item.loss_pct,
                    "backoff_factor": item.backoff_factor,
                    "interval_hours": dt,
                    "market_policy": market_policy,
                    "fairness_enabled": bool(use_fairness),
                    "trade_cap_mode": trade_cap_mode,
                    "risk_pricing_enabled": bool(risk_pricing),
                    **trade_evidence,
                }
            )
        mask = rows["timestamp"] == timestamp
        for buyer in buyers:
            cumulative_buyer_deficit[buyer.buyer_id] += buyer.quantity_kwh
            cumulative_buyer_delivery[buyer.buyer_id] += by_buyer[buyer.buyer_id]
        for index in rows.index[mask]:
            mg = rows.at[index,"microgrid_id"]; delivered = by_buyer[mg]; sent = by_seller[mg]
            rows.at[index,"p2p_sent_kwh"] = sent; rows.at[index,"p2p_delivered_kwh"] = delivered
            rows.at[index,"grid_import_kwh"] = max(0.0, rows.at[index,"pretrade_deficit_kwh"] - delivered)
            # PV used is the explicitly selected local PV plus exported energy.
            # Computing it from ``pretrade_surplus`` would incorrectly resurrect
            # PV in C0, where the grid-only baseline deliberately sets both local
            # PV use and tradable surplus to zero.
            pv_used = min(
                float(rows.at[index,"pv_available_kwh"]),
                float(rows.at[index,"local_pv_used_kwh"]) + sent,
            )
            rows.at[index,"pv_used_kwh"] = pv_used
            rows.at[index,"pv_curtailment_kwh"] = max(
                0.0, float(rows.at[index,"pv_available_kwh"]) - pv_used
            )
            rows.at[index,"market_historical_service_ratio"] = prior_service_ratio[mg]
            rows.at[index,"market_policy"] = market_policy
            rows.at[index,"fairness_enabled"] = bool(use_fairness)
        rows.loc[mask, "market_network_runtime_ms"] = (
            perf_counter() - market_network_started
        ) * 1000.0
    return rows.fillna({"p2p_sent_kwh":0.0,"p2p_delivered_kwh":0.0}), pd.DataFrame(network_rows), pd.DataFrame(settlement_rows)


def _audit_integer(value: object, scale: int = 1_000_000) -> int:
    number = Decimal(str(value))
    if not number.is_finite() or number < 0:
        raise ValueError("pre-delivery decision values must be finite and non-negative")
    return int(
        (number * Decimal(scale)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    )


def _market_network_commitment_payload(
    timestamp: pd.Timestamp,
    intervals: pd.DataFrame,
    network: pd.DataFrame,
    *,
    case: str = "C7_FULL_DIGITAL_TESTBED",
) -> dict[str, object]:
    """Canonical integer-unit C7 decision; contains no delivery/settlement outcome."""

    logical_time = pd.Timestamp(timestamp)
    if logical_time.tzinfo is None:
        raise ValueError("pre-delivery decision timestamp must be timezone-aware")
    utc_time = logical_time.tz_convert("UTC")
    states = network.loc[network["network_record_type"].eq("interval_state")].copy()
    trades = network.loc[network["network_record_type"].eq("trade")].copy()
    if len(states) != 1:
        raise ValueError("C7 commitment requires exactly one full-state network decision")
    state = states.iloc[0]
    if not bool(state["network_screening_executed"]):
        raise ValueError("C7 commitment requires executed AC screening")
    microgrid_decisions: dict[str, dict[str, int]] = {}
    for row in intervals.sort_values("microgrid_id", kind="stable").itertuples():
        microgrid_decisions[str(row.microgrid_id)] = {
            "scheduled_energy_mwh": _audit_integer(row.scheduled_kwh),
            "local_pv_energy_mwh": _audit_integer(row.local_pv_used_kwh),
            "p2p_sent_energy_mwh": _audit_integer(row.p2p_sent_kwh),
            "p2p_predicted_received_energy_mwh": _audit_integer(
                row.p2p_delivered_kwh
            ),
            "planned_grid_energy_mwh": _audit_integer(row.grid_import_kwh),
            "planned_pv_used_energy_mwh": _audit_integer(row.pv_used_kwh),
            "planned_curtailment_energy_mwh": _audit_integer(
                row.pv_curtailment_kwh
            ),
        }
    # A physically valid interval may contain no P2P trade.  In that case the
    # network evidence consists only of the full-state interval row and the
    # pre-delivery commitment must carry an empty trade list rather than fail
    # because trade-only columns are absent from the DataFrame schema.
    if trades.empty:
        trade_decisions: list[dict[str, object]] = []
    else:
        required_trade_columns = {
            "trade_id",
            "seller_id",
            "buyer_id",
            "seller_bus",
            "buyer_bus",
            "proposed_kwh",
            "approved_sent_kwh",
            "received_kwh",
            "loss_kwh",
            "unit_energy_price",
        }
        missing_trade_columns = sorted(required_trade_columns - set(trades.columns))
        if missing_trade_columns:
            raise ValueError(
                "trade network evidence is missing required columns: "
                + ", ".join(missing_trade_columns)
            )
        trade_decisions = [
            {
                "trade_id": str(row.trade_id),
                "seller_id": str(row.seller_id),
                "buyer_id": str(row.buyer_id),
                "seller_bus": str(row.seller_bus),
                "buyer_bus": str(row.buyer_bus),
                "proposed_energy_mwh": _audit_integer(row.proposed_kwh),
                "network_approved_energy_mwh": _audit_integer(row.approved_sent_kwh),
                "network_predicted_received_energy_mwh": _audit_integer(
                    row.received_kwh
                ),
                "network_predicted_loss_mwh": _audit_integer(row.loss_kwh),
                "unit_price_microcurrency_per_kwh": _audit_integer(
                    row.unit_energy_price
                ),
            }
            for row in trades.sort_values("trade_id", kind="stable").itertuples()
        ]
    return {
        "schema_version": "objective3-market-network-decision/1.0",
        "timestamp_utc": utc_time.isoformat(),
        "case": str(case),
        "decision_classification": (
            "pre_delivery_derived_schedule_and_ac_network_prediction"
        ),
        "causal_stage_order": ["forecast", "schedule", "market", "network"],
        "market_policy": str(state["market_policy"]),
        "fairness_enabled": bool(state["fairness_enabled"]),
        "microgrid_decisions": microgrid_decisions,
        "trades": trade_decisions,
        "network_state": {
            "network_id": str(state["network_id"]),
            "topology_status": str(state["topology_status"]),
            "screening_executed": True,
            "interval_feasible": bool(state["network_interval_feasible"]),
            "post_min_voltage_millipu": _audit_integer(
                state["post_min_voltage_pu"], 1_000
            ),
            "post_max_voltage_millipu": _audit_integer(
                state["post_max_voltage_pu"], 1_000
            ),
            "post_max_current_ma": _audit_integer(
                state["post_max_current_a"], 1_000
            ),
            "post_voltage_violations": int(state["post_voltage_violations"]),
            "post_current_violations": int(state["post_current_violations"]),
            "full_state_total_i2r_loss_mwh": _audit_integer(
                state["full_state_total_i2r_loss_kwh"]
            ),
            "decision_reason": str(state["network_decision_reason"]),
        },
    }


class _C7PreDeliveryMarketNetworkController:
    """Stateful C4-equivalent market/network stage invoked inside each C7 slot."""

    def __init__(
        self,
        slot_minutes: int,
        run_config: MatchedCaseRunConfig | None = None,
        *,
        case: str = "C7_FULL_DIGITAL_TESTBED",
        trade_cap_mode: str = "physical",
        risk_pricing: bool = False,
    ) -> None:
        self.slot_minutes = int(slot_minutes)
        self.run_config = run_config or MatchedCaseRunConfig()
        self.case = str(case)
        self.trade_cap_mode = str(trade_cap_mode)
        self.risk_pricing = bool(risk_pricing)
        self.cumulative_buyer_deficit = {mg: 0.0 for mg in MICROGRID_IDS}
        self.cumulative_buyer_delivery = {mg: 0.0 for mg in MICROGRID_IDS}
        self._network_frames: list[pd.DataFrame] = []

    def decide_before_delivery(
        self,
        timestamp: pd.Timestamp,
        interval_rows: pd.DataFrame,
    ) -> PreDeliveryDecision:
        observed = set(pd.to_datetime(interval_rows["timestamp"], utc=True))
        if observed != {pd.Timestamp(timestamp).tz_convert("UTC")}:
            raise ValueError("C7 controller received rows from a different interval")
        traded, network, settlement = _apply_p2p_and_network(
            interval_rows,
            self.case,
            True,
            self.slot_minutes,
            use_fairness=True,
            cumulative_buyer_deficit=self.cumulative_buyer_deficit,
            cumulative_buyer_delivery=self.cumulative_buyer_delivery,
            create_settlement=False,
            run_config=self.run_config,
            trade_cap_mode=self.trade_cap_mode,
            risk_pricing=self.risk_pricing,
        )
        if not settlement.empty:
            raise AssertionError("C7 settlement was created before physical delivery")
        runtime = float(
            pd.to_numeric(
                traded["market_network_runtime_ms"], errors="raise"
            ).max()
        )
        commitment = _market_network_commitment_payload(
            timestamp, traded, network, case=self.case
        )
        self._network_frames.append(network.copy())
        return PreDeliveryDecision(
            interval_rows=traded,
            network_rows=network,
            commitment_payload=commitment,
            runtime_ms=runtime,
        )

    def record_plan_anchor(self, timestamp: pd.Timestamp, interval_id: str) -> None:
        target = pd.Timestamp(timestamp).tz_convert("UTC")
        matches = 0
        for frame in self._network_frames:
            mask = pd.to_datetime(frame["timestamp"], utc=True).eq(target)
            if mask.any():
                frame.loc[mask, "plan_interval_id"] = interval_id
                frame.loc[mask, "pre_delivery_decision_committed"] = True
                frame.loc[mask, "causal_execution_order"] = (
                    "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
                )
                matches += int(mask.any())
        if matches != 1:
            raise RuntimeError("PlanAnchor could not be linked to one network decision")

    def network_frame(self) -> pd.DataFrame:
        return (
            pd.concat(self._network_frames, ignore_index=True, sort=False)
            if self._network_frames
            else pd.DataFrame()
        )


def _truthy_runtime_value(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().casefold() in {
        "true",
        "1",
        "yes",
        "pass",
        "passed",
        "success",
    }


def _runtime_timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return (
        timestamp.tz_localize("UTC")
        if timestamp.tzinfo is None
        else timestamp.tz_convert("UTC")
    )


def _attach_decision_path_runtime_evidence(
    runtime: pd.DataFrame,
    intervals: pd.DataFrame,
    network: pd.DataFrame,
    *,
    case: str,
    provider: ForecastProvider | None,
    use_ac: bool,
    slot_minutes: int,
) -> pd.DataFrame:
    """Certify same-interval runtime components from their owning artifacts.

    The scheduler emits state/forecast/optimizer/execution facts only after the
    first action is delivered.  This function then joins market and full-state
    AC-screen facts by timestamp.  A row is complete only when every component
    is present for an operational (non-oracle) optimized interval.
    """

    output = runtime.copy()
    if output.empty:
        return output
    if "timestamp" not in output or output["timestamp"].map(_runtime_timestamp).duplicated().any():
        raise ValueError(f"{case} runtime evidence requires one row per control timestamp")

    interval_view = intervals.copy()
    interval_view["_runtime_timestamp"] = interval_view["timestamp"].map(
        _runtime_timestamp
    )
    market_complete: dict[pd.Timestamp, bool] = {}
    for timestamp, group in interval_view.groupby("_runtime_timestamp", sort=True):
        runtimes = pd.to_numeric(
            group.get("market_network_runtime_ms", pd.Series(dtype=float)),
            errors="coerce",
        )
        market_complete[timestamp] = bool(
            len(group) == len(MICROGRID_IDS)
            and set(group["microgrid_id"].astype(str)) == set(MICROGRID_IDS)
            and "market_policy" in group
            and group["market_policy"].astype(str).str.strip().ne("").all()
            and len(runtimes) == len(group)
            and runtimes.notna().all()
            and np.isfinite(runtimes.to_numpy(float)).all()
            and runtimes.ge(0.0).all()
        )

    if network.empty:
        state_view = pd.DataFrame()
    elif "network_record_type" in network:
        state_view = network.loc[
            network["network_record_type"].astype(str).eq("interval_state")
        ].copy()
    else:
        state_view = network.copy()
    ac_complete: dict[pd.Timestamp, bool] = {}
    if not state_view.empty:
        state_view["_runtime_timestamp"] = state_view["timestamp"].map(
            _runtime_timestamp
        )
        for timestamp, group in state_view.groupby("_runtime_timestamp", sort=True):
            network_runtime = pd.to_numeric(
                group.get("network_runtime_ms", pd.Series(dtype=float)),
                errors="coerce",
            )
            ac_complete[timestamp] = bool(
                use_ac
                and len(group) == 1
                and "network_screening_executed" in group
                and _truthy_runtime_value(group["network_screening_executed"].iloc[0])
                and len(network_runtime) == 1
                and network_runtime.notna().all()
                and np.isfinite(network_runtime.to_numpy(float)).all()
                and network_runtime.ge(0.0).all()
            )

    timestamp_keys = output["timestamp"].map(_runtime_timestamp)
    output["market_stage_completed"] = timestamp_keys.map(
        lambda value: market_complete.get(value, False)
    )
    output["ac_screen_stage_completed"] = timestamp_keys.map(
        lambda value: ac_complete.get(value, False)
    )
    operational_causal_provider = bool(
        provider is not None
        and provider.ev_semantics == AGGREGATE_EARLIEST_CHARGE
        and case != "C6_ORACLE"
    )
    output["causal_forecast_stage_completed"] = (
        output["causal_forecast_stage_completed"].map(_truthy_runtime_value)
        & operational_causal_provider
    )
    stage_columns = (
        "state_stage_completed",
        "causal_forecast_stage_completed",
        "optimizer_stage_completed",
        "market_stage_completed",
        "ac_screen_stage_completed",
        "execution_stage_completed",
    )
    complete = output["decision_path_applicable"].map(_truthy_runtime_value)
    for column in stage_columns:
        complete &= output[column].map(_truthy_runtime_value)
    output["decision_path_complete"] = complete
    output["decision_path_schema_version"] = DECISION_PATH_SCHEMA_VERSION
    output["decision_path_order"] = DECISION_PATH_ORDER
    output["control_interval_minutes"] = int(slot_minutes)
    output["runtime_data_classification"] = RUNTIME_DATA_CLASSIFICATION
    output["runtime_measurement_method"] = RUNTIME_MEASUREMENT_METHOD
    output["runtime_path_scope"] = (
        "operational_intervals_with_active_ev_and_successful_optimizer"
    )
    output["runtime_resolution_label"] = f"{int(slot_minutes)}-minute_control_interval"
    output["one_minute_data_claim"] = False
    return output


def _validate_matched_case_invariants(
    sessions: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    required_session_fields = {
        "case",
        "session_id",
        "requested_energy_kwh",
        "served_energy_kwh",
        "unmet_energy_kwh",
    }
    missing = required_session_fields - set(sessions.columns)
    if missing:
        raise AssertionError(f"case output is missing session invariant fields: {sorted(missing)}")
    energy = sessions[
        ["requested_energy_kwh", "served_energy_kwh", "unmet_energy_kwh"]
    ].apply(pd.to_numeric, errors="coerce")
    if energy.isna().any().any() or not np.isfinite(energy.to_numpy(float)).all():
        raise AssertionError("case output contains non-finite session energy")
    residual = (energy.iloc[:, 0] - energy.iloc[:, 1] - energy.iloc[:, 2]).abs()
    if len(residual) and float(residual.max()) > 1e-8:
        raise AssertionError(f"matched-case session energy identity failed: {residual.max()}")

    matched = sessions.loc[
        sessions["case"].astype(str).isin({"C1_REACTIVE_P2P", "C4_PROPOSED"}),
        ["case", "session_id", "requested_energy_kwh"],
    ].copy()
    if set(matched["case"].astype(str)) == {"C1_REACTIVE_P2P", "C4_PROPOSED"}:
        requested = matched.pivot(
            index="session_id",
            columns="case",
            values="requested_energy_kwh",
        )
        if requested.isna().any().any():
            raise AssertionError("C1/C4 do not contain the same canonical session IDs")
        difference = (
            pd.to_numeric(requested["C1_REACTIVE_P2P"], errors="coerce")
            - pd.to_numeric(requested["C4_PROPOSED"], errors="coerce")
        ).abs()
        if difference.isna().any() or (len(difference) and float(difference.max()) > 1e-8):
            raise AssertionError("C1/C4 requested energy differs for a matched session")

    if "interval_energy_balance_error_kwh" not in metrics:
        raise AssertionError("case metrics omit the interval energy-conservation audit")
    interval_error = pd.to_numeric(
        metrics["interval_energy_balance_error_kwh"], errors="coerce"
    )
    if (
        interval_error.isna().any()
        or not np.isfinite(interval_error.to_numpy(float)).all()
        or (len(interval_error) and float(interval_error.max()) > 1e-6)
    ):
        raise AssertionError("matched-case interval energy conservation failed")


def run_matched_cases(
    prepared: PreparedExperiment,
    forecasts: ForecastArtifacts,
    cases: tuple[str, ...] | list[str] = CASE_NAMES[:7],
    *,
    c7_state_boundary: CurrentStateBoundary | None = None,
    c7_post_delivery_consumer: PostDeliveryDecisionConsumer | None = None,
    run_config: MatchedCaseRunConfig | None = None,
) -> CaseRunArtifacts:
    resolved_run_config = run_config or MatchedCaseRunConfig()
    base = load_config("base")
    scheduler_cfg = resolved_run_config.resolved_scheduler_config(load_config("scheduler"))
    slot=int(base["slot_minutes"]); horizon=int(base["horizon_slots"])
    run_evidence = {
        "scheduler_grid_limit_kw_per_mg": float(scheduler_cfg["grid_limit_kw_per_mg"]),
        "scheduler_exchange_limit_kw_per_mg": float(
            scheduler_cfg["exchange_limit_kw_per_mg"]
        ),
        "reference_branch_limit_scale": resolved_run_config.reference_branch_limit_scale,
        "reference_outaged_branch_ids_json": json.dumps(
            resolved_run_config.reference_outaged_branch_ids,
            separators=(",", ":"),
        ),
        "reference_line_outage_active": bool(
            resolved_run_config.reference_outaged_branch_ids
        ),
    }
    sessions = sessions_from_frame(prepared.sessions)
    pv = prepared.scenario.pv.copy(); pv["timestamp"] = prepared.timeline
    all_intervals=[]; all_sessions=[]; all_runtime=[]; all_metrics=[]; all_network=[]; all_settlement=[]
    for case in cases:
        if case == "C7_FULL_DIGITAL_TESTBED" and c7_state_boundary is None:
            raise ValueError("C7 requires a gateway-backed current-state boundary")
        if case == "C7_FULL_DIGITAL_TESTBED" and c7_post_delivery_consumer is None:
            raise ValueError("C7 requires a post-delivery meter/settlement consumer")
        if case in {"C0_GRID_UNCONTROLLED","C1_REACTIVE_P2P"}:
            provider = None
        else:
            provider = forecast_provider(forecasts, case, prepared)
        c7_controller = (
            _C7PreDeliveryMarketNetworkController(slot, resolved_run_config)
            if case == "C7_FULL_DIGITAL_TESTBED"
            else None
        )
        intervals, session_summary, runtime = simulate_receding_horizon(
            case,
            sessions,
            prepared.timeline,
            list(MICROGRID_IDS),
            pv,
            provider,
            slot,
            horizon,
            scheduler_cfg,
            state_boundary=(
                c7_state_boundary if case == "C7_FULL_DIGITAL_TESTBED" else None
            ),
            pre_delivery_controller=c7_controller,
            post_delivery_consumer=(
                c7_post_delivery_consumer
                if case == "C7_FULL_DIGITAL_TESTBED"
                else None
            ),
        )
        for frame in (intervals, session_summary, runtime):
            frame["scenario_id"] = prepared.scenario.scenario_id
            frame["seed"] = prepared.scenario.seed
            for field, value in run_evidence.items():
                frame[field] = value
        use_ac = case != "C5_NO_AC"
        use_fairness = case in {
            "C4_PROPOSED",
            "C5_NO_AC",
            "C6_ORACLE",
            "C7_FULL_DIGITAL_TESTBED",
        }
        if case == "C7_FULL_DIGITAL_TESTBED":
            traded = intervals.copy()
            network = c7_controller.network_frame()
            settlement = c7_post_delivery_consumer.settlement_frame()
            if len(network) == 0:
                raise RuntimeError("C7 produced no pre-delivery network decisions")
        elif case == "C0_GRID_UNCONTROLLED":
            grid_only = intervals.copy()
            grid_only["local_pv_used_kwh"] = 0.0
            grid_only["pretrade_deficit_kwh"] = grid_only["scheduled_kwh"]
            grid_only["pretrade_surplus_kwh"] = 0.0
            traded, network, settlement = _apply_p2p_and_network(
                grid_only,
                case,
                True,
                slot,
                use_fairness=False,
                enable_trading=False,
                run_config=resolved_run_config,
            )
        else:
            traded, network, settlement = _apply_p2p_and_network(
                intervals,
                case,
                use_ac,
                slot,
                use_fairness=use_fairness,
                run_config=resolved_run_config,
            )
        if case != "C7_FULL_DIGITAL_TESTBED":
            post_runtime = traded.groupby("timestamp", as_index=False)["market_network_runtime_ms"].max()
            # simulate_receding_horizon reserves the column for a possible
            # in-loop C7 controller.  Standard cases obtain the measured
            # component here, so replace that placeholder before the strict
            # one-to-one join instead of creating pandas _x/_y columns.
            runtime = runtime.drop(columns=["market_network_runtime_ms"], errors="ignore").merge(
                post_runtime, on="timestamp", how="left", validate="one_to_one"
            )
            runtime["market_network_runtime_ms"] = runtime["market_network_runtime_ms"].fillna(0.0)
            runtime["full_loop_runtime_ms"] = (
                runtime["full_loop_runtime_ms"] + runtime["market_network_runtime_ms"]
            )
        runtime = _attach_decision_path_runtime_evidence(
            runtime,
            traded,
            network,
            case=case,
            provider=provider,
            use_ac=use_ac,
            slot_minutes=slot,
        )
        all_intervals.append(traded); all_sessions.append(session_summary); all_runtime.append(runtime); all_network.append(network); all_settlement.append(settlement)
        for frame in (network, settlement):
            if len(frame):
                frame["scenario_id"] = prepared.scenario.scenario_id
                frame["seed"] = prepared.scenario.seed
        metrics = summarize_case(case,traded,session_summary,runtime,settlement if len(settlement) else None,network if len(network) else None)
        metrics.update(
            {
                "scenario_id": prepared.scenario.scenario_id,
                "seed": prepared.scenario.seed,
                "network_screening_executed": use_ac,
                "ev_forecast_semantics": (
                    provider.ev_semantics if provider is not None else "none"
                ),
                "market_policy": (
                    "causal_fairness_weighted_water_filling"
                    if use_fairness
                    else (
                        "grid_only_no_trade"
                        if case == "C0_GRID_UNCONTROLLED"
                        else "reactive_deficit_proportional"
                    )
                ),
                "fairness_enabled": bool(use_fairness),
                **run_evidence,
            }
        )
        if not use_ac:
            metrics["feasible_gate"] = False
            metrics["eligibility_reason"] = "network_screening_not_executed"
        else:
            metrics["eligibility_reason"] = "all_local_gates_pass" if metrics["feasible_gate"] else "one_or_more_local_gates_failed"
        all_metrics.append(metrics)
    interval_output = pd.concat(all_intervals, ignore_index=True)
    session_output = pd.concat(all_sessions, ignore_index=True)
    metrics_output = pd.DataFrame(all_metrics)
    _validate_matched_case_invariants(session_output, metrics_output)
    return CaseRunArtifacts(
        intervals=interval_output,
        sessions=session_output,
        metrics=metrics_output,
        network=pd.concat([x for x in all_network if len(x)],ignore_index=True) if any(len(x) for x in all_network) else pd.DataFrame(),
        settlement=pd.concat([x for x in all_settlement if len(x)],ignore_index=True) if any(len(x) for x in all_settlement) else pd.DataFrame(),
        runtime=pd.concat(all_runtime,ignore_index=True),
    )


def write_forecast_outputs(artifacts: ForecastArtifacts, output: Path = INTERMEDIATE) -> None:
    output.mkdir(parents=True, exist_ok=True)
    artifacts.predictions.to_csv(output / "rolling_origin_forecasts.csv", index=False)
    artifacts.validation.to_csv(output / "forecast_validation_predictions.csv", index=False)
    artifacts.selection.to_csv(output / "forecast_model_selection.csv", index=False)
    artifacts.coverage.to_csv(output / "uncertainty_coverage.csv", index=False)
    pv_metrics(artifacts.predictions[artifacts.predictions.target=="pv_kw"]).to_csv(output/"pv_forecast_metrics.csv",index=False)
    ev_metrics(artifacts.predictions[artifacts.predictions.target=="ev_kw"]).to_csv(output/"ev_forecast_metrics.csv",index=False)


def load_forecast_outputs(output: Path = INTERMEDIATE) -> ForecastArtifacts:
    """Reload persisted forecast evidence without serializing fitted estimators."""

    def read(name: str) -> pd.DataFrame:
        path = output / name
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        for column in ("forecast_origin", "target_timestamp"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column], utc=True)
        return frame

    return ForecastArtifacts(
        pv={},
        ev={},
        predictions=read("rolling_origin_forecasts.csv"),
        validation=read("forecast_validation_predictions.csv"),
        selection=read("forecast_model_selection.csv"),
        coverage=read("uncertainty_coverage.csv"),
    )


def write_case_outputs(artifacts: CaseRunArtifacts, output: Path = INTERMEDIATE) -> None:
    output.mkdir(parents=True, exist_ok=True)
    artifacts.intervals.to_csv(output / "case_interval_results.csv", index=False)
    artifacts.sessions.to_csv(output / "case_session_results.csv", index=False)
    artifacts.metrics.to_csv(output / "case_metrics.csv", index=False)
    artifacts.network.to_csv(output / "network_validated_trades.csv", index=False)
    artifacts.settlement.to_csv(output / "settlement.csv", index=False)
    artifacts.runtime.to_csv(output / "runtime.csv", index=False)
