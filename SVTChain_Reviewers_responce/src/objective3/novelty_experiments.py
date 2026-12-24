from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import config_hash, load_config
from .data.acn_loader import load_acn_sessions
from .data.scenario_builder import (
    MICROGRID_IDS,
    bootstrap_ev_sessions,
    scenario_fingerprint,
)
from .evaluation.metrics import summarize_case
from .experiments import (
    CaseRunArtifacts,
    ForecastArtifacts,
    MatchedCaseRunConfig,
    PreparedExperiment,
    _C7PreDeliveryMarketNetworkController,
    _apply_p2p_and_network,
    _attach_decision_path_runtime_evidence,
    _cached_vector,
    _exact_future_arrival_ev_kw,
    _history_plus_scored_window,
    _prediction_matrix_cache,
    _validate_matched_case_invariants,
    chronological_ev_source_partition,
)
from .forecasting.probabilistic import (
    ProbabilisticForecastBundle,
    fit_grouped_quantile_forecasts,
    fit_grouped_residual_quantile_forecasts,
    fit_quantile_forecasts,
)
from .forecasting.structured_ev import (
    StructuredEVForecastBundle,
    build_ev_event_targets,
    fit_pooled_structured_ev_forecasts,
    fit_structured_ev_forecasts,
)
from .forecasting.structured_ev_demand import (
    CompiledStructuredEVForecasts,
    combine_aggregate_and_structured_scenarios,
    compile_structured_ev_forecasts,
)
from .paths import DATASETS, INTERMEDIATE, ensure_result_dirs
from .scheduling.baselines import uncontrolled_profile
from .scheduling.receding_horizon import (
    AGGREGATE_EARLIEST_CHARGE,
    EXACT_FUTURE_ARRIVALS_ONLY,
    CurrentStateBoundary,
    ForecastDistributionProvider,
    ForecastProvider,
    PostDeliveryDecisionConsumer,
    simulate_receding_horizon,
)
from .scheduling.state import sessions_from_frame
from .uncertainty.conformal import (
    apply_conformal_intervals,
    calibrate_horizonwise_conformal,
    conformal_coverage_report,
)
from .uncertainty.scenario_generator import (
    CompiledResidualLibrary,
    JointForecastScenarios,
    compile_joint_residual_library,
    median_residual_library,
    scenarios_from_compiled_library,
)


NOVELTY_CASE_NAMES = (
    "C8_PROBABILISTIC_FORECAST",
    "C9_SCENARIO_CVAR_MPC",
    "C10_DC_JOINT_RISK_P2P",
    "C11_RISK_ORACLE",
    "C12_RISK_DIGITAL_TESTBED",
)


def restrict_prepared_experiment(
    prepared: PreparedExperiment,
    *,
    max_control_intervals: int | None,
    window_start_hour: int | None = None,
) -> PreparedExperiment:
    """Create a small, full-session evaluation window for smoke validation.

    The research profile passes ``None`` and is unchanged.  A smoke profile may
    select a bounded interval window, but only sessions whose complete aligned
    arrival/departure window lies inside that interval are retained.  This
    prevents the code-path smoke run from creating artificial unmet energy at a
    truncated boundary.
    """
    if max_control_intervals is None:
        return prepared
    count = int(max_control_intervals)
    if count < 2 or count > len(prepared.timeline):
        raise ValueError(
            "max_control_intervals must be between 2 and the prepared timeline length"
        )
    timeline = pd.DatetimeIndex(prepared.timeline)
    slot_minutes = int(prepared.scenario.resolution_minutes)
    if window_start_hour is not None:
        hour = int(window_start_hour)
        if not 0 <= hour <= 23:
            raise ValueError("window_start_hour must be in [0, 23]")
        requested_start = timeline[0].normalize() + pd.Timedelta(hours=hour)
        candidates = timeline[timeline >= requested_start]
        if candidates.empty:
            raise ValueError("smoke window start lies outside the prepared timeline")
        start = pd.Timestamp(candidates[0])
    else:
        start = pd.Timestamp(timeline[0])
    end_exclusive = start + pd.Timedelta(minutes=count * slot_minutes)
    selected_timeline = timeline[(timeline >= start) & (timeline < end_exclusive)]
    if len(selected_timeline) != count:
        raise ValueError("smoke window does not contain the requested control intervals")

    sessions = prepared.sessions.copy()
    arrival_utc = pd.to_datetime(sessions["arrival"], utc=True, errors="raise")
    departure_utc = pd.to_datetime(sessions["departure"], utc=True, errors="raise")
    start_utc = start.tz_convert("UTC")
    end_utc = end_exclusive.tz_convert("UTC")
    keep = arrival_utc.ge(start_utc) & departure_utc.le(end_utc)
    selected_sessions = sessions.loc[keep].copy().reset_index(drop=True)
    if selected_sessions.empty:
        raise ValueError(
            "smoke window contains no complete EV session; choose another start/hour"
        )

    pv = prepared.scenario.pv.copy()
    pv["timestamp"] = pd.to_datetime(pv["timestamp"], utc=True, errors="raise")
    selected_utc = selected_timeline.tz_convert("UTC")
    pv = pv.set_index("timestamp").reindex(selected_utc)
    if pv.isna().any().any():
        raise ValueError("smoke window PV state is incomplete")
    pv = pv.reset_index().rename(columns={"index": "timestamp"})
    pv["timestamp"] = selected_timeline

    session_objects = sessions_from_frame(selected_sessions)
    actual_ev = uncontrolled_profile(
        session_objects, selected_timeline, list(MICROGRID_IDS), slot_minutes
    )
    metadata = dict(prepared.scenario.metadata)
    parent_fingerprint = metadata.pop("fingerprint_sha256", None)
    metadata.update(
        {
            "profile_window_classification": "smoke_not_research_evidence",
            "parent_scenario_fingerprint_sha256": parent_fingerprint,
            "smoke_window_start": start.isoformat(),
            "smoke_window_end_exclusive": end_exclusive.isoformat(),
            "smoke_control_intervals": count,
            "smoke_complete_session_count": int(len(selected_sessions)),
        }
    )
    metadata["fingerprint_sha256"] = scenario_fingerprint(
        selected_sessions, pv, metadata, actual_ev
    )
    scenario = replace(
        prepared.scenario,
        scenario_id=f"{prepared.scenario.scenario_id}__smoke_{start.strftime('%H%M')}_{count}",
        start=start,
        end=end_exclusive,
        sessions=selected_sessions,
        ev=actual_ev,
        pv=pv,
        metadata=metadata,
    )
    excluded = pd.concat(
        [prepared.excluded_sessions, sessions.loc[~keep].copy()],
        ignore_index=True,
        sort=False,
    )
    return PreparedExperiment(
        scenario=scenario,
        sessions=selected_sessions,
        excluded_sessions=excluded,
        timeline=selected_timeline,
        actual_ev_kw=actual_ev,
        historical_pv_kw=prepared.historical_pv_kw,
        historical_ev_kw=prepared.historical_ev_kw,
    )


@dataclass
class NoveltyForecastArtifacts:
    quantile_predictions: pd.DataFrame
    validation_predictions: pd.DataFrame
    selection: pd.DataFrame
    conformal_calibration: pd.DataFrame
    calibrated_predictions: pd.DataFrame
    coverage: pd.DataFrame
    residual_library: pd.DataFrame
    structured_ev: StructuredEVForecastBundle


@dataclass(frozen=True)
class _ScenarioProviderCache:
    median_pv: dict[int, np.ndarray]
    median_ev: dict[int, np.ndarray]
    compiled_residuals: CompiledResidualLibrary
    structured_ev: CompiledStructuredEVForecasts | None
    structured_ev_enabled: bool
    structured_ev_combination: str
    structured_ev_max_power_kw_per_microgrid: float
    scenario_count: int
    base_seed: int
    horizon_slots: int

    def median_pv_at(self, origin: pd.Timestamp, horizon: int) -> np.ndarray:
        return _cached_vector(self.median_pv, origin, horizon)

    def aggregate_median_ev_at(self, origin: pd.Timestamp, horizon: int) -> np.ndarray:
        return _cached_vector(self.median_ev, origin, horizon)

    def median_ev_at(self, origin: pd.Timestamp, horizon: int) -> np.ndarray:
        aggregate = self.aggregate_median_ev_at(origin, horizon)
        if not self.structured_ev_enabled or self.structured_ev is None:
            return aggregate
        structured = self.structured_ev.expected_load_at(
            origin,
            horizon,
            max_power_kw_per_microgrid=self.structured_ev_max_power_kw_per_microgrid,
        )
        # Both forecasts describe future-arrival charging demand. Taking their
        # envelope strengthens safety without double-counting the same cohort.
        return np.maximum(aggregate, structured)

    def scenarios_at(self, origin: pd.Timestamp, horizon: int) -> JointForecastScenarios:
        if horizon != self.horizon_slots:
            raise ValueError("novelty scenario provider requires the configured full horizon")
        timestamp = pd.Timestamp(origin)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("America/Los_Angeles")
        seed_payload = f"{self.base_seed}|{timestamp.tz_convert('UTC').isoformat()}"
        origin_seed = int(hashlib.sha256(seed_payload.encode("utf-8")).hexdigest()[:16], 16)
        aggregate = scenarios_from_compiled_library(
            self.median_pv_at(origin, horizon),
            self.aggregate_median_ev_at(origin, horizon),
            self.compiled_residuals,
            scenario_count=self.scenario_count,
            seed=origin_seed,
        )
        if not self.structured_ev_enabled or self.structured_ev is None:
            return aggregate
        structured = self.structured_ev.scenarios_at(
            origin,
            horizon,
            scenario_count=self.scenario_count,
            seed=origin_seed ^ 0x5EED5EED,
            max_power_kw_per_microgrid=self.structured_ev_max_power_kw_per_microgrid,
        )
        return combine_aggregate_and_structured_scenarios(
            aggregate,
            structured,
            mode=self.structured_ev_combination,
        )



def _attach_microgrid(
    bundle: ProbabilisticForecastBundle,
    microgrid_id: str,
) -> ProbabilisticForecastBundle:
    predictions = bundle.predictions.copy()
    validation = bundle.validation_predictions.copy()
    selection = bundle.selection.copy()
    for frame in (predictions, validation, selection):
        frame["microgrid_id"] = microgrid_id
    return ProbabilisticForecastBundle(
        predictions=predictions,
        validation_predictions=validation,
        selection=selection,
        models=bundle.models,
    )


def _structured_event_history(
    prepared: PreparedExperiment,
    *,
    slot_minutes: int,
    history_days: int,
    seed: int,
) -> pd.DataFrame:
    test_start = pd.Timestamp(prepared.timeline.min())
    test_end = pd.Timestamp(prepared.timeline.max()) + pd.Timedelta(minutes=slot_minutes)
    history_start = test_start - pd.Timedelta(days=int(history_days))
    # The native replay supplies a fully screened pre-window population.
    # Never rebuild it using the main experiment's calendar-resampled split.
    historical_sessions = getattr(prepared, "native_history_sessions", None)
    if historical_sessions is not None:
        if (historical_sessions.empty
            or historical_sessions["source_departure"].max() >= test_start
            or historical_sessions["source_arrival"].min() < history_start
            or historical_sessions["session_id"].isin(prepared.sessions["session_id"]).any()):
            raise ValueError("native EV history overlaps scored IDs or time bounds")
    elif prepared.scenario.metadata.get("native_history_required"):
        raise ValueError("native structured EV history is mandatory for this scenario")
    else:
        canonical = load_acn_sessions(DATASETS)
        training_source, _, _ = chronological_ev_source_partition(
            canonical,
            holdout_fraction=float(load_config("forecasting")["ev_source_holdout_fraction"]),
        )
        historical_sessions, _ = bootstrap_ev_sessions(
            training_source,
            start=history_start,
            end=test_start,
            seed=int(seed) + 3_000_003,
        )
    historical_timeline = pd.date_range(
        history_start,
        test_start,
        freq=f"{slot_minutes}min",
        inclusive="left",
    )
    history_targets = build_ev_event_targets(
        historical_sessions,
        historical_timeline,
        MICROGRID_IDS,
        slot_minutes,
    ).frame
    scored_targets = build_ev_event_targets(
        prepared.sessions,
        prepared.timeline,
        MICROGRID_IDS,
        slot_minutes,
    ).frame
    return pd.concat([history_targets, scored_targets], ignore_index=True).sort_values(
        ["timestamp", "microgrid_id"], kind="stable"
    )


def train_probabilistic_forecasts(
    prepared: PreparedExperiment,
) -> NoveltyForecastArtifacts:
    """Train quantile/conformal PV-EV forecasts using only pre-test calibration data."""

    base = load_config("base")
    point_cfg = load_config("forecasting")
    cfg = load_config("probabilistic_forecasting")
    slot = int(base["slot_minutes"])
    steps = [int(value) for value in point_cfg["scheduler_horizon_steps"]]
    quantiles = [float(value) for value in cfg["quantiles"]]
    test_start = pd.Timestamp(prepared.timeline.min())
    test_end = pd.Timestamp(prepared.timeline.max())
    validation_end = test_start - pd.Timedelta(minutes=slot)
    pv_train_end = validation_end - pd.Timedelta(days=int(cfg["calibration_window_days"]))
    ev_calibration_days = int(cfg.get("ev_calibration_window_days", 90))
    if ev_calibration_days < 1:
        raise ValueError("ev_calibration_window_days must be positive")
    ev_train_end = validation_end - pd.Timedelta(days=ev_calibration_days)
    pv_train_start = pv_train_end - pd.Timedelta(days=int(cfg["pv_training_window_days"]))
    ev_train_start = ev_train_end - pd.Timedelta(days=int(cfg["ev_training_window_days"]))

    pv_parts: list[pd.DataFrame] = []
    ev_parts: list[pd.DataFrame] = []
    for microgrid in MICROGRID_IDS:
        pv_frame = _history_plus_scored_window(
            prepared.historical_pv_kw,
            prepared.scenario.pv,
            value_column=microgrid,
            test_start=test_start,
        ).rename(columns={microgrid: "pv_kw"})
        pv_frame["microgrid_id"] = microgrid
        pv_parts.append(pv_frame[["timestamp", "microgrid_id", "pv_kw"]])

        ev_frame = _history_plus_scored_window(
            prepared.historical_ev_kw,
            prepared.actual_ev_kw,
            value_column=microgrid,
            test_start=test_start,
        ).rename(columns={microgrid: "ev_kw"})
        ev_frame["microgrid_id"] = microgrid
        ev_parts.append(ev_frame[["timestamp", "microgrid_id", "ev_kw"]])

    # Feature construction is performed repeatedly for every direct horizon.
    # Restrict the causal history to the configured training/calibration window
    # plus one full-day lag/rolling warm-up.  This is mathematically equivalent
    # to building features over the complete archive for the retained rows, but
    # keeps both smoke and full novelty profiles computationally practical.
    feature_warmup = pd.Timedelta(minutes=(96 + max(steps)) * slot)
    pv_model_frame = pd.concat(pv_parts, ignore_index=True)
    ev_model_frame = pd.concat(ev_parts, ignore_index=True)
    pv_model_frame = pv_model_frame.loc[
        pd.to_datetime(pv_model_frame["timestamp"]).ge(pv_train_start - feature_warmup)
    ].reset_index(drop=True)
    ev_model_frame = ev_model_frame.loc[
        pd.to_datetime(ev_model_frame["timestamp"]).ge(ev_train_start - feature_warmup)
    ].reset_index(drop=True)

    engine = str(cfg["forecast_engine"])
    common_selection = dict(
        retain_models=False,
        selection_metric=str(cfg["model_selection_metric"]),
        pv_overforecast_multiplier=float(cfg["decision_weight_overforecast_multiplier_pv"]),
        ev_underforecast_multiplier=float(cfg["decision_weight_underforecast_multiplier_ev"]),
    )
    if engine == "pooled_residual_quantile":
        pv_bundle = fit_grouped_residual_quantile_forecasts(
            pv_model_frame,
            "pv_kw",
            "microgrid_id",
            slot,
            steps,
            pv_train_end,
            validation_end,
            test_start,
            test_end,
            quantiles,
            int(cfg["random_seed"]),
            train_start=pv_train_start,
            candidates=tuple(cfg["residual_quantile_candidates"]),
            calibration_fraction=float(cfg["calibration_fraction"]),
            **common_selection,
        )
        ev_bundle = fit_grouped_residual_quantile_forecasts(
            ev_model_frame,
            "ev_kw",
            "microgrid_id",
            slot,
            steps,
            ev_train_end,
            validation_end,
            test_start,
            test_end,
            quantiles,
            int(cfg["random_seed"]) + 100,
            train_start=ev_train_start,
            candidates=tuple(cfg["residual_quantile_candidates"]),
            calibration_fraction=float(cfg["calibration_fraction"]),
            **common_selection,
        )
    elif engine == "pooled_direct_quantile_high_compute":
        optional_models = tuple(cfg["quantile_models_high_compute_optional"])
        pv_bundle = fit_grouped_quantile_forecasts(
            pv_model_frame,
            "pv_kw",
            "microgrid_id",
            slot, steps, pv_train_end, validation_end, test_start, test_end,
            quantiles, int(cfg["random_seed"]),
            model_name=optional_models, **common_selection,
        )
        ev_bundle = fit_grouped_quantile_forecasts(
            ev_model_frame,
            "ev_kw",
            "microgrid_id",
            slot, steps, ev_train_end, validation_end, test_start, test_end,
            quantiles, int(cfg["random_seed"]) + 100,
            model_name=optional_models, **common_selection,
        )
    else:
        raise ValueError(f"unsupported probabilistic forecast engine: {engine}")
    predictions = pd.concat(
        [pv_bundle.predictions, ev_bundle.predictions], ignore_index=True
    )
    validation = pd.concat(
        [pv_bundle.validation_predictions, ev_bundle.validation_predictions],
        ignore_index=True,
    )
    selection = pd.concat(
        [pv_bundle.selection, ev_bundle.selection], ignore_index=True
    )
    calibration = calibrate_horizonwise_conformal(
        validation,
        coverage=float(cfg["nominal_coverage"]),
        lower_quantile=min(quantiles),
        upper_quantile=max(quantiles),
    )
    calibrated = apply_conformal_intervals(predictions, calibration)
    coverage = conformal_coverage_report(calibrated)
    residuals = median_residual_library(validation)

    target_frame = _structured_event_history(
        prepared,
        slot_minutes=slot,
        history_days=int(point_cfg["ev_history_days"]),
        seed=int(base["project_seed"]),
    )
    structured = fit_pooled_structured_ev_forecasts(
        target_frame,
        microgrids=MICROGRID_IDS,
        slot_minutes=slot,
        horizon_steps=steps,
        train_end=ev_train_end,
        validation_end=validation_end,
        test_start=test_start,
        test_end=test_end,
        quantiles=quantiles,
        seed=int(cfg["random_seed"]) + 5_000,
        classifier_name=str(cfg["event_classifier"]),
        threshold=float(cfg["event_probability_threshold"]),
        quantile_model_names=tuple(cfg.get("quantile_models_high_compute_optional", ())),
        residual_quantile_candidates=tuple(cfg["residual_quantile_candidates"]),
        use_residual_quantiles=(engine == "pooled_residual_quantile"),
        train_start=ev_train_start,
        calibration_fraction=float(cfg["calibration_fraction"]),
        selection_metric=str(cfg["model_selection_metric"]),
        pv_overforecast_multiplier=float(cfg["decision_weight_overforecast_multiplier_pv"]),
        ev_underforecast_multiplier=float(cfg["decision_weight_underforecast_multiplier_ev"]),
    )
    return NoveltyForecastArtifacts(
        quantile_predictions=predictions,
        validation_predictions=validation,
        selection=selection,
        conformal_calibration=calibration,
        calibrated_predictions=calibrated,
        coverage=coverage,
        residual_library=residuals,
        structured_ev=structured,
    )


def _wide_matrix_cache(
    frame: pd.DataFrame,
    target: str,
    column: str,
    horizon: int,
) -> dict[int, np.ndarray]:
    # Pandas namedtuples do not expose fields whose names begin with an
    # underscore.  The baseline cache helper reads values with getattr(), so
    # use a normal identifier for the temporary value column.
    value_column = "forecast_value"
    renamed = frame.rename(columns={column: value_column})
    return _prediction_matrix_cache(renamed, target, value_column, horizon)


def probabilistic_safe_provider(
    artifacts: NoveltyForecastArtifacts,
) -> ForecastProvider:
    horizon = int(load_config("base")["horizon_slots"])
    pv_cache = _wide_matrix_cache(
        artifacts.calibrated_predictions,
        "pv_kw",
        "lower_bound",
        horizon,
    )
    ev_cache = _wide_matrix_cache(
        artifacts.calibrated_predictions,
        "ev_kw",
        "upper_bound",
        horizon,
    )
    return ForecastProvider(
        lambda origin, h: _cached_vector(pv_cache, origin, h),
        lambda origin, h: _cached_vector(ev_cache, origin, h),
        "c8_conformal_safe_quantile_forecast",
        ev_semantics=AGGREGATE_EARLIEST_CHARGE,
    )


def risk_distribution_provider(
    artifacts: NoveltyForecastArtifacts,
    *,
    label: str = "joint_probabilistic_residual_scenarios",
) -> ForecastDistributionProvider:
    base = load_config("base")
    cfg = load_config("probabilistic_forecasting")
    horizon = int(base["horizon_slots"])
    pv_cache = _wide_matrix_cache(
        artifacts.calibrated_predictions,
        "pv_kw",
        "median_prediction",
        horizon,
    )
    ev_cache = _wide_matrix_cache(
        artifacts.calibrated_predictions,
        "ev_kw",
        "median_prediction",
        horizon,
    )
    compiled = compile_joint_residual_library(
        artifacts.residual_library,
        microgrids=MICROGRID_IDS,
        horizon_slots=horizon,
    )
    structured_enabled = bool(cfg.get("structured_ev_scenario_enabled", True))
    structured_compiled = (
        compile_structured_ev_forecasts(
            artifacts.structured_ev,
            microgrids=MICROGRID_IDS,
            horizon_slots=horizon,
            slot_minutes=int(base["slot_minutes"]),
        )
        if structured_enabled
        else None
    )
    cache = _ScenarioProviderCache(
        median_pv=pv_cache,
        median_ev=ev_cache,
        compiled_residuals=compiled,
        structured_ev=structured_compiled,
        structured_ev_enabled=structured_enabled,
        structured_ev_combination=str(
            cfg.get("structured_ev_envelope_mode", "elementwise_max")
        ),
        structured_ev_max_power_kw_per_microgrid=float(
            cfg.get("structured_ev_max_power_kw_per_microgrid", 30.0)
        ),
        scenario_count=int(cfg["scenario_count"]),
        base_seed=int(cfg["random_seed"]),
        horizon_slots=horizon,
    )
    return ForecastDistributionProvider(
        cache.median_pv_at,
        cache.median_ev_at,
        cache.scenarios_at,
        label,
        ev_semantics=AGGREGATE_EARLIEST_CHARGE,
    )


def risk_oracle_provider(
    prepared: PreparedExperiment,
) -> ForecastDistributionProvider:
    base = load_config("base")
    cfg = load_config("probabilistic_forecasting")
    slot = int(base["slot_minutes"])
    scenario_count = int(cfg["scenario_count"])
    pv_index = prepared.scenario.pv.copy()
    pv_index["timestamp"] = prepared.timeline
    pv_index = pv_index.set_index("timestamp")
    oracle_sessions = tuple(sessions_from_frame(prepared.sessions))

    def pv_truth(origin: pd.Timestamp, horizon: int) -> np.ndarray:
        index = pd.date_range(
            pd.Timestamp(origin) + pd.Timedelta(minutes=slot),
            periods=horizon,
            freq=f"{slot}min",
        )
        return (
            pv_index.reindex(index)
            .fillna(0.0)[list(MICROGRID_IDS)]
            .to_numpy(float)
            .T
        )

    def ev_truth(origin: pd.Timestamp, horizon: int) -> np.ndarray:
        return _exact_future_arrival_ev_kw(
            oracle_sessions,
            origin,
            horizon,
            list(MICROGRID_IDS),
            slot,
        )

    def scenarios(origin: pd.Timestamp, horizon: int) -> JointForecastScenarios:
        pv = pv_truth(origin, horizon)
        ev = ev_truth(origin, horizon)
        pv_s = np.repeat(pv[None, :, :], scenario_count, axis=0)
        ev_s = np.repeat(ev[None, :, :], scenario_count, axis=0)
        probabilities = np.full(scenario_count, 1.0 / scenario_count)
        payload = f"oracle|{pd.Timestamp(origin).isoformat()}|{scenario_count}"
        return JointForecastScenarios(
            pv_kw=pv_s,
            ev_kw=ev_s,
            probabilities=probabilities,
            scenario_hash=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            metadata={
                "schema_version": "objective3.risk-oracle.v1",
                "scenario_count": scenario_count,
                "future_information": "oracle_upper_bound_only",
            },
        )

    return ForecastDistributionProvider(
        pv_truth,
        ev_truth,
        scenarios,
        "risk_oracle_future_truth_upper_bound",
        ev_semantics=EXACT_FUTURE_ARRIVALS_ONLY,
    )


def run_novelty_cases(
    prepared: PreparedExperiment,
    probabilistic: NoveltyForecastArtifacts,
    *,
    cases: tuple[str, ...] = NOVELTY_CASE_NAMES,
    c12_state_boundary: CurrentStateBoundary | None = None,
    c12_post_delivery_consumer: PostDeliveryDecisionConsumer | None = None,
    run_config: MatchedCaseRunConfig | None = None,
    compiled_risk_provider: ForecastDistributionProvider | None = None,
    record_before_market: Callable[[pd.DataFrame], None] | None = None,
) -> CaseRunArtifacts:
    unknown = set(cases).difference(NOVELTY_CASE_NAMES)
    if unknown:
        raise ValueError(f"unknown novelty cases: {sorted(unknown)}")
    base = load_config("base")
    base_scheduler = load_config("scheduler")
    risk_scheduler = load_config("risk_scheduler")
    risk_market = load_config("risk_market")
    slot = int(base["slot_minutes"])
    horizon = int(base["horizon_slots"])
    sessions = sessions_from_frame(prepared.sessions)
    pv = prepared.scenario.pv.copy()
    pv["timestamp"] = prepared.timeline
    resolved_run_config = run_config or MatchedCaseRunConfig()
    # Resolve stress limits after all default overlays, exactly as in C4.
    scheduler_cfg = resolved_run_config.resolved_scheduler_config(
        {**base_scheduler, **risk_scheduler, **risk_market}
    )
    # Four stress interventions on one realization reuse its compiled forecasts.
    # No cross-seed or cross-window caching is performed here.
    safe_provider = probabilistic_safe_provider(probabilistic) if "C8_PROBABILISTIC_FORECAST" in cases else None
    risk_provider = compiled_risk_provider or risk_distribution_provider(probabilistic)
    oracle_provider = risk_oracle_provider(prepared) if "C11_RISK_ORACLE" in cases else None

    run_evidence = {
        "scheduler_grid_limit_kw_per_mg": float(scheduler_cfg["grid_limit_kw_per_mg"]),
        "scheduler_exchange_limit_kw_per_mg": float(scheduler_cfg["exchange_limit_kw_per_mg"]),
        "reference_branch_limit_scale": resolved_run_config.reference_branch_limit_scale,
        "reference_outaged_branch_ids_json": json.dumps(
            resolved_run_config.reference_outaged_branch_ids, separators=(",", ":")
        ),
        "reference_line_outage_active": bool(resolved_run_config.reference_outaged_branch_ids),
        "novelty_schema_version": "objective3.dc-jpf-rmpc.v1",
        "probabilistic_forecast_config_sha256": config_hash("probabilistic_forecasting"),
        "risk_scheduler_config_sha256": config_hash("risk_scheduler"),
        "risk_market_config_sha256": config_hash("risk_market"),
        "scenario_fingerprint_sha256": prepared.scenario.metadata["fingerprint_sha256"],
    }
    all_intervals: list[pd.DataFrame] = []
    all_sessions: list[pd.DataFrame] = []
    all_runtime: list[pd.DataFrame] = []
    all_metrics: list[dict[str, object]] = []
    all_network: list[pd.DataFrame] = []
    all_settlement: list[pd.DataFrame] = []

    for case in cases:
        point_provider: ForecastProvider | None = None
        distribution_provider: ForecastDistributionProvider | None = None
        if case == "C8_PROBABILISTIC_FORECAST":
            point_provider = safe_provider
        elif case == "C11_RISK_ORACLE":
            distribution_provider = oracle_provider
        else:
            distribution_provider = risk_provider
        digital = case == "C12_RISK_DIGITAL_TESTBED"
        if digital and (c12_state_boundary is None or c12_post_delivery_consumer is None):
            raise ValueError("C12 requires a gateway boundary and post-delivery consumer")
        controller = (
            _C7PreDeliveryMarketNetworkController(
                slot,
                resolved_run_config,
                case=case,
                trade_cap_mode="mpc_consistent",
                risk_pricing=True,
            )
            if digital
            else None
        )
        intervals, session_summary, runtime = simulate_receding_horizon(
            case,
            sessions,
            prepared.timeline,
            list(MICROGRID_IDS),
            pv,
            point_provider,
            slot,
            horizon,
            scheduler_cfg,
            state_boundary=c12_state_boundary if digital else None,
            pre_delivery_controller=controller,
            post_delivery_consumer=c12_post_delivery_consumer if digital else None,
            risk_forecasts=distribution_provider,
            scenario_trace=getattr(prepared, "scenario_trace", None),
        )
        for frame in (intervals, session_summary, runtime):
            frame["scenario_id"] = prepared.scenario.scenario_id
            frame["seed"] = prepared.scenario.seed
            for key, value in run_evidence.items():
                frame[key] = value

        if record_before_market is not None and not digital:
            record_before_market(intervals.copy(deep=True))
        mpc_consistent = case in {
            "C10_DC_JOINT_RISK_P2P",
            "C11_RISK_ORACLE",
            "C12_RISK_DIGITAL_TESTBED",
        }
        if digital:
            traded = intervals.copy()
            network = controller.network_frame()
            settlement = c12_post_delivery_consumer.settlement_frame()
        else:
            traded, network, settlement = _apply_p2p_and_network(
                intervals,
                case,
                True,
                slot,
                use_fairness=True,
                run_config=resolved_run_config,
                trade_cap_mode="mpc_consistent" if mpc_consistent else "physical",
                risk_pricing=mpc_consistent,
            )
            post_runtime = traded.groupby("timestamp", as_index=False)[
                "market_network_runtime_ms"
            ].max()
            runtime = runtime.drop(
                columns=["market_network_runtime_ms"], errors="ignore"
            ).merge(post_runtime, on="timestamp", how="left", validate="one_to_one")
            runtime["market_network_runtime_ms"] = runtime[
                "market_network_runtime_ms"
            ].fillna(0.0)
            runtime["full_loop_runtime_ms"] = (
                runtime["full_loop_runtime_ms"]
                + runtime["market_network_runtime_ms"]
            )
        runtime = _attach_decision_path_runtime_evidence(
            runtime,
            traded,
            network,
            case=case,
            provider=(point_provider if point_provider is not None else distribution_provider),
            use_ac=True,
            slot_minutes=slot,
        )
        for frame in (network, settlement):
            if not frame.empty:
                frame["scenario_id"] = prepared.scenario.scenario_id
                frame["seed"] = prepared.scenario.seed
                for key, value in run_evidence.items():
                    frame[key] = value
        metrics = summarize_case(
            case,
            traded,
            session_summary,
            runtime,
            settlement if not settlement.empty else None,
            network if not network.empty else None,
        )
        metrics.update(
            {
                "scenario_id": prepared.scenario.scenario_id,
                "seed": prepared.scenario.seed,
                "network_screening_executed": True,
                "market_policy": (
                    "mpc_consistent_confidence_weighted_water_filling"
                    if mpc_consistent
                    else "causal_fairness_weighted_water_filling"
                ),
                "fairness_enabled": True,
                "eligibility_reason": (
                    "all_local_gates_pass"
                    if metrics["feasible_gate"]
                    else "one_or_more_local_gates_failed"
                ),
                **run_evidence,
            }
        )
        all_intervals.append(traded)
        all_sessions.append(session_summary)
        all_runtime.append(runtime)
        all_network.append(network)
        all_settlement.append(settlement)
        all_metrics.append(metrics)

    interval_output = pd.concat(all_intervals, ignore_index=True)
    session_output = pd.concat(all_sessions, ignore_index=True)
    metrics_output = pd.DataFrame(all_metrics)
    _validate_matched_case_invariants(session_output, metrics_output)
    return CaseRunArtifacts(
        intervals=interval_output,
        sessions=session_output,
        metrics=metrics_output,
        network=(
            pd.concat([frame for frame in all_network if not frame.empty], ignore_index=True)
            if any(not frame.empty for frame in all_network)
            else pd.DataFrame()
        ),
        settlement=(
            pd.concat([frame for frame in all_settlement if not frame.empty], ignore_index=True)
            if any(not frame.empty for frame in all_settlement)
            else pd.DataFrame()
        ),
        runtime=pd.concat(all_runtime, ignore_index=True),
    )


def _flatten_structured_quantile_store(
    store: dict[str, ProbabilisticForecastBundle],
    *,
    target_name: str,
    attribute: str,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for microgrid, bundle in sorted(store.items()):
        frame = getattr(bundle, attribute).copy()
        frame["microgrid_id"] = str(microgrid)
        frame["structured_target"] = target_name
        parts.append(frame)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def novelty_audit_forecast_frame(artifacts: NoveltyForecastArtifacts) -> pd.DataFrame:
    """Return one q50 row per origin/target/MG/horizon for evidence replay."""

    frame = artifacts.calibrated_predictions.copy()
    required = {
        "forecast_origin", "target_timestamp", "horizon_step", "target",
        "microgrid_id", "median_prediction", "lower_bound", "upper_bound",
        "uncertainty_method", "model_name", "model_version",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"calibrated novelty forecasts miss audit columns: {sorted(missing)}")
    frame["prediction"] = pd.to_numeric(frame["median_prediction"], errors="raise")
    frame["safe_prediction"] = np.where(
        frame["target"].eq("pv_kw"),
        pd.to_numeric(frame["lower_bound"], errors="raise"),
        pd.to_numeric(frame["upper_bound"], errors="raise"),
    )
    return frame[
        [
            "forecast_origin", "target_timestamp", "horizon_step", "target",
            "microgrid_id", "prediction", "safe_prediction", "lower_bound",
            "upper_bound", "uncertainty_method", "model_name", "model_version",
        ]
    ].sort_values(
        ["forecast_origin", "target", "microgrid_id", "horizon_step"],
        kind="stable",
    ).reset_index(drop=True)


def read_novelty_forecast_outputs(
    source: Path = INTERMEDIATE,
) -> NoveltyForecastArtifacts:
    """Load persisted novelty forecast artifacts without refitting models."""

    def read(name: str, *, required: bool = True) -> pd.DataFrame:
        path = source / name
        if not path.is_file():
            if required:
                raise FileNotFoundError(path)
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def reconstruct_structured_store(stem: str) -> dict[str, ProbabilisticForecastBundle]:
        predictions = read(f"{stem}_quantiles.csv")
        validation = read(f"{stem}_validation.csv")
        selection = read(f"{stem}_selection.csv")
        output: dict[str, ProbabilisticForecastBundle] = {}
        for microgrid in MICROGRID_IDS:
            def subset(frame: pd.DataFrame) -> pd.DataFrame:
                if frame.empty:
                    return frame.copy()
                if "microgrid_id" not in frame:
                    raise ValueError(f"{stem} artifact lacks microgrid_id")
                return frame.loc[
                    frame["microgrid_id"].astype(str).eq(str(microgrid))
                ].reset_index(drop=True)

            output[str(microgrid)] = ProbabilisticForecastBundle(
                predictions=subset(predictions),
                validation_predictions=subset(validation),
                selection=subset(selection),
                models={},
            )
        return output

    target_frame = read("structured_ev_targets.csv")
    structured = StructuredEVForecastBundle(
        arrival_probability=read("structured_ev_arrival_probability.csv"),
        arrival_metrics=read("structured_ev_arrival_metrics.csv"),
        arrival_count=reconstruct_structured_store("structured_ev_arrival_count"),
        arrival_energy=reconstruct_structured_store("structured_ev_arrival_energy"),
        dwell=reconstruct_structured_store("structured_ev_dwell"),
        target_frame=target_frame,
    )
    return NoveltyForecastArtifacts(
        quantile_predictions=read("probabilistic_quantile_forecasts.csv"),
        validation_predictions=read("probabilistic_validation_predictions.csv"),
        selection=read("probabilistic_model_selection.csv"),
        conformal_calibration=read("conformal_calibration.csv"),
        calibrated_predictions=read("probabilistic_calibrated_forecasts.csv"),
        coverage=read("probabilistic_coverage.csv"),
        residual_library=read("joint_residual_library.csv"),
        structured_ev=structured,
    )


def write_novelty_forecast_outputs(
    artifacts: NoveltyForecastArtifacts,
    output: Path = INTERMEDIATE,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    artifacts.quantile_predictions.to_csv(output / "probabilistic_quantile_forecasts.csv", index=False)
    artifacts.validation_predictions.to_csv(
        output / "probabilistic_validation_predictions.csv", index=False
    )
    artifacts.selection.to_csv(output / "probabilistic_model_selection.csv", index=False)
    artifacts.conformal_calibration.to_csv(output / "conformal_calibration.csv", index=False)
    artifacts.calibrated_predictions.to_csv(
        output / "probabilistic_calibrated_forecasts.csv", index=False
    )
    artifacts.coverage.to_csv(output / "probabilistic_coverage.csv", index=False)
    artifacts.residual_library.to_csv(output / "joint_residual_library.csv", index=False)
    artifacts.structured_ev.target_frame.to_csv(output / "structured_ev_targets.csv", index=False)
    artifacts.structured_ev.arrival_probability.to_csv(
        output / "structured_ev_arrival_probability.csv", index=False
    )
    artifacts.structured_ev.arrival_metrics.to_csv(
        output / "structured_ev_arrival_metrics.csv", index=False
    )
    for store, target_name, stem in (
        (artifacts.structured_ev.arrival_count, "arrival_count", "structured_ev_arrival_count"),
        (artifacts.structured_ev.arrival_energy, "arrival_energy_kwh", "structured_ev_arrival_energy"),
        (artifacts.structured_ev.dwell, "mean_dwell_slots", "structured_ev_dwell"),
    ):
        _flatten_structured_quantile_store(
            store, target_name=target_name, attribute="predictions"
        ).to_csv(output / f"{stem}_quantiles.csv", index=False)
        _flatten_structured_quantile_store(
            store, target_name=target_name, attribute="validation_predictions"
        ).to_csv(output / f"{stem}_validation.csv", index=False)
        _flatten_structured_quantile_store(
            store, target_name=target_name, attribute="selection"
        ).to_csv(output / f"{stem}_selection.csv", index=False)
    novelty_audit_forecast_frame(artifacts).to_csv(
        output / "novelty_audit_forecasts.csv", index=False
    )


def write_novelty_case_outputs(
    artifacts: CaseRunArtifacts,
    output: Path = INTERMEDIATE,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    artifacts.intervals.to_csv(output / "novelty_case_interval_results.csv", index=False)
    artifacts.sessions.to_csv(output / "novelty_case_session_results.csv", index=False)
    artifacts.metrics.to_csv(output / "novelty_case_metrics.csv", index=False)
    artifacts.network.to_csv(output / "novelty_network_validated_trades.csv", index=False)
    artifacts.settlement.to_csv(output / "novelty_settlement.csv", index=False)
    artifacts.runtime.to_csv(output / "novelty_runtime.csv", index=False)
