#!/usr/bin/env python3
"""Run C2-C6, verify matched demand, and merge with isolated baselines."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_hash, load_config
from objective3.experiments import (
    CASE_NAMES,
    FORECAST_HISTORY_POLICY,
    CaseRunArtifacts,
    ForecastArtifacts,
    prepare_experiment,
    run_matched_cases,
    write_case_outputs,
)
from objective3.paths import INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import sha256_file, tree_hash, write_json
from objective3.scheduling import optimizer_state_metadata


SCHEDULER_CASES = CASE_NAMES[2:7]
EXPECTED_FILES = (
    "case_interval_results.csv",
    "case_session_results.csv",
    "case_metrics.csv",
    "network_validated_trades.csv",
    "settlement.csv",
    "runtime.csv",
)


def _parser() -> argparse.ArgumentParser:
    base = load_config("base")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=int(base["project_seed"]))
    parser.add_argument("--forecast-dir", type=Path, default=INTERMEDIATE)
    parser.add_argument("--baseline-dir", type=Path, default=INTERMEDIATE / "baselines")
    parser.add_argument("--scheduler-output-dir", type=Path, default=INTERMEDIATE / "scheduler_cases")
    parser.add_argument("--output-dir", type=Path, default=INTERMEDIATE)
    parser.add_argument("--force", action="store_true")
    return parser


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _read_case_outputs(directory: Path) -> CaseRunArtifacts:
    return CaseRunArtifacts(
        intervals=_read_csv(directory / "case_interval_results.csv"),
        sessions=_read_csv(directory / "case_session_results.csv"),
        metrics=_read_csv(directory / "case_metrics.csv"),
        network=_read_csv(directory / "network_validated_trades.csv"),
        settlement=_read_csv(directory / "settlement.csv"),
        runtime=_read_csv(directory / "runtime.csv"),
    )


def _load_scheduler_forecasts(directory: Path) -> ForecastArtifacts:
    """Load only the prediction matrix needed by scheduling, not large validation rows."""

    path = directory / "rolling_origin_forecasts.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    required = [
        "forecast_origin", "horizon_step", "target", "prediction",
        "safe_prediction", "microgrid_id",
    ]
    predictions = pd.read_csv(
        path,
        usecols=required,
        dtype={
            "horizon_step": "int16",
            "target": "category",
            "prediction": "float64",
            "safe_prediction": "float64",
            "microgrid_id": "category",
        },
    )
    predictions["forecast_origin"] = pd.to_datetime(predictions["forecast_origin"], utc=True)
    if predictions.empty:
        raise ValueError(f"forecast prediction cache is empty: {path}")
    return ForecastArtifacts({}, {}, predictions, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())


def _metadata(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _scheduler_key(
    seed: int,
    forecast_dir: Path,
    scenario_fingerprint: str,
) -> dict[str, object]:
    return {
        "schema_version": "objective3.scheduler-run.v2",
        "seed": int(seed),
        "history_policy": FORECAST_HISTORY_POLICY,
        "scenario_fingerprint_sha256": scenario_fingerprint,
        "cases": list(SCHEDULER_CASES),
        "config_sha256": config_hash(
            "base", "scenarios", "forecasting", "scheduler", "market", "network"
        ),
        "forecast_sha256": sha256_file(forecast_dir / "rolling_origin_forecasts.csv"),
        "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
        "entrypoint_sha256": sha256_file(Path(__file__)),
        **optimizer_state_metadata(),
    }


def _matching_scheduler_cache(output: Path, key: dict[str, object]) -> bool:
    path = output / "scheduler_run_metadata.json"
    if not path.is_file() or any(not (output / name).is_file() for name in EXPECTED_FILES):
        return False
    try:
        metadata = _metadata(path)
        metrics = _read_csv(output / "case_metrics.csv")
    except (OSError, ValueError):
        return False
    return (
        all(metadata.get(field) == value for field, value in key.items())
        and set(metrics.get("case", pd.Series(dtype=str))) == set(SCHEDULER_CASES)
    )


def _concat_frames(first: pd.DataFrame, second: pd.DataFrame, sort_columns: list[str]) -> pd.DataFrame:
    if first.empty:
        result = second.copy()
    elif second.empty:
        result = first.copy()
    else:
        result = pd.concat([first, second], ignore_index=True, sort=False)
    available = [column for column in sort_columns if column in result]
    return result.sort_values(available, kind="stable").reset_index(drop=True) if available else result


def _merge(baseline: CaseRunArtifacts, scheduler: CaseRunArtifacts) -> CaseRunArtifacts:
    merged = CaseRunArtifacts(
        intervals=_concat_frames(
            baseline.intervals, scheduler.intervals,
            ["seed", "case", "timestamp", "microgrid_id"],
        ),
        sessions=_concat_frames(
            baseline.sessions, scheduler.sessions,
            ["seed", "case", "session_id"],
        ),
        metrics=_concat_frames(baseline.metrics, scheduler.metrics, ["seed", "case"]),
        network=_concat_frames(
            baseline.network, scheduler.network,
            ["seed", "case", "timestamp", "trade_id"],
        ),
        settlement=_concat_frames(
            baseline.settlement, scheduler.settlement,
            ["seed", "case", "timestamp", "trade_id"],
        ),
        runtime=_concat_frames(
            baseline.runtime, scheduler.runtime,
            ["seed", "case", "timestamp"],
        ),
    )
    expected = set(CASE_NAMES[:7])
    actual = set(merged.metrics.get("case", pd.Series(dtype=str)))
    if actual != expected:
        raise ValueError(f"Merged cases differ from C0-C6: expected={sorted(expected)} actual={sorted(actual)}")
    case_counts = merged.metrics["case"].value_counts()
    if not case_counts.eq(1).all():
        raise ValueError(f"Merged artifacts contain duplicate case summaries: {case_counts.to_dict()}")
    requested = pd.to_numeric(merged.metrics["requested_kwh"], errors="raise")
    if float(requested.max() - requested.min()) > 1e-8:
        raise AssertionError("Matched C0-C6 cases do not have identical requested EV energy")
    reference = _normalised_session_signature(merged.sessions, "C0_GRID_UNCONTROLLED")
    for case in CASE_NAMES[1:7]:
        _assert_same_session_signature(
            reference,
            _normalised_session_signature(merged.sessions, case),
            f"merged case {case}",
        )
    return merged


def _combine_case_artifacts(artifacts: list[CaseRunArtifacts]) -> CaseRunArtifacts:
    if not artifacts:
        raise ValueError("At least one scheduler case artifact is required")
    combined = artifacts[0]
    for item in artifacts[1:]:
        combined = CaseRunArtifacts(
            intervals=_concat_frames(combined.intervals, item.intervals, ["seed", "case", "timestamp", "microgrid_id"]),
            sessions=_concat_frames(combined.sessions, item.sessions, ["seed", "case", "session_id"]),
            metrics=_concat_frames(combined.metrics, item.metrics, ["seed", "case"]),
            network=_concat_frames(combined.network, item.network, ["seed", "case", "timestamp", "trade_id"]),
            settlement=_concat_frames(combined.settlement, item.settlement, ["seed", "case", "timestamp", "trade_id"]),
            runtime=_concat_frames(combined.runtime, item.runtime, ["seed", "case", "timestamp"]),
        )
    return combined


def _case_cache_matches(directory: Path, key: dict[str, object], case: str) -> bool:
    metadata_path = directory / "case_run_metadata.json"
    if not metadata_path.is_file() or any(not (directory / name).is_file() for name in EXPECTED_FILES):
        return False
    try:
        metadata = _metadata(metadata_path)
        metrics = _read_csv(directory / "case_metrics.csv")
    except (OSError, ValueError):
        return False
    return (
        all(metadata.get(field) == value for field, value in key.items())
        and metadata.get("case") == case
        and list(metrics.get("case", pd.Series(dtype=str))) == [case]
    )


def _assert_seed_and_scenario(
    baseline_metadata: dict[str, object],
    forecast_metadata: dict[str, object],
    seed: int,
    expected_fingerprint: str,
) -> None:
    for label, metadata in (("baseline", baseline_metadata), ("forecast", forecast_metadata)):
        if int(metadata.get("seed", -1)) != int(seed):
            raise ValueError(f"{label} cache seed does not match requested seed {seed}")
        if metadata.get("history_policy") != FORECAST_HISTORY_POLICY:
            raise ValueError(f"{label} cache does not use {FORECAST_HISTORY_POLICY}")
        fingerprint = metadata.get("scenario_fingerprint_sha256")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError(f"{label} cache lacks a scenario content fingerprint")
        if fingerprint != expected_fingerprint:
            raise ValueError(
                f"{label} cache fingerprint does not match the freshly prepared scenario"
            )
    baseline_scenario = baseline_metadata.get("scenario_id")
    forecast_scenario = forecast_metadata.get("scenario_id")
    if not baseline_scenario or not forecast_scenario or baseline_scenario != forecast_scenario:
        raise ValueError("Baseline and forecast caches describe different deterministic scenarios")
    state_contract = optimizer_state_metadata()
    if any(baseline_metadata.get(field) != value for field, value in state_contract.items()):
        raise ValueError("baseline cache does not use the current optimizer-state contract")


def _normalised_session_signature(
    frame: pd.DataFrame,
    case: str | None = None,
) -> pd.DataFrame:
    columns = [
        "session_id",
        "microgrid_id",
        "arrival",
        "departure",
        "requested_energy_kwh",
    ]
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"session signature lacks fields: {sorted(missing)}")
    selected = frame.loc[frame["case"].eq(case)].copy() if case is not None else frame.copy()
    if selected.empty:
        raise ValueError(f"session signature is empty for {case or 'prepared scenario'}")
    if selected["session_id"].duplicated().any():
        raise ValueError(f"duplicate session identifiers in {case or 'prepared scenario'}")
    output = selected[columns].copy()
    output["arrival"] = pd.to_datetime(output["arrival"], utc=True).astype("int64")
    output["departure"] = pd.to_datetime(output["departure"], utc=True).astype("int64")
    output["requested_energy_kwh"] = pd.to_numeric(
        output["requested_energy_kwh"], errors="raise"
    ).round(9)
    return output.sort_values("session_id", kind="stable").reset_index(drop=True)


def _assert_same_session_signature(
    expected: pd.DataFrame,
    observed: pd.DataFrame,
    label: str,
) -> None:
    try:
        pd.testing.assert_frame_equal(expected, observed, check_dtype=False, check_exact=True)
    except AssertionError as exc:
        raise AssertionError(f"{label} does not use the identical canonical session set") from exc


def _signature_sha256(signature: pd.DataFrame) -> str:
    payload = signature.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_proposed_trades(
    network: pd.DataFrame,
    path: Path,
    state_path: Path | None = None,
) -> None:
    """Write trade requests and full interval states as separate artifacts.

    ``proposed_trades.csv`` contains only actual bilateral proposals, so blank
    seller/buyer identifiers from interval-state evidence cannot enter stage
    07 as trades.  The companion state file preserves every AC-screened
    interval, including intervals with no proposed trade.
    """

    state_path = state_path or path.with_name("proposed_network_states.csv")
    if network.empty:
        trade_columns = [
            "timestamp", "scenario_id", "seed", "case", "trade_id", "seller_id",
            "buyer_id", "proposed_kwh", "seller_bus", "buyer_bus",
        ]
        state_columns = [
            "timestamp", "scenario_id", "seed", "case", "network_record_type",
            "base_active_kw_json", "base_reactive_kvar_json",
            "buyer_demand_in_base", "ev_power_factor_lagging",
        ]
        pd.DataFrame(columns=trade_columns).to_csv(path, index=False)
        pd.DataFrame(columns=state_columns).to_csv(state_path, index=False)
        return
    eligible = network.copy()
    if "case" in eligible:
        eligible = eligible.loc[eligible["case"] != "C5_NO_AC"].copy()
    if "network_record_type" in eligible:
        proposals = eligible.loc[eligible["network_record_type"] == "trade"].copy()
        states = eligible.loc[eligible["network_record_type"] == "interval_state"].copy()
    else:
        proposals = eligible
        states = pd.DataFrame()
    keep = [
        column
        for column in (
            "timestamp", "scenario_id", "seed", "case", "trade_id", "seller_id", "buyer_id",
            "proposed_kwh", "seller_bus", "buyer_bus", "unit_energy_price", "buyer_priority",
            "base_active_kw_json", "base_reactive_kvar_json", "pv_available_kw_json",
            "scheduled_ev_kw_json", "local_pv_used_kw_json", "pretrade_grid_import_kw_json",
            "buyer_demand_in_base", "ev_power_factor_lagging", "pv_power_factor",
            "operating_state_model",
        )
        if column in proposals
    ]
    output = proposals[keep]
    sort_columns = [column for column in ("seed", "case", "timestamp", "trade_id") if column in keep]
    if sort_columns:
        output = output.sort_values(sort_columns, kind="stable")
    output.to_csv(path, index=False)

    state_keep = [
        column
        for column in (
            "timestamp", "scenario_id", "seed", "case", "network_record_type",
            "interval_hours", "base_active_kw_json", "base_reactive_kvar_json",
            "pv_available_kw_json", "scheduled_ev_kw_json", "local_pv_used_kw_json",
            "pretrade_grid_import_kw_json", "buyer_demand_in_base",
            "ev_power_factor_lagging", "pv_power_factor", "operating_state_model",
        )
        if column in states
    ]
    state_output = states[state_keep].copy() if state_keep else pd.DataFrame(
        columns=[
            "timestamp", "scenario_id", "seed", "case", "network_record_type",
            "base_active_kw_json", "base_reactive_kvar_json",
            "buyer_demand_in_base", "ev_power_factor_lagging",
        ]
    )
    state_sort = [
        column for column in ("seed", "case", "timestamp") if column in state_output
    ]
    if state_sort:
        state_output = state_output.sort_values(state_sort, kind="stable")
    state_output.to_csv(state_path, index=False)


def _write_iot_replay(artifacts: CaseRunArtifacts, path: Path) -> None:
    base = load_config("base")
    interval_hours = float(base["slot_minutes"]) / 60.0
    intervals = artifacts.intervals.loc[
        artifacts.intervals["case"] == "C4_PROPOSED"
    ].copy()
    if intervals.empty:
        raise ValueError("C4 interval results are required for IoT replay")
    intervals["_timestamp_utc"] = pd.to_datetime(intervals["timestamp"], utc=True)
    replay = pd.DataFrame(
        {
            "timestamp": intervals["_timestamp_utc"].map(lambda value: value.isoformat()),
            "microgrid_id": intervals["microgrid_id"].astype(str),
            "pv_power_mw": np.rint(
                pd.to_numeric(intervals["pv_available_kwh"]) / interval_hours * 1_000_000
            ).astype("int64"),
            "ev_power_mw": np.rint(
                pd.to_numeric(intervals["scheduled_kwh"]) / interval_hours * 1_000_000
            ).astype("int64"),
            "remaining_energy_mwh": np.rint(
                pd.to_numeric(intervals["requested_active_kwh"]) * 1_000_000
            ).astype("int64"),
            "connected": np.where(pd.to_numeric(intervals["requested_active_kwh"]) > 1e-12, "true", "false"),
            "minimum_voltage_millipu": "",
            "maximum_current_ma": "",
            "loss_energy_mwh": "",
            "source_classification": "derived_simulated_C4_state_for_deterministic_replay",
        }
    )
    if artifacts.network.empty or "case" not in artifacts.network:
        network = pd.DataFrame()
    else:
        network = artifacts.network.loc[artifacts.network["case"] == "C4_PROPOSED"].copy()
    if not network.empty:
        if "network_record_type" in network:
            network = network.loc[
                network["network_record_type"] == "interval_state"
            ].copy()
        network["_timestamp_utc"] = pd.to_datetime(network["timestamp"], utc=True)
        loss_column = (
            "full_state_total_i2r_loss_kwh"
            if "full_state_total_i2r_loss_kwh" in network
            else "loss_kwh"
        )
        grouped = network.groupby("_timestamp_utc", sort=True).agg(
            minimum_voltage_pu=("post_min_voltage_pu", "min"),
            maximum_current_a=("post_max_current_a", "max"),
            loss_energy_kwh=(loss_column, "sum"),
        )
        first_by_time = replay.groupby("timestamp", sort=False).head(1).index
        for index in first_by_time:
            timestamp = pd.Timestamp(replay.at[index, "timestamp"])
            if timestamp not in grouped.index:
                continue
            row = grouped.loc[timestamp]
            values = row.to_numpy(float)
            if np.isfinite(values).all():
                replay.at[index, "minimum_voltage_millipu"] = str(int(round(row.minimum_voltage_pu * 1_000)))
                replay.at[index, "maximum_current_ma"] = str(int(round(row.maximum_current_a * 1_000)))
                replay.at[index, "loss_energy_mwh"] = str(int(round(row.loss_energy_kwh * 1_000_000)))
    replay.to_csv(path, index=False)


def main() -> int:
    args = _parser().parse_args()
    ensure_result_dirs()
    forecast_dir = args.forecast_dir.resolve()
    baseline_dir = args.baseline_dir.resolve()
    scheduler_dir = args.scheduler_output_dir.resolve()
    output_dir = args.output_dir.resolve()
    forecast_metadata = _metadata(forecast_dir / "forecast_run_metadata.json")
    baseline_metadata = _metadata(baseline_dir / "baseline_run_metadata.json")
    prepared = prepare_experiment(args.seed)
    expected_fingerprint = str(prepared.scenario.metadata.get("fingerprint_sha256") or "")
    if not expected_fingerprint:
        raise RuntimeError("freshly prepared scenario lacks a content fingerprint")
    _assert_seed_and_scenario(
        baseline_metadata,
        forecast_metadata,
        args.seed,
        expected_fingerprint,
    )
    baseline = _read_case_outputs(baseline_dir)
    prepared_signature = _normalised_session_signature(prepared.sessions)
    for case in CASE_NAMES[:2]:
        _assert_same_session_signature(
            prepared_signature,
            _normalised_session_signature(baseline.sessions, case),
            f"baseline case {case}",
        )
    forecasts = _load_scheduler_forecasts(forecast_dir)
    key = _scheduler_key(args.seed, forecast_dir, expected_fingerprint)

    if not args.force and _matching_scheduler_cache(scheduler_dir, key):
        scheduler = _read_case_outputs(scheduler_dir)
        cache_hit = True
    else:
        # Training histories are not scheduler inputs. Release them before the
        # long closed-loop simulation to bound memory in constrained runners.
        prepared.historical_pv_kw = pd.DataFrame()
        prepared.historical_ev_kw = pd.DataFrame()
        gc.collect()
        case_directories: list[Path] = []
        for case in SCHEDULER_CASES:
            case_dir = scheduler_dir / "cases" / case
            if not args.force and _case_cache_matches(case_dir, key, case):
                print(f"case={case} cache_hit=true", flush=True)
            else:
                print(f"case={case} cache_hit=false status=running", flush=True)
                artifact = run_matched_cases(prepared, forecasts, cases=(case,))
                write_case_outputs(artifact, case_dir)
                write_json(
                    case_dir / "case_run_metadata.json",
                    {
                        **key,
                        "case": case,
                        "scenario_id": prepared.scenario.scenario_id,
                        "scenario_fingerprint_sha256": prepared.scenario.metadata.get("fingerprint_sha256"),
                    },
                )
                print(f"case={case} status=completed", flush=True)
                del artifact
            case_directories.append(case_dir)
            gc.collect()
        scheduler = _combine_case_artifacts([_read_case_outputs(path) for path in case_directories])
        write_case_outputs(scheduler, scheduler_dir)
        write_json(
            scheduler_dir / "scheduler_run_metadata.json",
            {
                **key,
                "scenario_id": prepared.scenario.scenario_id,
                "scenario_fingerprint_sha256": prepared.scenario.metadata.get("fingerprint_sha256"),
                "included_session_count": len(prepared.sessions),
                "excluded_session_count": len(prepared.excluded_sessions),
                "C6_policy": (
                    "same solve_horizon_lp optimizer with exact future-arrival-only session-identity "
                    "aggregate and future PV truth; oracle upper bound only"
                ),
                "C6_ev_forecast_semantics": "exact_future_arrivals_only",
                "C5_policy": "AC-screening ablation; ineligible for physical-feasibility claims",
            },
        )
        cache_hit = False

    for case in SCHEDULER_CASES:
        _assert_same_session_signature(
            prepared_signature,
            _normalised_session_signature(scheduler.sessions, case),
            f"scheduler case {case}",
        )
    combined = _merge(baseline, scheduler)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_case_outputs(combined, output_dir)
    _write_proposed_trades(
        combined.network,
        output_dir / "proposed_trades.csv",
        output_dir / "proposed_network_states.csv",
    )
    _write_iot_replay(combined, output_dir / "iot_replay_observations.csv")
    write_json(
        output_dir / "matched_case_run_metadata.json",
        {
            "schema_version": "objective3.matched-cases.v2",
            "seed": int(args.seed),
            "scenario_id": baseline_metadata.get("scenario_id"),
            "scenario_fingerprint_sha256": expected_fingerprint,
            "history_policy": FORECAST_HISTORY_POLICY,
            "source_tree_sha256": key["source_tree_sha256"],
            "entrypoint_sha256": key["entrypoint_sha256"],
            "canonical_session_signature_sha256": _signature_sha256(prepared_signature),
            "cases": list(CASE_NAMES[:7]),
            "requested_kwh": float(pd.to_numeric(combined.metrics["requested_kwh"]).iloc[0]),
            "same_requested_energy_gate": True,
            "scheduler_cache_hit": cache_hit,
            "external_C7_status": "PENDING_EXTERNAL_REAL_MQTT_IPFS_BESU",
            "data_classification": "derived matched closed-loop simulation; C7 not represented as completed",
            **optimizer_state_metadata(),
        },
    )
    print(f"scheduler_cache_hit={str(cache_hit).lower()} output_dir={output_dir}")
    print(combined.metrics[["case", "requested_kwh", "served_kwh", "grid_import_kwh", "feasible_gate"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
