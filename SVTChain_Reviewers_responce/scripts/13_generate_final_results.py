#!/usr/bin/env python3
"""Generate publication artifacts from available, explicitly classified evidence.

This entry point is intentionally conservative: it can produce an incomplete
report from partial local results, but it never upgrades an in-process replay to
MQTT, a hash to an IPFS CID, a configured gas value to a Besu receipt, a
reference feeder to Objective 1 topology, or 15-minute timing to one-minute
real-time evidence.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401

from objective3.evaluation.reporting import REQUIRED_CASES, generate_publication_package
from objective3.data.floating_pv_loader import (
    FLOATING_PV_ACQUIRED_STATUS,
    FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS,
)
from objective3.experiments import FORECAST_HISTORY_POLICY, FORECAST_MODEL_VERSION
from objective3.reproducibility import sha256_file
from objective3.scheduling import (
    DECISION_PATH_ORDER,
    DECISION_PATH_SCHEMA_VERSION,
    RUNTIME_DATA_CLASSIFICATION,
    RUNTIME_MEASUREMENT_METHOD,
    optimizer_state_metadata,
)


CASE_FILES = (
    "case_metrics.csv",
    "case_interval_results.csv",
    "case_session_results.csv",
    "network_validated_trades.csv",
    "settlement.csv",
    "runtime.csv",
)

C7_CASE = "C7_FULL_DIGITAL_TESTBED"
C7_EXECUTION_ORDER = (
    "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--docs-dir", type=Path)
    return parser


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return {}
    return dict(payload) if isinstance(payload, Mapping) else {}


def _successful_c7_case_artifacts(
    repository: Path,
    intermediate: Path,
    iot_payload: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Return a provenance-linked C7 bundle only after the live run succeeded."""

    try:
        plan_commitments = int(iot_payload.get("pre_delivery_plan_commitments", 0))
    except (TypeError, ValueError, OverflowError):
        return {}
    state_contract = optimizer_state_metadata()
    source_tree_sha256 = _current_source_tree_hash(repository)
    successful = bool(
        iot_payload.get("status") == "success"
        and iot_payload.get("case") == C7_CASE
        and iot_payload.get("is_research_evidence") is True
        and iot_payload.get("is_real_mqtt") is True
        and iot_payload.get("gateway_to_scheduler_state_path") is True
        and iot_payload.get("future_rows_visible_to_scheduler") is False
        and iot_payload.get("energy_decisions_match_c4") is True
        and iot_payload.get("all_plan_receipts_successful") is True
        and plan_commitments > 0
        and iot_payload.get("market_network_decision_committed_before_delivery") is True
        and iot_payload.get("plan_delivery_order_valid") is True
        and iot_payload.get("settlement_consumed_committed_decisions") is True
        and iot_payload.get("causal_execution_order") == C7_EXECUTION_ORDER
        and source_tree_sha256 is not None
        and iot_payload.get("source_tree_sha256") == source_tree_sha256
        and all(
            iot_payload.get(field) == expected
            for field, expected in state_contract.items()
        )
    )
    if not successful:
        return {}

    directory = intermediate / "c7_digital_testbed"
    output_directory = iot_payload.get("case_output_dir")
    if not isinstance(output_directory, str) or not output_directory.strip():
        return {}
    if Path(output_directory).resolve() != directory.resolve():
        return {}

    scenario_id = str(iot_payload.get("scenario_id", "")).strip()
    if not scenario_id:
        return {}
    artifacts: dict[str, pd.DataFrame] = {}
    run_seed: str | None = None
    core_files = {
        "case_metrics.csv",
        "case_interval_results.csv",
        "case_session_results.csv",
        "runtime.csv",
    }
    for filename in CASE_FILES:
        frame = _read_csv(directory / filename)
        if frame.empty:
            if filename in core_files:
                return {}
            artifacts[filename] = frame
            continue
        if (
            "case" not in frame
            or not frame["case"].astype(str).eq(C7_CASE).all()
            or "scenario_id" not in frame
            or set(frame["scenario_id"].astype(str)) != {scenario_id}
            or "seed" not in frame
            or len(set(frame["seed"].astype(str))) != 1
        ):
            return {}
        if filename in core_files:
            for field, expected in state_contract.items():
                if field not in frame:
                    return {}
                if isinstance(expected, float):
                    observed = pd.to_numeric(frame[field], errors="coerce")
                    if not observed.notna().all() or not observed.eq(expected).all():
                        return {}
                elif not frame[field].astype(str).eq(str(expected)).all():
                    return {}
        frame_seed = str(frame["seed"].iloc[0])
        if run_seed is None:
            run_seed = frame_seed
        elif frame_seed != run_seed:
            return {}
        artifacts[filename] = frame
    return artifacts


def _case_artifact(
    intermediate: Path,
    filename: str,
    c7_artifacts: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Prefer the combined C0-C6 output and append an authenticated C7 run."""

    combined = _read_csv(intermediate / filename)
    if combined.empty:
        candidates = [intermediate / "baselines" / filename]
        case_root = intermediate / "scheduler_cases" / "cases"
        if case_root.is_dir():
            candidates.extend(path / filename for path in sorted(case_root.iterdir()) if path.is_dir())
        frames = [frame for frame in (_read_csv(path) for path in candidates) if not frame.empty]
        output = (
            pd.concat(frames, ignore_index=True, sort=False)
            if frames
            else pd.DataFrame()
        )
    else:
        output = combined

    c7 = (c7_artifacts or {}).get(filename, pd.DataFrame())
    if not c7.empty:
        if "case" in output:
            output = output.loc[~output["case"].astype(str).eq(C7_CASE)].copy()
        output = pd.concat([output, c7], ignore_index=True, sort=False)
    if output.empty:
        return output
    return output.drop_duplicates(ignore_index=True)


def _normalize_settlement(frame: pd.DataFrame) -> pd.DataFrame:
    """Expose integer-mWh evidence in kWh without changing the source rows."""

    if frame.empty:
        return frame
    output = frame.copy()
    for source, target in (
        ("proposed_mwh", "proposed_kwh"),
        ("network_approved_mwh", "network_approved_kwh"),
        ("sent_mwh", "sent_kwh"),
        ("received_mwh", "received_kwh"),
        ("loss_mwh", "loss_kwh"),
    ):
        if source in output:
            converted = pd.to_numeric(output[source], errors="coerce") / 1_000_000.0
            if target not in output:
                output[target] = converted
            else:
                existing = pd.to_numeric(output[target], errors="coerce")
                output[target] = existing.where(existing.notna(), converted)
    integer_columns = {
        "buyer_payment_microcurrency",
        "seller_credit_microcurrency",
        "network_charge_microcurrency",
    }
    if integer_columns.issubset(output.columns) and "settlement_residual_microcurrency" not in output:
        output["settlement_residual_microcurrency"] = (
            pd.to_numeric(output["buyer_payment_microcurrency"], errors="coerce")
            - pd.to_numeric(output["seller_credit_microcurrency"], errors="coerce")
            - pd.to_numeric(output["network_charge_microcurrency"], errors="coerce")
        )
    if "buyer_savings_microcurrency" in output and "buyer_savings" not in output:
        output["buyer_savings"] = pd.to_numeric(output["buyer_savings_microcurrency"], errors="coerce") / 1_000_000.0
    if "seller_credit" in output and "seller_revenue" not in output:
        output["seller_revenue"] = pd.to_numeric(output["seller_credit"], errors="coerce")
    if "delivery_source_kind" not in output:
        output["delivery_source_kind"] = "derived"
    output["reporting_conversion"] = "integer mWh divided by 1,000,000 to kWh"
    return output


def derive_uncertainty_ablation(case_metrics: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """Create a matched C3 point-versus-C4 guarded ablation table."""

    if case_metrics.empty or "case" not in case_metrics:
        return pd.DataFrame()
    c3 = case_metrics.loc[case_metrics["case"].eq("C3_JOINT_FORECAST")].copy()
    c4 = case_metrics.loc[case_metrics["case"].eq("C4_PROPOSED")].copy()
    keys = [column for column in ("scenario_id", "seed") if column in case_metrics]
    if c3.empty or c4.empty or not keys:
        return pd.DataFrame()
    requested = "requested_kwh"
    metrics = [
        column for column in (
            "grid_import_kwh",
            "grid_energy_cost",
            "total_external_and_network_cost",
            "pv_utilization",
            "curtailment_kwh",
            "peak_grid_kw",
            "p2p_delivered_kwh",
            "reliability",
            "deadline_completion_rate",
            "unmet_kwh",
        )
        if column in case_metrics
    ]
    required = keys + ([requested] if requested in case_metrics else []) + metrics
    left = c3[required].rename(columns={column: f"c3_{column}" for column in required if column not in keys})
    right = c4[required].rename(columns={column: f"c4_{column}" for column in required if column not in keys})
    paired = left.merge(right, on=keys, how="inner", validate="one_to_one")
    if paired.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for pair in paired.itertuples(index=False):
        values = pair._asdict()
        if requested in case_metrics:
            c3_requested = float(values[f"c3_{requested}"])
            c4_requested = float(values[f"c4_{requested}"])
            requested_equal = abs(c3_requested - c4_requested) <= tolerance
        else:
            c3_requested = c4_requested = np.nan
            requested_equal = False
        for metric in metrics:
            c3_value = pd.to_numeric(pd.Series([values[f"c3_{metric}"]]), errors="coerce").iloc[0]
            c4_value = pd.to_numeric(pd.Series([values[f"c4_{metric}"]]), errors="coerce").iloc[0]
            rows.append(
                {
                    **{key: values[key] for key in keys},
                    "metric": metric,
                    "C3_point_joint_forecast": c3_value,
                    "C4_asymmetric_guard": c4_value,
                    "C4_minus_C3": c4_value - c3_value if np.isfinite(c3_value) and np.isfinite(c4_value) else np.nan,
                    "requested_kwh_C3": c3_requested,
                    "requested_kwh_C4": c4_requested,
                    "same_requested_energy": requested_equal,
                    "ablation_status": "AVAILABLE_MATCHED" if requested_equal else "INELIGIBLE_DEMAND_MISMATCH",
                    "data_classification": "derived matched C3 point versus C4 calibrated-guard simulation",
                }
            )
    return pd.DataFrame(rows)


def _iot_frame(path: Path) -> pd.DataFrame:
    payload = _read_json(path)
    if not payload:
        return pd.DataFrame()
    row = {key: value for key, value in payload.items() if not isinstance(value, (dict, list))}
    latency = payload.get("latency_metrics")
    if isinstance(latency, Mapping):
        row.update(latency)
    # Do not invent a C7 case label. Only an explicit producer field can link
    # a real MQTT run to the C7 acceptance gate.
    return pd.DataFrame([row])


def _blockchain_frame(path: Path) -> pd.DataFrame:
    payload = _read_json(path)
    if not payload:
        return pd.DataFrame()
    common = {
        key: value
        for key, value in payload.items()
        if not isinstance(value, (dict, list))
    }
    rows: list[dict[str, Any]] = []
    batches = payload.get("batches")
    if isinstance(batches, list):
        rows.extend({**common, "record_type": "audit_batch", **batch} for batch in batches if isinstance(batch, Mapping))
    benchmark = payload.get("local_merkle_benchmark")
    if isinstance(benchmark, list):
        for item in benchmark:
            if not isinstance(item, Mapping):
                continue
            row = {**common, "record_type": "local_merkle_benchmark", **item}
            if item.get("build_time_ns") is not None:
                row["merkle_build_ms"] = float(item["build_time_ns"]) / 1_000_000.0
            if item.get("verification_time_ns") is not None:
                row["proof_verification_ms"] = float(item["verification_time_ns"]) / 1_000_000.0
            rows.append(row)
    if not rows:
        rows.append({**common, "record_type": "blockchain_stage_status"})
    return pd.DataFrame(rows)


def _pipeline_metadata(path: Path) -> tuple[dict[str, Any], bool | None, list[str]]:
    payload = _read_json(path)
    stages = payload.get("stages", [])
    stage_rows = [row for row in stages if isinstance(row, Mapping)] if isinstance(stages, list) else []
    test_rows = [row for row in stage_rows if row.get("stage") == "tests"]
    tests_passed = None if not test_rows else test_rows[-1].get("status") == "SUCCESS"
    commands: list[str] = []
    for row in stage_rows:
        command = row.get("command")
        if isinstance(command, list) and command:
            commands.append(subprocess.list2cmdline([str(value) for value in command]))
    return payload, tests_passed, commands


def _future_origin_audit(forecasts: pd.DataFrame, tests_passed: bool | None, repository: Path) -> bool | None:
    required = {"forecast_origin", "target_timestamp"}
    if forecasts.empty or not required.issubset(forecasts.columns) or tests_passed is None:
        return None
    if tests_passed is False:
        return False
    origins = pd.to_datetime(forecasts["forecast_origin"], errors="coerce", utc=True)
    targets = pd.to_datetime(forecasts["target_timestamp"], errors="coerce", utc=True)
    finite = origins.notna() & targets.notna()
    test_files = (
        repository / "tests" / "test_no_future_leakage.py",
        repository / "tests" / "test_forecast_origin.py",
        repository / "tests" / "test_future_ev_hidden.py",
        repository / "tests" / "test_causal_history_partition.py",
    )
    if not all(path.is_file() for path in test_files):
        return None
    if not finite.all():
        return False
    return bool((origins < targets).all())


def _valid_sha256(value: object) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdefABCDEF" for character in text)


def _current_source_tree_hash(repository: Path) -> str | None:
    source = repository / "src" / "objective3"
    files = sorted(source.rglob("*.py"), key=lambda path: path.as_posix()) if source.is_dir() else []
    if not files:
        return None
    digest = sha256()
    for path in files:
        digest.update(path.relative_to(repository).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _forecast_scenario_metadata_audit(
    repository: Path,
    forecasts: pd.DataFrame,
    cases: pd.DataFrame,
    forecast_metadata: Mapping[str, Any],
    scheduler_metadata: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Tie causal-policy labels to the actual forecast and scheduler artifacts."""

    required_forecast = {
        "schema_version",
        "seed",
        "history_policy",
        "scenario_id",
        "scenario_fingerprint_sha256",
        "prediction_rows",
        "source_tree_sha256",
    }
    required_scheduler = {
        "schema_version",
        "seed",
        "scenario_id",
        "scenario_fingerprint_sha256",
        "forecast_sha256",
        "source_tree_sha256",
    }
    if forecasts.empty or cases.empty:
        return None, "forecast or matched-case evidence is absent"
    missing = sorted(
        (required_forecast - set(forecast_metadata))
        | (required_scheduler - set(scheduler_metadata))
    )
    required_columns = {"model_version", "forecast_origin", "target_timestamp"}
    if missing or not required_columns.issubset(forecasts.columns):
        column_missing = sorted(required_columns - set(forecasts.columns))
        details = [*(f"metadata:{item}" for item in missing), *(f"forecast:{item}" for item in column_missing)]
        return None, "required causal run metadata missing: " + ", ".join(details)
    forecast_path = repository / "results" / "intermediate" / "rolling_origin_forecasts.csv"
    source_hash = _current_source_tree_hash(repository)
    if not forecast_path.is_file() or source_hash is None:
        return None, "forecast file or current Objective 3 source tree is absent"
    if "scenario_id" not in cases or "seed" not in cases:
        return None, "matched cases do not expose scenario_id and seed"

    forecast_scenario = str(forecast_metadata["scenario_id"])
    scheduler_scenario = str(scheduler_metadata["scenario_id"])
    forecast_fingerprint = str(forecast_metadata["scenario_fingerprint_sha256"])
    scheduler_fingerprint = str(scheduler_metadata["scenario_fingerprint_sha256"])
    case_scenarios = set(cases["scenario_id"].dropna().astype(str))
    case_seeds = set(pd.to_numeric(cases["seed"], errors="coerce").dropna().astype(int))
    forecast_seed = int(forecast_metadata["seed"])
    scheduler_seed = int(scheduler_metadata["seed"])
    model_versions = set(forecasts["model_version"].dropna().astype(str))
    checks = {
        "forecast_schema_v2": forecast_metadata["schema_version"] == "objective3.forecast-run.v2",
        "scheduler_schema_v2": scheduler_metadata["schema_version"] == "objective3.scheduler-run.v2",
        "history_policy": forecast_metadata["history_policy"] == FORECAST_HISTORY_POLICY,
        "forecast_model_version": model_versions == {FORECAST_MODEL_VERSION},
        "prediction_row_count": int(forecast_metadata["prediction_rows"]) == len(forecasts),
        "scenario_id_match": forecast_scenario == scheduler_scenario and case_scenarios == {forecast_scenario},
        "scenario_fingerprint_match": (
            _valid_sha256(forecast_fingerprint)
            and forecast_fingerprint == scheduler_fingerprint
        ),
        "seed_match": forecast_seed == scheduler_seed and case_seeds == {forecast_seed},
        "forecast_file_match": scheduler_metadata["forecast_sha256"] == sha256_file(forecast_path),
        "current_source_match": (
            forecast_metadata["source_tree_sha256"] == source_hash
            and scheduler_metadata["source_tree_sha256"] == source_hash
        ),
    }
    passed = bool(all(checks.values()))
    failed = [name for name, value in checks.items() if not value]
    evidence = (
        f"policy={forecast_metadata['history_policy']!r}; scenario={forecast_scenario}; "
        f"fingerprint={forecast_fingerprint}; prediction_rows={len(forecasts)}; "
        + ("all metadata/hash checks matched" if passed else "failed checks=" + ",".join(failed))
    )
    return passed, evidence


def _receding_horizon_audit(
    repository: Path,
    intervals: pd.DataFrame,
    runtime: pd.DataFrame,
    cases: pd.DataFrame,
    scheduler_metadata: Mapping[str, Any],
    tests_passed: bool | None,
) -> tuple[bool | None, str]:
    """Audit actual optimized interval rows and their source-bound run metadata."""

    expected_cases = set(REQUIRED_CASES[2:7])
    required_metadata = {
        "schema_version",
        "cases",
        "seed",
        "scenario_id",
        "scenario_fingerprint_sha256",
        "source_tree_sha256",
    }
    required_intervals = {
        "case",
        "timestamp",
        "microgrid_id",
        "optimizer_status",
        "forecast_mode",
        "scenario_id",
        "seed",
    }
    required_runtime = {"case", "timestamp", "scenario_id", "seed"}
    if intervals.empty or runtime.empty or cases.empty or tests_passed is None:
        return None, "scheduler intervals, runtime, case metrics, or test status is absent"
    if tests_passed is False:
        return False, "the complete test stage failed"
    missing = sorted(
        (required_metadata - set(scheduler_metadata))
        | (required_intervals - set(intervals.columns))
        | (required_runtime - set(runtime.columns))
    )
    test_files = (
        repository / "tests" / "test_optimizer_feasibility.py",
        repository / "tests" / "test_ev_deadline.py",
        repository / "tests" / "test_future_ev_hidden.py",
    )
    base = _read_json(repository / "configs" / "base.yaml")
    if missing or not all(path.is_file() for path in test_files) or "horizon_slots" not in base:
        return None, "receding-horizon audit inputs missing: " + ", ".join(missing or ["tests/config horizon"])
    source_hash = _current_source_tree_hash(repository)
    if source_hash is None:
        return None, "current Objective 3 source tree is absent"

    controlled = intervals.loc[intervals["case"].isin(expected_cases)].copy()
    timed = runtime.loc[runtime["case"].isin(expected_cases)].copy()
    case_view = cases.loc[cases.get("case", pd.Series("", index=cases.index)).isin(expected_cases)].copy()
    if controlled.empty or timed.empty or set(controlled["case"].astype(str)) != expected_cases:
        return None, "complete C2-C6 interval/runtime evidence was not supplied"
    controlled["timestamp"] = pd.to_datetime(controlled["timestamp"], errors="coerce", utc=True)
    timed["timestamp"] = pd.to_datetime(timed["timestamp"], errors="coerce", utc=True)
    status = controlled["optimizer_status"].astype(str).str.casefold()
    forecast_mode = controlled["forecast_mode"].astype(str).str.strip().str.casefold()
    allowed_status = status.eq("baseline") | status.str.startswith("optimal")
    optimized_each_case = all(
        status.loc[controlled["case"].eq(case)].str.startswith("optimal").any()
        for case in expected_cases
    )
    interval_counts = controlled.groupby(["case", "timestamp"], dropna=False)["microgrid_id"].nunique()
    microgrid_count = controlled["microgrid_id"].nunique()
    runtime_keys = set(zip(timed["case"].astype(str), timed["timestamp"]))
    interval_keys = set(zip(controlled["case"].astype(str), controlled["timestamp"]))
    scheduler_scenario = str(scheduler_metadata["scenario_id"])
    scheduler_seed = int(scheduler_metadata["seed"])
    checks = {
        "scheduler_schema": scheduler_metadata["schema_version"] == "objective3.scheduler-run.v2",
        "configured_cases": set(map(str, scheduler_metadata["cases"])) == expected_cases,
        "multi_step_horizon": int(base["horizon_slots"]) > 1,
        "source_hash": scheduler_metadata["source_tree_sha256"] == source_hash,
        "scenario_fingerprint": _valid_sha256(scheduler_metadata["scenario_fingerprint_sha256"]),
        "scenario_id": (
            set(controlled["scenario_id"].astype(str)) == {scheduler_scenario}
            and set(case_view.get("scenario_id", pd.Series(dtype=object)).astype(str)) == {scheduler_scenario}
        ),
        "seed": (
            set(pd.to_numeric(controlled["seed"], errors="coerce").dropna().astype(int)) == {scheduler_seed}
            and set(pd.to_numeric(case_view.get("seed", pd.Series(dtype=float)), errors="coerce").dropna().astype(int)) == {scheduler_seed}
        ),
        "timestamps_complete": controlled["timestamp"].notna().all() and timed["timestamp"].notna().all(),
        "one_runtime_row_per_origin": not timed.duplicated(["case", "timestamp"]).any() and runtime_keys == interval_keys,
        "all_microgrids_each_origin": microgrid_count > 0 and interval_counts.eq(microgrid_count).all(),
        "forecast_mode": forecast_mode.ne("").all() and forecast_mode.ne("none").all(),
        "optimizer_status": allowed_status.all() and optimized_each_case,
    }
    passed = bool(all(checks.values()))
    failed = [name for name, value in checks.items() if not value]
    evidence = (
        f"C2-C6 origins={len(interval_keys)}; horizon_slots={base['horizon_slots']}; "
        f"microgrids={microgrid_count}; "
        + ("all row/metadata checks matched" if passed else "failed checks=" + ",".join(failed))
    )
    return passed, evidence


def _truthy_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.strip().str.casefold().isin(
        {"true", "1", "yes", "pass", "passed", "success", "verified"}
    )


def _runtime_timestamp_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def _runtime_path_audit(
    intervals: pd.DataFrame,
    runtime: pd.DataFrame,
    network: pd.DataFrame,
    *,
    slot_minutes: int,
    forecast_metadata_verified: bool | None,
    case: str = "C4_PROPOSED",
) -> tuple[bool | None, str]:
    """Verify row-level 15-minute decision-path runtime provenance.

    Runtime certification is limited to operational intervals where an active
    EV caused the causal optimizer to run. Idle control ticks remain in the
    timing table but are explicitly outside this complete-path scope.
    """

    required_runtime = {
        "timestamp",
        "case",
        "full_loop_runtime_ms",
        "optimizer_runtime_ms",
        "market_network_runtime_ms",
        "decision_path_schema_version",
        "decision_path_order",
        "decision_path_applicable",
        "state_stage_completed",
        "causal_forecast_stage_completed",
        "optimizer_stage_completed",
        "market_stage_completed",
        "ac_screen_stage_completed",
        "execution_stage_completed",
        "decision_path_complete",
        "control_interval_minutes",
        "runtime_data_classification",
        "runtime_measurement_method",
        "runtime_resolution_label",
        "one_minute_data_claim",
    }
    if runtime.empty or "case" not in runtime:
        return None, f"{case} runtime evidence was not supplied"
    scoped = runtime.loc[runtime["case"].astype(str).eq(case)].copy()
    if scoped.empty:
        return None, f"{case} runtime evidence was not supplied"
    missing = sorted(required_runtime - set(scoped.columns))
    if missing:
        return None, "complete decision-path runtime fields missing: " + ", ".join(missing)

    timestamps = _runtime_timestamp_series(scoped["timestamp"])
    applicable = _truthy_series(scoped["decision_path_applicable"])
    completed = _truthy_series(scoped["decision_path_complete"])
    applicable_rows = scoped.loc[applicable].copy()
    applicable_timestamps = timestamps.loc[applicable]
    stage_columns = (
        "state_stage_completed",
        "causal_forecast_stage_completed",
        "optimizer_stage_completed",
        "market_stage_completed",
        "ac_screen_stage_completed",
        "execution_stage_completed",
    )
    stage_ok = bool(
        len(applicable_rows)
        and all(_truthy_series(applicable_rows[column]).all() for column in stage_columns)
    )
    runtime_values = applicable_rows[
        ["optimizer_runtime_ms", "market_network_runtime_ms", "full_loop_runtime_ms"]
    ].apply(pd.to_numeric, errors="coerce")
    finite_runtime = bool(
        len(runtime_values)
        and runtime_values.notna().all().all()
        and np.isfinite(runtime_values.to_numpy(float)).all()
        and runtime_values.ge(0.0).all().all()
        and (
            runtime_values["full_loop_runtime_ms"] + 1e-9
            >= runtime_values["optimizer_runtime_ms"]
            + runtime_values["market_network_runtime_ms"]
        ).all()
    )
    row_metadata_ok = bool(
        scoped["decision_path_schema_version"].astype(str).eq(
            DECISION_PATH_SCHEMA_VERSION
        ).all()
        and scoped["decision_path_order"].astype(str).eq(DECISION_PATH_ORDER).all()
        and scoped["runtime_data_classification"].astype(str).eq(
            RUNTIME_DATA_CLASSIFICATION
        ).all()
        and scoped["runtime_measurement_method"].astype(str).eq(
            RUNTIME_MEASUREMENT_METHOD
        ).all()
        and pd.to_numeric(
            scoped["control_interval_minutes"], errors="coerce"
        ).eq(int(slot_minutes)).all()
        and scoped["runtime_resolution_label"].astype(str).eq(
            f"{int(slot_minutes)}-minute_control_interval"
        ).all()
        and not _truthy_series(scoped["one_minute_data_claim"]).any()
    )

    interval_ok = False
    if {
        "case",
        "timestamp",
        "microgrid_id",
        "optimizer_status",
        "forecast_mode",
    }.issubset(intervals.columns):
        interval_view = intervals.loc[
            intervals["case"].astype(str).eq(case)
        ].copy()
        interval_view["_timestamp_utc"] = _runtime_timestamp_series(
            interval_view["timestamp"]
        )
        optimized = interval_view.loc[
            interval_view["optimizer_status"].astype(str).str.startswith("optimal")
        ].copy()
        optimized_timestamps = set(optimized["_timestamp_utc"].dropna())
        interval_ok = bool(
            len(optimized_timestamps)
            and optimized_timestamps == set(applicable_timestamps.dropna())
            and optimized.groupby("_timestamp_utc")["microgrid_id"].nunique().eq(5).all()
            and optimized["forecast_mode"].astype(str).str.strip().ne("").all()
            and not optimized["forecast_mode"].astype(str).str.contains(
                "oracle", case=False, na=True
            ).any()
        )

    network_ok = False
    if {"case", "timestamp", "network_screening_executed"}.issubset(network.columns):
        state_view = network.loc[network["case"].astype(str).eq(case)].copy()
        if "network_record_type" in state_view:
            state_view = state_view.loc[
                state_view["network_record_type"].astype(str).eq("interval_state")
            ].copy()
        state_view["_timestamp_utc"] = _runtime_timestamp_series(
            state_view["timestamp"]
        )
        applicable_states = state_view.loc[
            state_view["_timestamp_utc"].isin(set(applicable_timestamps.dropna()))
        ]
        network_ok = bool(
            len(applicable_states) == len(applicable_timestamps)
            and applicable_states["_timestamp_utc"].nunique()
            == len(applicable_timestamps)
            and _truthy_series(
                applicable_states["network_screening_executed"]
            ).all()
        )

    checks = {
        "forecast_metadata_verified": forecast_metadata_verified is True,
        "runtime_timestamps_complete_unique": bool(
            timestamps.notna().all() and not timestamps.duplicated().any()
        ),
        "applicable_rows_present": bool(len(applicable_rows)),
        "all_applicable_rows_complete": bool(
            len(applicable_rows)
            and completed.loc[applicable].all()
            and not completed.loc[~applicable].any()
        ),
        "all_stages_complete": stage_ok,
        "runtime_values_finite_and_composed": finite_runtime,
        "row_metadata_exact": row_metadata_ok,
        "optimized_interval_keys_match": interval_ok,
        "full_state_network_keys_match": network_ok,
    }
    passed = bool(all(checks.values()))
    failed = [name for name, value in checks.items() if not value]
    evidence = (
        f"case={case}; resolution={slot_minutes} minutes; "
        f"applicable complete rows={int(completed.loc[applicable].sum())}/"
        f"{len(applicable_rows)}; method={RUNTIME_MEASUREMENT_METHOD}; "
        + ("all path and key checks matched" if passed else "failed checks=" + ",".join(failed))
    )
    return passed, evidence


def _boundary_audit(sessions: pd.DataFrame, slot_minutes: int, expected_cases: Iterable[str]) -> bool | None:
    required = {
        "case",
        "session_id",
        "arrival",
        "departure",
        "requested_energy_kwh",
        "served_energy_kwh",
        "unmet_energy_kwh",
        "microgrid_id",
    }
    if sessions.empty or not required.issubset(sessions.columns):
        return None
    expected = tuple(expected_cases)
    if any(case not in set(sessions["case"].astype(str)) for case in expected):
        return None
    arrivals = pd.to_datetime(sessions["arrival"], errors="coerce", utc=True)
    departures = pd.to_datetime(sessions["departure"], errors="coerce", utc=True)
    aligned = (
        arrivals.notna()
        & departures.notna()
        & (departures > arrivals)
        & arrivals.dt.second.eq(0)
        & departures.dt.second.eq(0)
        & arrivals.dt.minute.mod(slot_minutes).eq(0)
        & departures.dt.minute.mod(slot_minutes).eq(0)
    )
    identity = (
        pd.to_numeric(sessions["requested_energy_kwh"], errors="coerce")
        - pd.to_numeric(sessions["served_energy_kwh"], errors="coerce")
        - pd.to_numeric(sessions["unmet_energy_kwh"], errors="coerce")
    ).abs().le(1e-8)
    signatures = []
    for case in expected:
        signature_columns = [
            "session_id",
            "microgrid_id",
            "arrival",
            "departure",
            "requested_energy_kwh",
        ]
        group = sessions.loc[sessions["case"].eq(case), signature_columns].copy()
        group["requested_energy_kwh"] = pd.to_numeric(group["requested_energy_kwh"], errors="coerce")
        group["arrival"] = pd.to_datetime(group["arrival"], errors="coerce", utc=True)
        group["departure"] = pd.to_datetime(group["departure"], errors="coerce", utc=True)
        if group["session_id"].duplicated().any() or group[signature_columns].isna().any().any():
            return False
        signatures.append(group.sort_values("session_id").reset_index(drop=True))
    same = all(signatures[0].equals(frame) for frame in signatures[1:]) if signatures else False
    return bool(aligned.all() and identity.all() and same)


def _ev_forecast_effect(intervals: pd.DataFrame, tolerance: float) -> bool | None:
    if intervals.empty or "case" not in intervals or "scheduled_kwh" not in intervals:
        return None
    keys = [column for column in ("scenario_id", "seed", "timestamp", "microgrid_id") if column in intervals]
    if not {"timestamp", "microgrid_id"}.issubset(keys):
        return None
    c2 = intervals.loc[intervals["case"].eq("C2_PV_FORECAST"), keys + ["scheduled_kwh"]]
    c3 = intervals.loc[intervals["case"].eq("C3_JOINT_FORECAST"), keys + ["scheduled_kwh"]]
    if c2.empty or c3.empty:
        return None
    paired = c2.merge(c3, on=keys, suffixes=("_c2", "_c3"), how="inner")
    if paired.empty:
        return None
    difference = (
        pd.to_numeric(paired["scheduled_kwh_c3"], errors="coerce")
        - pd.to_numeric(paired["scheduled_kwh_c2"], errors="coerce")
    ).abs()
    return bool(difference.gt(tolerance).any())


def _enrich_settlement_identity(
    settlement: pd.DataFrame,
    network: pd.DataFrame,
) -> pd.DataFrame:
    """Fill sparse run identity fields from one-to-one network trade evidence."""

    if settlement.empty or network.empty:
        return settlement
    output = settlement.copy()
    trades = network.loc[
        network.get("network_record_type", pd.Series("", index=network.index))
        .astype(str)
        .eq("trade")
    ].copy()
    base_keys = [
        column
        for column in (
            "scenario_id", "case", "timestamp", "trade_id", "seller_id", "buyer_id"
        )
        if column in output and column in trades
    ]
    if not {"case", "timestamp", "trade_id", "seller_id", "buyer_id"}.issubset(base_keys):
        return output
    if "seed" not in trades:
        return output
    lookup = trades[base_keys + ["seed"]].copy()
    if lookup.duplicated(base_keys).any():
        raise ValueError("network trade evidence has duplicate identity rows")
    merged = output.merge(
        lookup.rename(columns={"seed": "_seed_from_network"}),
        on=base_keys,
        how="left",
        validate="many_to_one",
    )
    existing = pd.to_numeric(
        merged.get("seed", pd.Series(np.nan, index=merged.index)), errors="coerce"
    )
    derived = pd.to_numeric(merged.pop("_seed_from_network"), errors="coerce")
    merged["seed"] = existing.where(existing.notna(), derived)
    return merged


def collect_frames(repository_root: Path) -> dict[str, pd.DataFrame]:
    repository = repository_root.resolve()
    results = repository / "results"
    intermediate = results / "intermediate"
    final = results / "final"
    audit = results / "audit"
    iot_path = audit / "iot_testbed_metrics.json"
    c7_artifacts = _successful_c7_case_artifacts(
        repository,
        intermediate,
        _read_json(iot_path),
    )
    case_metrics = _case_artifact(intermediate, "case_metrics.csv", c7_artifacts)
    network = _case_artifact(
        intermediate, "network_validated_trades.csv", c7_artifacts
    )
    settlement = _enrich_settlement_identity(
        _normalize_settlement(
            _case_artifact(intermediate, "settlement.csv", c7_artifacts)
        ),
        network,
    )
    base = _read_json(repository / "configs" / "base.yaml")
    tolerance = float(base.get("numeric_tolerance", 1e-8))
    return {
        "dataset_inventory": _read_csv(final / "dataset_inventory.csv"),
        "forecasts": _read_csv(intermediate / "rolling_origin_forecasts.csv"),
        "pv_forecast_metrics": _read_csv(intermediate / "pv_forecast_metrics.csv"),
        "ev_forecast_metrics": _read_csv(intermediate / "ev_forecast_metrics.csv"),
        "horizon_sensitivity": _read_csv(intermediate / "forecast_horizon_sensitivity.csv"),
        "case_metrics": case_metrics,
        "intervals": _case_artifact(
            intermediate, "case_interval_results.csv", c7_artifacts
        ),
        "sessions": _case_artifact(
            intermediate, "case_session_results.csv", c7_artifacts
        ),
        "network": network,
        "settlement": settlement,
        "uncertainty": derive_uncertainty_ablation(case_metrics, tolerance),
        "stress": _read_csv(intermediate / "stress_test_metrics.csv"),
        "statistics": _read_csv(intermediate / "statistical_comparison.csv"),
        "runtime": _case_artifact(intermediate, "runtime.csv", c7_artifacts),
        "iot": _iot_frame(iot_path),
        "blockchain": _blockchain_frame(audit / "blockchain_metrics.json"),
        "audit": _read_csv(audit / "audit_replay.csv"),
    }


def _stress_matrix_audit(
    repository: Path,
    stress: pd.DataFrame,
) -> tuple[bool | None, str]:
    """Verify the complete configured seed/scenario/C1-C4 stress cross-product."""

    base = _read_json(repository / "configs" / "base.yaml")
    scenarios = _read_json(repository / "configs" / "scenarios.yaml")
    raw_seeds = base.get("scenario_seeds")
    stress_config = scenarios.get("stress")
    raw_names = stress_config.get("named") if isinstance(stress_config, Mapping) else None
    if not isinstance(raw_seeds, list) or not isinstance(raw_names, list):
        return None, "configured stress seeds or named scenarios were not supplied"
    try:
        expected_seeds = [int(seed) for seed in raw_seeds]
    except (TypeError, ValueError):
        return False, "configured stress seeds are not valid integers"
    expected_names = [str(name) for name in raw_names]
    if (
        len(expected_seeds) < 2
        or len(expected_seeds) != len(set(expected_seeds))
        or not expected_names
        or len(expected_names) != len(set(expected_names))
        or any(not name.strip() for name in expected_names)
    ):
        return False, "configured stress seeds/scenario names are empty, duplicated, or insufficient"
    summary_path = (
        repository
        / "results"
        / "intermediate"
        / "stress"
        / "stress_summary_metadata.json"
    )
    summary = _read_json(summary_path)
    if stress.empty or not summary:
        return None, "stress summary rows or stress_summary_metadata.json were not supplied"
    required = {"seed", "stress_name", "case", "stress_status", "evaluation_days"}
    missing = sorted(required - set(stress.columns))
    if missing:
        return False, "stress summary rows lack fields: " + ", ".join(missing)

    observed = stress[list(required)].copy()
    observed["seed"] = pd.to_numeric(observed["seed"], errors="coerce")
    observed["evaluation_days"] = pd.to_numeric(
        observed["evaluation_days"], errors="coerce"
    )
    key_columns = ["seed", "stress_name", "case"]
    expected_cases = {"C1_REACTIVE_P2P", "C4_PROPOSED"}
    expected_keys = {
        (seed, name, case)
        for seed in expected_seeds
        for name in expected_names
        for case in expected_cases
    }
    observed_keys: set[tuple[int, str, str]] = set()
    for row in observed.itertuples(index=False):
        if pd.notna(row.seed) and np.isfinite(float(row.seed)):
            observed_keys.add((int(row.seed), str(row.stress_name), str(row.case)))
    try:
        requested_seeds = [int(seed) for seed in summary.get("requested_seeds", [])]
        requested_names = [str(name) for name in summary.get("requested_stresses", [])]
        summary_days = int(summary["evaluation_days"])
        completed_rows = int(summary["completed_metric_rows"])
        pending_rows = int(summary["pending_rows"])
        error_rows = int(summary["error_rows"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, "stress summary metadata contains missing or invalid count/scope fields"
    checks = {
        "metadata_schema_v2": summary.get("schema_version") == "objective3.stress-summary.v2",
        "requested_seed_scope": bool(
            len(requested_seeds) == len(expected_seeds)
            and set(requested_seeds) == set(expected_seeds)
        ),
        "requested_scenario_scope": bool(
            len(requested_names) == len(expected_names)
            and set(requested_names) == set(expected_names)
        ),
        "row_keys_exact": observed_keys == expected_keys,
        "row_keys_unique": not observed.duplicated(key_columns).any(),
        "rows_finite": observed[["seed", "evaluation_days"]].notna().all().all(),
        "rows_completed": observed["stress_status"].astype(str).eq(
            "COMPLETED_SIMULATION"
        ).all(),
        "evaluation_window_consistent": bool(
            summary_days >= 1
            and observed["evaluation_days"].notna().all()
            and observed["evaluation_days"].eq(summary_days).all()
        ),
        "summary_counts_exact": bool(
            completed_rows == len(expected_keys)
            and pending_rows == 0
            and error_rows == 0
            and len(observed) == len(expected_keys)
        ),
    }
    passed = bool(all(checks.values()))
    failed = [name for name, value in checks.items() if not value]
    evidence = (
        f"configured stress matrix seeds={len(expected_seeds)}, scenarios={len(expected_names)}, "
        f"cases={len(expected_cases)}, expected rows={len(expected_keys)}, observed rows={len(observed)}; "
        + ("all scope/status/count checks matched" if passed else "failed checks=" + ",".join(failed))
    )
    return passed, evidence


def _floating_pv_report_metadata(
    repository: Path,
    inventory: pd.DataFrame,
) -> dict[str, Any]:
    """Classify one-minute evidence without trusting nominal file resolution."""

    default = {
        "official_one_minute_site_file_status": "NOT_EVIDENCED",
        "native_one_minute_site_file_acquired": False,
        "usable_native_one_minute_ac_power_validated": False,
        "one_minute_scheduling_experiment_run": False,
        "one_minute_validation_status": FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS,
        "one_minute_validation_reason": (
            "No inventory/provenance-linked official source with usable 60-second "
            "AC-power cadence and a separate scheduling run was supplied."
        ),
        "scored_control_resolution_seconds": 900,
    }
    provenance = _read_json(
        repository / "datasets" / "Floating_Solar_PV" / "PROVENANCE.json"
    )
    validation = provenance.get("validation")
    resources = provenance.get("resources")
    if (
        inventory.empty
        or not isinstance(validation, Mapping)
        or not isinstance(resources, list)
        or validation.get("status") != FLOATING_PV_ACQUIRED_STATUS
        or validation.get("one_minute_validation_status")
        != FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS
        or validation.get("native_wall_clock_modal_resolution_seconds") != 60
        or validation.get("canonical_valid_ac_power_modal_resolution_seconds") != 300
        or validation.get("usable_native_one_minute_ac_power_validated") is not False
        or validation.get("used_in_scored_control_run") is not False
        or validation.get("one_minute_scheduling_experiment_run") is not False
    ):
        return default
    required_columns = {"dataset", "path", "status", "sha256", "size_bytes"}
    if not required_columns.issubset(inventory.columns):
        return default
    candidates = inventory.loc[
        inventory["dataset"].astype(str).eq("Floating Solar PV")
        & inventory["status"].astype(str).eq(FLOATING_PV_ACQUIRED_STATUS)
    ]
    raw_resources = [
        resource
        for resource in resources
        if isinstance(resource, Mapping)
        and resource.get("publisher_filename") == "FPV_Windsor_CA_data.csv"
        and resource.get("modified") is False
    ]
    if len(candidates) != 1 or len(raw_resources) != 1:
        return default
    row = candidates.iloc[0]
    resource = raw_resources[0]
    try:
        datasets_root = (repository / "datasets").resolve()
        raw_path = (datasets_root / str(row["path"])).resolve()
        raw_path.relative_to(datasets_root)
        expected_size = int(resource["size_bytes"])
        expected_hash = str(resource["sha256"])
        linked = bool(
            str(row["path"]) == str(resource["local_path"]).removeprefix("datasets/")
            and str(row["sha256"]) == expected_hash
            and int(row["size_bytes"]) == expected_size
            and raw_path.is_file()
            and raw_path.stat().st_size == expected_size
            and sha256_file(raw_path) == expected_hash
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        linked = False
    if not linked:
        return default
    return {
        **default,
        "official_one_minute_site_file_status": FLOATING_PV_ACQUIRED_STATUS,
        "native_one_minute_site_file_acquired": True,
        "raw_site_file_resolution_seconds": 60,
        "usable_ac_power_resolution_seconds": 300,
        "one_minute_validation_reason": (
            "Official Windsor one-minute-row file acquired unchanged, but usable "
            "in-envelope INVACP has 300-second modal cadence; it was not used in "
            "the 900-second scored control and no one-minute experiment was run."
        ),
    }


def build_report_metadata(repository_root: Path, frames: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    repository = repository_root.resolve()
    base = _read_json(repository / "configs" / "base.yaml")
    tolerance = float(base.get("numeric_tolerance", 1e-8))
    slot_minutes = int(base.get("slot_minutes", 15))
    _, tests_passed, commands = _pipeline_metadata(repository / "results" / "final" / "pipeline_status.json")
    forecasts = frames.get("forecasts", pd.DataFrame())
    intervals = frames.get("intervals", pd.DataFrame())
    sessions = frames.get("sessions", pd.DataFrame())
    cases = frames.get("case_metrics", pd.DataFrame())
    runtime = frames.get("runtime", pd.DataFrame())
    stress_matrix_complete, stress_matrix_evidence = _stress_matrix_audit(
        repository,
        frames.get("stress", pd.DataFrame()),
    )
    floating_pv_metadata = _floating_pv_report_metadata(
        repository,
        frames.get("dataset_inventory", pd.DataFrame()),
    )
    forecast_metadata = _read_json(repository / "results" / "intermediate" / "forecast_run_metadata.json")
    scheduler_metadata = _read_json(repository / "results" / "intermediate" / "scheduler_cases" / "scheduler_run_metadata.json")
    stale_path = repository / "results" / "audit" / "STALE_PRE_FIX_WARNING.json"
    stale_payload = _read_json(stale_path)
    integrity_path = repository / "results" / "audit" / "independent_integrity_audit.json"
    integrity_payload = _read_json(integrity_path)
    available_cases = set(cases.get("case", pd.Series(dtype=object)).astype(str))
    oracle_policy = str(scheduler_metadata.get("C6_policy", "")).lower()
    c6_metrics = cases.loc[
        cases.get("case", pd.Series("", index=cases.index)).astype(str).eq("C6_ORACLE")
    ].copy()
    c6_intervals = intervals.loc[
        intervals.get("case", pd.Series("", index=intervals.index)).astype(str).eq("C6_ORACLE")
    ].copy()
    oracle_test = repository / "tests" / "test_c6_oracle_semantics.py"
    oracle_evidence_complete = bool(
        tests_passed is True
        and oracle_test.is_file()
        and "C6_ORACLE" in available_cases
        and "same solve_horizon_lp optimizer" in oracle_policy
        and "exact future-arrival-only" in oracle_policy
        and scheduler_metadata.get("C6_ev_forecast_semantics")
        == "exact_future_arrivals_only"
        and not c6_metrics.empty
        and "ev_forecast_semantics" in c6_metrics
        and c6_metrics["ev_forecast_semantics"].astype(str).eq(
            "exact_future_arrivals_only"
        ).all()
        and not c6_intervals.empty
        and "ev_forecast_semantics" in c6_intervals
        and c6_intervals["ev_forecast_semantics"].astype(str).eq(
            "exact_future_arrivals_only"
        ).all()
    )
    oracle_same_optimizer = True if oracle_evidence_complete else None
    matched_fingerprint = scheduler_metadata.get("scenario_fingerprint_sha256")
    independent_audit_verified = bool(
        integrity_payload.get("schema_version")
        == "objective3-independent-integrity-audit.v1"
        and integrity_payload.get("status") == "PASS"
        and integrity_payload.get("no_fabrication_verified") is True
        and isinstance(matched_fingerprint, str)
        and integrity_payload.get("scenario_fingerprint_sha256") == matched_fingerprint
        and integrity_payload.get("source_tree_sha256")
        == scheduler_metadata.get("source_tree_sha256")
        and integrity_payload.get("auditor_independent_of_implementation") is True
    )
    future_origin_audit = _future_origin_audit(forecasts, tests_passed, repository)
    forecast_metadata_verified, forecast_metadata_evidence = _forecast_scenario_metadata_audit(
        repository,
        forecasts,
        cases,
        forecast_metadata,
        scheduler_metadata,
    )
    runtime_path_complete, runtime_path_evidence = _runtime_path_audit(
        intervals,
        runtime,
        frames.get("network", pd.DataFrame()),
        slot_minutes=slot_minutes,
        forecast_metadata_verified=forecast_metadata_verified,
    )
    causal_test_path = repository / "tests" / "test_causal_history_partition.py"
    causal_partition_test = tests_passed if causal_test_path.is_file() else None
    genuine_rhc, genuine_rhc_evidence = _receding_horizon_audit(
        repository,
        intervals,
        runtime,
        cases,
        scheduler_metadata,
        tests_passed,
    )
    metadata: dict[str, Any] = {
        "repo_root": str(repository),
        "commands": [*commands, "python scripts/13_generate_final_results.py"],
        "matched_case_names": list(
            REQUIRED_CASES
            if C7_CASE in available_cases
            else REQUIRED_CASES[:7]
        ),
        "energy_tolerance_kwh": tolerance,
        "control_interval_seconds": slot_minutes * 60,
        "all_tests_passed": tests_passed,
        "boundary_sessions_handled": _boundary_audit(sessions, slot_minutes, REQUIRED_CASES[:7]),
        "no_future_leakage": future_origin_audit,
        "no_future_leakage_evidence": forecast_metadata_evidence,
        "forecast_history_policy": forecast_metadata.get("history_policy"),
        "expected_forecast_history_policy": FORECAST_HISTORY_POLICY,
        "causal_history_partition_test_passed": causal_partition_test,
        "forecast_scenario_metadata_verified": forecast_metadata_verified,
        "ev_forecast_causal_effect": _ev_forecast_effect(intervals, tolerance),
        "genuine_receding_horizon": genuine_rhc,
        "genuine_receding_horizon_evidence": genuine_rhc_evidence,
        "oracle_same_optimizer": oracle_same_optimizer,
        "oracle_same_optimizer_evidence": (
            "C6 rows use exact_future_arrivals_only and the shared solve_horizon_lp; "
            "oracle semantics regression passed"
            if oracle_evidence_complete
            else None
        ),
        "runtime_path_complete": runtime_path_complete,
        "runtime_path_complete_evidence": runtime_path_evidence,
        "stress_matrix_complete": stress_matrix_complete,
        "stress_matrix_complete_evidence": stress_matrix_evidence,
        "runtime_gate_case": "C4_PROPOSED",
        "runtime_resolution_minutes": slot_minutes,
        "reporting_mode": str(base.get("mode", "unknown")),
        "network_scope": "synthetic reference feeder; not Objective 1 topology",
        **floating_pv_metadata,
        "stale_artifacts_invalidated": bool(stale_payload),
        "stale_artifact_warning": (
            str(stale_payload.get("reason") or stale_payload.get("warning") or stale_path)
            if stale_payload
            else None
        ),
        "independent_no_fabrication_audit": (
            True if independent_audit_verified else None
        ),
        "independent_no_fabrication_audit_evidence": (
            str(integrity_path) if independent_audit_verified else None
        ),
    }
    # Remove unknown audit assertions rather than coercing them to False/failure.
    return {key: value for key, value in metadata.items() if value is not None}


def main() -> int:
    args = _parser().parse_args()
    repository = args.repository_root.resolve()
    results = repository / "results"
    output = args.output_dir.resolve() if args.output_dir else results / "final"
    docs = args.docs_dir.resolve() if args.docs_dir else repository / "docs"
    frames = collect_frames(repository)
    metadata = build_report_metadata(repository, frames)
    artifacts = generate_publication_package(output, frames, docs_dir=docs, metadata=metadata)
    available = sorted(key for key, frame in frames.items() if not frame.empty)
    unavailable = sorted(key for key, frame in frames.items() if frame.empty)
    print(f"project_status={artifacts.project_status}")
    print(f"available_inputs={','.join(available) if available else 'none'}")
    print(f"unavailable_inputs={','.join(unavailable) if unavailable else 'none'}")
    print(f"final_report={artifacts.final_report}")
    print(f"acceptance_gates={artifacts.acceptance_gates}")
    print(f"result_manifest={artifacts.result_manifest}")
    # An incomplete research package is a valid reporting outcome. The gate CSV
    # carries the non-passing statuses; script failure is reserved for execution
    # errors rather than absent external services.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
