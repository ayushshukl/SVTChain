#!/usr/bin/env python3
"""Run the Objective 3 pipeline with guarded cleanup and explicit pending stages."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Callable

from _bootstrap import ROOT  # noqa: F401

from objective3.blockchain.ipfs import is_valid_cid
from objective3.config import load_config
from objective3.paths import AUDIT, FINAL, RESULTS, ensure_result_dirs
from objective3.reproducibility import sha256_file


CommandFactory = Callable[[], list[str]]
GENERATED_RESULTS_SUBTREES = ("intermediate", "final", "figures", "tables", "audit")
EXPECTED_ACCEPTANCE_GATE_IDS = frozenset(range(1, 27))
ACCEPTANCE_GATE_STATUSES = frozenset(
    {"PASS", "FAIL", "NOT_EVALUATED", "PENDING_EXTERNAL", "MANUAL_REVIEW"}
)


@dataclass(frozen=True)
class Stage:
    key: str
    script: str | None
    command: CommandFactory
    dependencies: tuple[str, ...] = ()
    external: bool = False
    run_when_external_skipped: bool = False


@dataclass(frozen=True)
class IndependentAuditSource:
    path: Path
    sha256: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parser() -> argparse.ArgumentParser:
    base = load_config("base")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="remove only generated results/{intermediate,final,figures,tables,audit} before running",
    )
    parser.add_argument("--force", action="store_true", help="bypass caches in stages that support it")
    parser.add_argument(
        "--skip-external",
        action="store_true",
        help=(
            "skip real MQTT/IPFS/Besu calls while still running Stage 10's "
            "local canonical replay and Merkle verification"
        ),
    )
    parser.add_argument("--mqtt-host", default="127.0.0.1")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--ipfs-url", default="http://127.0.0.1:5001")
    parser.add_argument("--besu-rpc", default="http://127.0.0.1:8545")
    parser.add_argument(
        "--besu-private-key-file",
        type=Path,
        default=ROOT / "docker" / "besu" / "keys" / "transaction.key",
        help="isolated test-network signing key; never use production credentials",
    )
    parser.add_argument(
        "--independent-audit",
        type=Path,
        help=(
            "externally produced independent-integrity-audit JSON to copy into the canonical "
            "results/audit location; with --clean-output the source must be outside every "
            "generated results subtree"
        ),
    )
    parser.add_argument("--stress-days", type=int, default=2)
    parser.add_argument(
        "--stress-seeds",
        default=",".join(str(seed) for seed in base["scenario_seeds"]),
    )
    parser.add_argument("--stress-max-scenarios", type=int)
    return parser


def _guarded_clean() -> None:
    root = ROOT.resolve()
    expected_markers = (root / "AGENTS.md", root / "configs" / "base.yaml", root / "src" / "objective3")
    if Path(__file__).resolve().parent != root / "scripts" or any(not marker.exists() for marker in expected_markers):
        raise RuntimeError(f"Refusing cleanup because repository-root verification failed: {root}")
    results = (root / "results").resolve()
    for name in GENERATED_RESULTS_SUBTREES:
        target = (results / name).resolve()
        if target.parent != results or target.name != name:
            raise RuntimeError(f"Refusing cleanup of unresolved target: {target}")
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            raise RuntimeError(f"Expected generated-results directory but found non-directory: {target}")
    ensure_result_dirs()


def _validate_independent_audit_source(
    source: Path | None,
    *,
    clean_output: bool,
) -> IndependentAuditSource | None:
    """Validate an external audit before cleanup can remove its source."""

    if source is None:
        return None
    try:
        resolved = source.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"independent audit source does not exist or cannot be resolved: {source}") from exc
    if not resolved.is_file():
        raise ValueError(f"independent audit source is not a file: {resolved}")
    if clean_output:
        generated_roots = tuple(
            (RESULTS / name).resolve() for name in GENERATED_RESULTS_SUBTREES
        )
        if any(resolved == root or resolved.is_relative_to(root) for root in generated_roots):
            raise ValueError(
                "--independent-audit must be outside generated results subtrees when "
                "--clean-output is used"
            )
    return IndependentAuditSource(resolved, sha256_file(resolved))


def _install_independent_audit(source: IndependentAuditSource | None) -> dict[str, object]:
    """Copy an externally supplied audit without claiming that its content passed Gate 26."""

    if source is None:
        return {
            "requested": False,
            "status": "not_requested",
            "content_validation": "not_evaluated",
        }
    destination = (AUDIT / "independent_integrity_audit.json").resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    same_file = source.path == destination
    if not same_file:
        shutil.copy2(source.path, destination)
    destination_hash = sha256_file(destination)
    if destination_hash != source.sha256:
        raise RuntimeError(
            "independent audit copy failed exact SHA-256 verification: "
            f"source={source.sha256} destination={destination_hash}"
        )
    return {
        "requested": True,
        "status": "already_at_canonical_path" if same_file else "copied_to_canonical_path",
        "source_path": str(source.path),
        "source_sha256": source.sha256,
        "destination_path": str(destination),
        "destination_sha256": destination_hash,
        "exact_copy_verified": True,
        "content_validation": "deferred_to_stage13_schema_fingerprint_and_source_hash_checks",
    }


def _research_completion_unavailable(reason: str, path: Path) -> dict[str, object]:
    return {
        "research_project_status": "NOT_EVALUATED",
        "research_completion_reason": reason,
        "acceptance_gates_path": str(path.resolve()),
        "acceptance_gates_sha256": None,
        "mandatory_gate_count": len(EXPECTED_ACCEPTANCE_GATE_IDS),
        "passing_mandatory_gate_count": 0,
        "nonpassing_mandatory_gates": None,
    }


def _research_completion_assessment(path: Path) -> dict[str, object]:
    """Summarize all mandatory report gates separately from process execution status."""

    if not path.is_file():
        return _research_completion_unavailable(
            "current Stage 13 did not produce ACCEPTANCE_GATES.csv",
            path,
        )
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"gate_id", "status"}.issubset(reader.fieldnames):
                return _research_completion_unavailable(
                    "ACCEPTANCE_GATES.csv lacks gate_id/status columns",
                    path,
                )
            raw_rows = list(reader)
    except (OSError, csv.Error, UnicodeError) as exc:
        return _research_completion_unavailable(
            f"ACCEPTANCE_GATES.csv could not be parsed: {type(exc).__name__}: {exc}",
            path,
        )

    rows_by_id: dict[int, dict[str, str]] = {}
    try:
        for row in raw_rows:
            gate_id = int(str(row.get("gate_id", "")).strip())
            status = str(row.get("status", "")).strip()
            if gate_id in rows_by_id:
                raise ValueError(f"duplicate gate_id={gate_id}")
            if status not in ACCEPTANCE_GATE_STATUSES:
                raise ValueError(f"gate_id={gate_id} has invalid status={status!r}")
            rows_by_id[gate_id] = row
    except (TypeError, ValueError) as exc:
        return _research_completion_unavailable(
            f"ACCEPTANCE_GATES.csv is structurally invalid: {exc}",
            path,
        )

    observed_ids = set(rows_by_id)
    missing_ids = sorted(EXPECTED_ACCEPTANCE_GATE_IDS - observed_ids)
    unexpected_ids = sorted(observed_ids - EXPECTED_ACCEPTANCE_GATE_IDS)
    nonpassing: list[dict[str, object]] = []
    passing = 0
    for gate_id in sorted(EXPECTED_ACCEPTANCE_GATE_IDS):
        row = rows_by_id.get(gate_id)
        if row is None:
            nonpassing.append(
                {"gate_id": gate_id, "gate": None, "status": "NOT_EVALUATED"}
            )
            continue
        status = str(row["status"]).strip()
        if status == "PASS":
            passing += 1
        else:
            nonpassing.append(
                {
                    "gate_id": gate_id,
                    "gate": str(row.get("gate", "")).strip() or None,
                    "status": status,
                }
            )

    complete = not missing_ids and not unexpected_ids and not nonpassing
    if complete:
        reason = "all mandatory acceptance gates passed"
    else:
        details = [f"nonpassing={len(nonpassing)}"]
        if missing_ids:
            details.append(f"missing_gate_ids={missing_ids}")
        if unexpected_ids:
            details.append(f"unexpected_gate_ids={unexpected_ids}")
        reason = "; ".join(details)
    return {
        "research_project_status": "COMPLETE" if complete else "INCOMPLETE",
        "research_completion_reason": reason,
        "acceptance_gates_path": str(path.resolve()),
        "acceptance_gates_sha256": sha256_file(path),
        "mandatory_gate_count": len(EXPECTED_ACCEPTANCE_GATE_IDS),
        "passing_mandatory_gate_count": passing,
        "nonpassing_mandatory_gates": nonpassing,
    }


def _python_script(name: str, *arguments: str) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / name), *arguments]


def _stages(args: argparse.Namespace) -> list[Stage]:
    base = load_config("base")
    force = ["--force"] if args.force else []

    def blockchain_command() -> list[str]:
        if args.skip_external:
            # Stage 10 also owns locally applicable canonical-evidence, Merkle,
            # and deterministic-replay work.  Skipping network services must not
            # skip those checks or manufacture IPFS/Besu evidence.
            return _python_script("10_run_blockchain.py", "--skip-ipfs")
        command = _python_script(
            "10_run_blockchain.py",
            "--ipfs-url", args.ipfs_url,
            "--besu-rpc", args.besu_rpc,
            "--private-key-file", str(args.besu_private_key_file),
        )
        deployment_path = AUDIT / "c7_contract_deployment.json"
        deployment_payload: dict[str, object] = {}
        if deployment_path.is_file():
            try:
                deployment_payload = json.loads(deployment_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                deployment_payload = {}
        shared_address = deployment_payload.get("contract_address")
        shared_artifact = AUDIT / "ForecastTradeAudit.json"
        if (
            deployment_payload.get("status") == "success"
            and isinstance(shared_address, str)
            and shared_address
            and shared_artifact.is_file()
        ):
            command.extend(
                [
                    "--contract-address", shared_address,
                    "--contract-abi", str(shared_artifact),
                ]
            )
        else:
            command.extend(["--compile-contract", "--deploy"])
        iot_metrics = AUDIT / "iot_testbed_metrics.json"
        if iot_metrics.is_file():
            try:
                iot_payload = json.loads(iot_metrics.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                iot_payload = {}
            if (
                iot_payload.get("status") == "success"
                and iot_payload.get("is_real_mqtt") is True
                and iot_payload.get("gateway_to_scheduler_state_path") is True
                and iot_payload.get("energy_decisions_match_c4") is True
            ):
                command.extend(
                    [
                        "--results-dir",
                        str(RESULTS / "intermediate" / "c7_digital_testbed"),
                        "--case",
                        "C7_FULL_DIGITAL_TESTBED",
                        "--forecast-path",
                        str(RESULTS / "intermediate" / "rolling_origin_forecasts.csv"),
                    ]
                )
        return command

    stress_arguments = [
        "--days", str(args.stress_days),
        "--seeds", args.stress_seeds,
        *force,
    ]
    if args.stress_max_scenarios is not None:
        stress_arguments.extend(["--max-scenarios", str(args.stress_max_scenarios)])
    return [
        Stage("00_environment", "00_environment_report.py", lambda: _python_script("00_environment_report.py")),
        Stage("00_audit", "00_audit_repository.py", lambda: _python_script("00_audit_repository.py")),
        Stage("01_prepare", "01_prepare_datasets.py", lambda: _python_script("01_prepare_datasets.py"), ("00_audit",)),
        Stage("02_validate", "02_validate_datasets.py", lambda: _python_script("02_validate_datasets.py"), ("01_prepare",)),
        Stage("03_forecast", "03_train_forecasters.py", lambda: _python_script("03_train_forecasters.py", *force), ("02_validate",)),
        Stage("04_forecast_eval", "04_evaluate_forecasting.py", lambda: _python_script("04_evaluate_forecasting.py", *force), ("03_forecast",)),
        Stage("05_baselines", "05_run_baselines.py", lambda: _python_script("05_run_baselines.py", *force), ("02_validate",)),
        Stage("06_scheduler", "06_run_scheduler.py", lambda: _python_script("06_run_scheduler.py", *force), ("03_forecast", "05_baselines")),
        Stage(
            "07_network",
            "07_run_network_validation.py",
            lambda: _python_script(
                "07_run_network_validation.py",
                "--interval-minutes", str(base["slot_minutes"]),
            ),
            ("06_scheduler",),
        ),
        Stage(
            "08_iot_mqtt",
            "08_run_iot_testbed.py",
            lambda: _python_script(
                "08_run_iot_testbed.py",
                "--mode", "closed-loop",
                "--transport", "mqtt",
                "--host", args.mqtt_host,
                "--port", str(args.mqtt_port),
                "--besu-rpc", args.besu_rpc,
                "--deploy-plan-contract",
                "--require-plan-receipts",
                "--private-key-file", str(args.besu_private_key_file),
            ),
            ("06_scheduler",),
            external=True,
        ),
        Stage("09_settlement", "09_run_settlement.py", lambda: _python_script("09_run_settlement.py"), ("07_network",)),
        Stage(
            "10_blockchain",
            "10_run_blockchain.py",
            blockchain_command,
            ("09_settlement",),
            external=True,
            run_when_external_skipped=True,
        ),
        Stage("11_stress", "11_run_stress_tests.py", lambda: _python_script("11_run_stress_tests.py", *stress_arguments), ("03_forecast",)),
        Stage("12_statistics", "12_run_statistics.py", lambda: _python_script("12_run_statistics.py", *force), ("06_scheduler", "11_stress")),
        Stage("tests", None, lambda: [sys.executable, "-m", "pytest", "-q"]),
        Stage("13_report", "13_generate_final_results.py", lambda: _python_script("13_generate_final_results.py")),
    ]


def _read_external_metrics(path: Path) -> tuple[dict[str, object] | None, str | None]:
    if not path.is_file():
        return None, f"external-stage metrics file was not generated: {path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"external-stage metrics are unreadable or invalid JSON: {exc}"
    if not isinstance(payload, dict):
        return None, "external-stage metrics must encode a JSON object"
    return payload, None


def _valid_besu_batch(batch: object) -> bool:
    if not isinstance(batch, dict):
        return False
    transaction_hash = str(batch.get("transaction_hash", ""))
    try:
        gas_used = int(batch["gas_used"])
        latency_ms = float(batch["besu_latency_ms"])
        block_number = int(batch["block_number"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return bool(
        str(batch.get("besu_status", "")).lower() == "success"
        and re.fullmatch(r"0x[0-9a-fA-F]{64}", transaction_hash)
        and gas_used > 0
        and math.isfinite(latency_ms)
        and latency_ms >= 0
        and block_number >= 0
    )


def _blockchain_external_successes(payload: dict[str, object]) -> tuple[bool, bool]:
    batches = payload.get("batches")
    if not isinstance(batches, list) or not batches:
        return False, False
    real_cids = all(
        isinstance(batch, dict)
        and batch.get("ipfs_status") == "success"
        and is_valid_cid(batch.get("ipfs_cid"))
        for batch in batches
    )
    try:
        successful_transactions = int(payload.get("successful_besu_transactions", 0))
    except (TypeError, ValueError, OverflowError):
        successful_transactions = -1
    receipts = bool(
        successful_transactions == len(batches)
        and all(_valid_besu_batch(batch) for batch in batches)
    )
    return real_cids, receipts


def _external_evidence_assessment(stage_key: str, exit_code: int) -> tuple[str, str]:
    """Classify external-stage outcomes without hiding internal failures.

    ``PENDING_EXTERNAL`` is reserved for an explicit service-unavailable record
    or for a successful local Stage 10 run that lacks genuine IPFS/Besu evidence.
    Missing, malformed, or internally inconsistent evidence is a hard failure.
    """

    if stage_key == "08_iot_mqtt":
        path = AUDIT / "iot_testbed_metrics.json"
        payload, error = _read_external_metrics(path)
        if payload is None:
            return "FAILED", error or "MQTT metrics are unavailable"
        if payload.get("status") == "external_service_unavailable":
            if exit_code != 3:
                return (
                    "FAILED",
                    "MQTT/C7 metrics report external-service unavailability, but the current "
                    f"process exit code is {exit_code}; expected 3",
                )
            reason = str(payload.get("reason") or payload.get("service") or "MQTT service unavailable")
            return "PENDING_EXTERNAL", reason
        if exit_code != 0:
            reason = str(payload.get("reason") or payload.get("status") or f"exit code {exit_code}")
            return "FAILED", f"MQTT/C7 stage failed internally or produced invalid evidence: {reason}"
        complete = payload.get("status") == "success" and payload.get("is_real_mqtt") is True
        complete = bool(
            complete
            and payload.get("case") == "C7_FULL_DIGITAL_TESTBED"
            and payload.get("gateway_to_scheduler_state_path") is True
            and payload.get("future_rows_visible_to_scheduler") is False
            and payload.get("energy_decisions_match_c4") is True
            and payload.get("all_plan_receipts_successful") is True
            and int(payload.get("pre_delivery_plan_commitments", 0)) > 0
            and payload.get("market_network_decision_committed_before_delivery") is True
            and payload.get("plan_delivery_order_valid") is True
            and payload.get("settlement_consumed_committed_decisions") is True
            and payload.get("causal_execution_order")
            == "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
        )
        if complete:
            return "SUCCESS", "real MQTT C7 closed loop completed with verified plan/delivery ordering"
        reason = str(payload.get("reason") or payload.get("mqtt_status") or payload.get("status"))
        return "FAILED", f"MQTT/C7 process exited successfully but integrity evidence is incomplete: {reason}"
    if stage_key == "10_blockchain":
        path = AUDIT / "blockchain_metrics.json"
        payload, error = _read_external_metrics(path)
        if payload is None:
            return "FAILED", error or "blockchain metrics are unavailable"
        explicit_unavailable = payload.get("status") == "external_service_unavailable"
        if explicit_unavailable and exit_code != 3:
            return (
                "FAILED",
                "blockchain metrics report external-service unavailability, but the current "
                f"process exit code is {exit_code}; expected 3",
            )
        if exit_code != 0 and not explicit_unavailable:
            reason = str(payload.get("reason") or payload.get("status") or f"exit code {exit_code}")
            return "FAILED", f"blockchain stage failed internally or rejected its evidence: {reason}"

        batches = payload.get("batches")
        c7_plan_replay_complete = bool(
            payload.get("case") != "C7_FULL_DIGITAL_TESTBED"
            or payload.get("pre_delivery_plan_replay_verified") is True
        )
        local_complete = bool(
            payload.get("status") in {"success_local_merkle", "external_service_unavailable"}
            and payload.get("is_research_evidence") is True
            and payload.get("audit_replay_verified") is True
            and c7_plan_replay_complete
            and isinstance(payload.get("record_count"), int)
            and int(payload["record_count"]) > 0
            and isinstance(batches, list)
            and batches
            and all(isinstance(batch, dict) and batch.get("proofs_verified") is True for batch in batches)
        )
        if not local_complete:
            if not c7_plan_replay_complete:
                return "FAILED", "C7 pre-delivery plan replay did not verify"
            return "FAILED", "local canonical evidence, Merkle proofs, or deterministic replay did not verify"
        if explicit_unavailable:
            reason = str(
                payload.get("reason")
                or payload.get("service")
                or "external IPFS/Besu service unavailable"
            )
            return "PENDING_EXTERNAL", reason

        real_cids, receipts = _blockchain_external_successes(payload)
        if real_cids and receipts:
            return "SUCCESS", "local replay/Merkle evidence and all real IPFS/Besu receipts verified"
        return (
            "PENDING_EXTERNAL",
            "local canonical replay and Merkle proofs verified; genuine IPFS CID and/or Besu receipt evidence is pending",
        )
    return "FAILED", f"unknown external stage: {stage_key}"


def _skip_external_stage(stage: Stage, skip_external: bool) -> bool:
    return bool(stage.external and skip_external and not stage.run_when_external_skipped)


def _test_environment(
    base_environment: dict[str, str], statuses: dict[str, str]
) -> dict[str, str]:
    """Enable live integration tests only after their pipeline probes succeeded."""

    environment = base_environment.copy()
    blockchain_status = statuses.get("10_blockchain")
    ipfs_succeeded = besu_succeeded = blockchain_status == "SUCCESS"
    if blockchain_status == "PENDING_EXTERNAL":
        payload, _ = _read_external_metrics(AUDIT / "blockchain_metrics.json")
        if payload is not None:
            ipfs_succeeded, besu_succeeded = _blockchain_external_successes(payload)
    flags = {
        "OBJECTIVE3_TEST_MQTT": statuses.get("08_iot_mqtt") == "SUCCESS",
        "OBJECTIVE3_TEST_IPFS": ipfs_succeeded,
        "OBJECTIVE3_TEST_BESU": besu_succeeded,
    }
    for name, enabled in flags.items():
        if enabled:
            environment[name] = "1"
        else:
            environment.pop(name, None)
    return environment


def _write_status(payload: dict[str, object]) -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    (FINAL / "pipeline_status.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _write_test_evidence(completed: subprocess.CompletedProcess[str], command: list[str]) -> None:
    """Persist machine-readable test status for the reporting acceptance gates."""

    output = "\n".join(part for part in (completed.stdout, completed.stderr) if part).strip()
    summary_line = next(
        (
            line.strip()
            for line in reversed(output.splitlines())
            if " passed" in line or " failed" in line or " error" in line
        ),
        None,
    )
    payload = {
        "schema_version": "objective3.test-results.v1",
        "command": command,
        "exit_code": completed.returncode,
        "all_tests_passed": completed.returncode == 0,
        "summary": summary_line,
        "finished_at_utc": _utc_now(),
    }
    path = AUDIT / "test_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    try:
        independent_audit_source = _validate_independent_audit_source(
            args.independent_audit,
            clean_output=bool(args.clean_output),
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.clean_output:
        _guarded_clean()
    else:
        ensure_result_dirs()
    independent_audit_import = _install_independent_audit(independent_audit_source)
    log_dir = AUDIT / "pipeline_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    base = load_config("base")
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(base["project_seed"])
    payload: dict[str, object] = {
        "schema_version": "objective3.pipeline-status.v1",
        "repository_root": str(ROOT.resolve()),
        "started_at_utc": _utc_now(),
        "clean_output": bool(args.clean_output),
        "external_policy": "attempt_real_services" if not args.skip_external else "explicitly_skipped",
        "independent_audit_import": independent_audit_import,
        "stages": [],
    }
    statuses: dict[str, str] = {}

    for stage in _stages(args):
        record: dict[str, object] = {
            "stage": stage.key,
            "external": stage.external,
            "started_at_utc": _utc_now(),
        }
        failed_dependencies = [
            dependency for dependency in stage.dependencies if statuses.get(dependency) != "SUCCESS"
        ]
        if _skip_external_stage(stage, args.skip_external):
            record.update(
                status="PENDING_EXTERNAL",
                reason="external stage explicitly skipped by --skip-external",
                finished_at_utc=_utc_now(),
            )
            statuses[stage.key] = "PENDING_EXTERNAL"
            payload["stages"].append(record)
            _write_status(payload)
            print(f"[{stage.key}] PENDING_EXTERNAL (explicitly skipped)")
            continue
        if failed_dependencies:
            record.update(
                status="SKIPPED_FAILED_DEPENDENCY",
                reason=f"required successful stages: {failed_dependencies}",
                finished_at_utc=_utc_now(),
            )
            statuses[stage.key] = "SKIPPED_FAILED_DEPENDENCY"
            payload["stages"].append(record)
            _write_status(payload)
            print(f"[{stage.key}] SKIPPED_FAILED_DEPENDENCY {failed_dependencies}")
            continue
        if stage.script is not None and not (ROOT / "scripts" / stage.script).is_file():
            record.update(
                status="FAILED_MISSING_SCRIPT",
                reason=f"missing scripts/{stage.script}",
                finished_at_utc=_utc_now(),
            )
            statuses[stage.key] = "FAILED_MISSING_SCRIPT"
            payload["stages"].append(record)
            _write_status(payload)
            print(f"[{stage.key}] FAILED_MISSING_SCRIPT scripts/{stage.script}")
            continue

        command = stage.command()
        record["command"] = command
        print(f"[{stage.key}] RUN {' '.join(command)}")
        stage_environment = (
            _test_environment(environment, statuses)
            if stage.key == "tests"
            else environment
        )
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=stage_environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if stage.key == "tests":
            _write_test_evidence(completed, command)
        log_path = log_dir / f"{stage.key}.log"
        log_path.write_text(
            f"COMMAND: {command!r}\nEXIT_CODE: {completed.returncode}\n\nSTDOUT\n{completed.stdout}\n\nSTDERR\n{completed.stderr}",
            encoding="utf-8",
        )
        record.update(
            exit_code=completed.returncode,
            log=str(log_path.relative_to(ROOT)),
            finished_at_utc=_utc_now(),
        )
        if stage.external:
            try:
                status, reason = _external_evidence_assessment(stage.key, completed.returncode)
            except (OSError, ValueError, TypeError) as exc:
                status, reason = "FAILED", f"could not validate external-stage evidence: {exc}"
            if completed.returncode != 0 and status == "FAILED":
                detail = (completed.stderr or completed.stdout or "external stage failed").strip().splitlines()
                if detail:
                    reason = f"{reason}; process: {detail[-1]}"
            record.update(status=status, reason=reason)
        else:
            record["status"] = "SUCCESS" if completed.returncode == 0 else "FAILED"
            if completed.returncode != 0:
                record["reason"] = (completed.stderr or completed.stdout or "stage failed").strip().splitlines()[-1]
        statuses[stage.key] = str(record["status"])
        payload["stages"].append(record)
        _write_status(payload)
        tail = (completed.stdout or completed.stderr).strip().splitlines()
        print(f"[{stage.key}] {record['status']}" + (f" :: {tail[-1]}" if tail else ""))

    hard_failures = [
        key for key, status in statuses.items()
        if status in {"FAILED", "FAILED_MISSING_SCRIPT", "SKIPPED_FAILED_DEPENDENCY"}
    ]
    pending_external = [key for key, status in statuses.items() if status == "PENDING_EXTERNAL"]
    gates_path = FINAL / "ACCEPTANCE_GATES.csv"
    research_completion = (
        _research_completion_assessment(gates_path)
        if statuses.get("13_report") == "SUCCESS"
        else _research_completion_unavailable(
            "current Stage 13 did not succeed; prior gate artifacts are not accepted",
            gates_path,
        )
    )
    pipeline_status = "FAILED" if hard_failures else (
        "COMPLETED_WITH_EXTERNAL_PENDING" if pending_external else "SUCCESS"
    )
    payload.update(
        finished_at_utc=_utc_now(),
        pipeline_status=pipeline_status,
        hard_failures=hard_failures,
        pending_external=pending_external,
        **research_completion,
    )
    _write_status(payload)
    print(f"pipeline_status={pipeline_status}")
    print(f"research_project_status={research_completion['research_project_status']}")
    nonpassing = research_completion["nonpassing_mandatory_gates"]
    if isinstance(nonpassing, list) and nonpassing:
        print(
            "nonpassing_mandatory_gates="
            + ",".join(
                f"{row['gate_id']}:{row['status']}" for row in nonpassing
            )
        )
    if pending_external:
        print(f"pending_external={','.join(pending_external)}")
    return 1 if hard_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
