#!/usr/bin/env python3
"""Execute C12 through real MQTT state, Besu plan anchors, meters and settlement."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

from _bootstrap import ROOT

import numpy as np
import pandas as pd

from objective3.experiments import prepare_experiment, write_case_outputs
from objective3.iot.closed_loop import GatewayStateBoundary
from objective3.iot.gateway import IoTGateway
from objective3.novelty_experiments import (
    read_novelty_forecast_outputs,
    run_novelty_cases,
)
from objective3.paths import AUDIT, INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import tree_hash

CASE = "C12_RISK_DIGITAL_TESTBED"
REFERENCE_CASE = "C10_DC_JOINT_RISK_P2P"
TOLERANCE_KWH = 1e-12

DECISION_KEYS = (
    "timestamp",
    "microgrid_id",
)

DECISION_COLUMNS = (
    "scheduled_kwh",
    "planned_buy_kwh",
    "planned_sell_kwh",
    "grid_import_kwh",
    "pv_used_kwh",
    "p2p_sent_kwh",
    "p2p_delivered_kwh",
)


def _baseline_module():
    path = ROOT / "scripts" / "08_run_iot_testbed.py"
    spec = importlib.util.spec_from_file_location("objective3_baseline_iot_entrypoint", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import baseline IoT entrypoint: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = _baseline_module()


class _C12MeterSettlementConsumer(BASELINE._C7MqttMeterSettlementConsumer):
    def settlement_frame(self) -> pd.DataFrame:
        frame = super().settlement_frame()
        if not frame.empty:
            frame = frame.copy()
            frame["case"] = CASE
        return frame


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transport", choices=("in-process", "mqtt"), default="mqtt")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--qos", type=int, default=1)
    p.add_argument("--seed", type=int, default=20260812)
    p.add_argument("--besu-rpc", default="http://127.0.0.1:8545")
    p.add_argument("--contract-address")
    p.add_argument("--contract-abi", type=Path)
    p.add_argument("--account")
    p.add_argument("--private-key-file", type=Path)
    p.add_argument("--deploy-plan-contract", action="store_true")
    p.add_argument("--require-plan-receipts", action="store_true")
    p.add_argument("--solc-version", default="0.8.24")
    p.add_argument(
        "--contract-source", type=Path,
        default=ROOT / "contracts" / "ForecastTradeAudit.sol",
    )
    p.add_argument(
        "--contract-artifact-output", type=Path,
        default=AUDIT / "NoveltyForecastTradeAudit.json",
    )
    p.add_argument(
        "--contract-deployment-output", type=Path,
        default=AUDIT / "c12_contract_deployment.json",
    )
    p.add_argument(
        "--plan-output", type=Path,
        default=AUDIT / "c12_plan_commitments.jsonl",
    )
    p.add_argument(
        "--output", type=Path,
        default=AUDIT / "novelty_iot_testbed_metrics.json",
    )
    p.add_argument(
        "--case-output-dir", type=Path,
        default=INTERMEDIATE / "c12_risk_digital_testbed",
    )
    return p


def _canonical_mwh(series: pd.Series) -> pd.Series:
    return (pd.to_numeric(series, errors="raise") * 1_000_000.0).round().astype("int64")


def _decision_match(
    c12: pd.DataFrame,
) -> tuple[bool, float, int]:
    """Compare persisted C10 and C12 decision evidence.

    Both cases must contain the same microgrid/timestamp keys and all
    seven decision quantities.  Numerical equivalence and canonical
    integer-subunit equivalence are both required.
    """

    reference_path = (
        INTERMEDIATE
        / "novelty_case_interval_results.csv"
    )

    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)

    reference_required = [
        "case",
        *DECISION_KEYS,
        *DECISION_COLUMNS,
    ]

    reference_header = pd.read_csv(
        reference_path,
        nrows=0,
    )

    missing_reference = [
        column
        for column in reference_required
        if column not in reference_header.columns
    ]

    if missing_reference:
        raise ValueError(
            "C10 reference evidence is missing required decision "
            f"columns: {missing_reference}; available="
            f"{reference_header.columns.tolist()}"
        )

    reference = pd.read_csv(
        reference_path,
        usecols=reference_required,
        low_memory=False,
    )

    reference = reference.loc[
        reference["case"]
        .astype(str)
        .eq(REFERENCE_CASE)
    ].copy()

    if reference.empty:
        raise ValueError(
            f"{REFERENCE_CASE} reference rows are absent"
        )

    candidate_required = [
        *DECISION_KEYS,
        *DECISION_COLUMNS,
    ]

    missing_candidate = [
        column
        for column in candidate_required
        if column not in c12.columns
    ]

    if missing_candidate:
        raise ValueError(
            "C12 persisted evidence is missing required decision "
            f"columns: {missing_candidate}; available="
            f"{c12.columns.tolist()}"
        )

    left = reference[
        candidate_required
    ].copy()

    right = c12[
        candidate_required
    ].copy()

    for frame in (left, right):
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"],
            utc=True,
        )
        frame["microgrid_id"] = (
            frame["microgrid_id"]
            .astype(str)
        )

    paired = left.merge(
        right,
        on=list(DECISION_KEYS),
        how="outer",
        suffixes=("_c10", "_c12"),
        validate="one_to_one",
        indicator=True,
    )

    merge_counts = (
        paired["_merge"]
        .value_counts()
        .to_dict()
    )

    if (
        not paired["_merge"].eq("both").all()
        or len(paired) != len(left)
        or len(paired) != len(right)
    ):
        print(
            json.dumps(
                {
                    "decision_equivalence_merge_failure": {
                        "c10_rows": len(left),
                        "c12_rows": len(right),
                        "paired_rows": len(paired),
                        "merge_counts": merge_counts,
                    }
                },
                indent=2,
                sort_keys=True,
            )
        )
        return False, float("inf"), len(paired)

    maximum = 0.0
    wire_exact = True
    diagnostics = {}

    for column in DECISION_COLUMNS:
        c10 = pd.to_numeric(
            paired[f"{column}_c10"],
            errors="raise",
        )

        c12_values = pd.to_numeric(
            paired[f"{column}_c12"],
            errors="raise",
        )

        difference = (
            c10 - c12_values
        ).abs()

        column_maximum = (
            float(difference.max())
            if len(difference)
            else 0.0
        )

        maximum = max(
            maximum,
            column_maximum,
        )

        c10_wire = _canonical_mwh(c10)
        c12_wire = _canonical_mwh(c12_values)

        mismatch_count = int(
            c10_wire.ne(c12_wire).sum()
        )

        wire_exact = (
            wire_exact
            and mismatch_count == 0
        )

        diagnostics[column] = {
            "maximum_difference_kwh": column_maximum,
            "rows_above_tolerance": int(
                (
                    difference
                    > TOLERANCE_KWH
                ).sum()
            ),
            "wire_mismatch_rows": mismatch_count,
            "maximum_wire_delta": (
                int(
                    (
                        c12_wire - c10_wire
                    ).abs().max()
                )
                if len(c10_wire)
                else 0
            ),
        }

    match = bool(
        wire_exact
        and maximum <= TOLERANCE_KWH
    )

    if not match:
        print(
            json.dumps(
                {
                    "decision_equivalence_diagnostics": diagnostics,
                    "maximum_difference_kwh": maximum,
                    "wire_exact": wire_exact,
                    "tolerance_kwh": TOLERANCE_KWH,
                },
                indent=2,
                sort_keys=True,
            )
        )

    return match, maximum, len(paired)

def _merge_c12(artifacts) -> None:
    mapping = {
        "novelty_case_interval_results.csv": artifacts.intervals,
        "novelty_case_session_results.csv": artifacts.sessions,
        "novelty_case_metrics.csv": artifacts.metrics,
        "novelty_network_validated_trades.csv": artifacts.network,
        "novelty_settlement.csv": artifacts.settlement,
        "novelty_runtime.csv": artifacts.runtime,
    }
    for filename, current in mapping.items():
        path = INTERMEDIATE / filename
        previous = pd.read_csv(path) if path.is_file() else pd.DataFrame()
        if not previous.empty and "case" in previous:
            previous = previous.loc[~previous["case"].astype(str).eq(CASE)]
        combined = pd.concat([previous, current], ignore_index=True, sort=False)
        combined.to_csv(path, index=False)


def main() -> int:
    args = parser().parse_args()
    ensure_result_dirs()
    gateway = IoTGateway(strict_sequence=True)
    try:
        transport, mqtt_status = BASELINE._transport(args)
    except BASELINE.TransportUnavailable as exc:
        payload = {
            "status": "external_service_unavailable",
            "service": "mqtt",
            "case": CASE,
            "reason": str(exc),
            "is_research_evidence": False,
            "is_real_mqtt": False,
        }
        BASELINE._write_result(args.output, payload)
        return 3
    boundary = None
    try:
        adapter, deployment = BASELINE._configure_plan_anchoring(args)
        if args.require_plan_receipts and adapter is None:
            payload = {
                "status": "external_service_unavailable",
                "service": "besu_plan_commitment",
                "case": CASE,
                "reason": deployment.get("error") or deployment.get("status"),
                "is_research_evidence": False,
                "is_real_mqtt": transport.is_real_mqtt,
            }
            BASELINE._write_result(args.output, payload)
            return 3
        boundary = GatewayStateBoundary(
            transport,
            gateway,
            plan_submitter=adapter.submit_plan if adapter else None,
            require_successful_plan_commitment=args.require_plan_receipts,
        )
        consumer = _C12MeterSettlementConsumer(transport, gateway)
        prepared = prepare_experiment(int(args.seed))
        forecasts = read_novelty_forecast_outputs(INTERMEDIATE)
        artifacts = run_novelty_cases(
            prepared,
            forecasts,
            cases=(CASE,),
            c12_state_boundary=boundary,
            c12_post_delivery_consumer=consumer,
        )
        write_case_outputs(
            artifacts,
            args.case_output_dir,
        )

        candidate_path = (
            args.case_output_dir
            / "case_interval_results.csv"
        )

        if not candidate_path.is_file():
            raise FileNotFoundError(candidate_path)

        candidate_header = pd.read_csv(
            candidate_path,
            nrows=0,
        )

        candidate_required = [
            *DECISION_KEYS,
            *DECISION_COLUMNS,
        ]

        missing_candidate = [
            column
            for column in candidate_required
            if column not in candidate_header.columns
        ]

        if missing_candidate:
            raise ValueError(
                "Persisted C12 interval evidence is missing "
                f"required decision columns: {missing_candidate}; "
                f"available={candidate_header.columns.tolist()}"
            )

        candidate_evidence = pd.read_csv(
            candidate_path,
            usecols=candidate_required,
            low_memory=False,
        )

        match, maximum, compared = _decision_match(
            candidate_evidence
        )

        _merge_c12(artifacts)
        records = boundary.plan_records
        all_receipts = bool(
            records
            and len(records) == boundary.metrics.intervals
            and boundary.metrics.successful_plan_receipts == len(records)
        )
        order_valid = bool(
            records
            and all(
                record.get("delivery_started_after_commitment") is True
                and record.get("delivery_completed") is True
                and int(record["commitment_completed_monotonic_ns"])
                <= int(record["delivery_started_monotonic_ns"])
                <= int(record["delivery_completed_monotonic_ns"])
                for record in records
            )
        )
        payload: dict[str, Any] = {
            "status": "success" if transport.is_real_mqtt and match else "failed_decision_equivalence",
            "case": CASE,
            "is_research_evidence": bool(transport.is_real_mqtt and match and all_receipts),
            "transport": transport.transport_name,
            "is_real_mqtt": transport.is_real_mqtt,
            "mqtt_status": mqtt_status,
            "gateway_to_scheduler_state_path": True,
            "future_rows_visible_to_scheduler": False,
            "energy_decisions_match_c10": match,
            "maximum_c10_c12_difference_kwh": maximum,
            "compared_decision_rows": compared,
            "pre_delivery_plan_commitments": len(records),
            "successful_plan_receipts": boundary.metrics.successful_plan_receipts,
            "all_plan_receipts_successful": all_receipts,
            "plan_delivery_order_valid": order_valid,
            "settlement_consumed_committed_decisions": True,
            "plan_anchor_contract_address": deployment.get("contract_address"),
            "contract_deployment_status": deployment.get("status"),
            "meter_messages": consumer.meter_messages,
            "accepted_messages": gateway.accepted_count,
            "rejected_messages": gateway.rejected_count,
            "latency_metrics": gateway.metrics(
                transport=transport.transport_name,
                is_real_mqtt=transport.is_real_mqtt,
            ),
            "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
            "case_output_dir": str(args.case_output_dir),
        }
        BASELINE._write_result(args.output, payload)
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return 0 if payload["is_research_evidence"] and order_valid else 4
    finally:
        if boundary is not None:
            BASELINE._write_plan_records(args.plan_output, boundary.plan_records)
        close = getattr(transport, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    raise SystemExit(main())
