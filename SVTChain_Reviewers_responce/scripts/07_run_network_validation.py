#!/usr/bin/env python
"""Validate proposed interval trades on the named synthetic reference feeder."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from objective3.network import ReferenceRadialNetwork, screen_trades  # noqa: E402


GROUP_COLUMNS = ("timestamp", "scenario_id", "seed", "case")
PHYSICAL_STATE_COLUMNS = (
    "base_active_kw_json",
    "base_reactive_kvar_json",
    "pv_available_kw_json",
    "scheduled_ev_kw_json",
    "local_pv_used_kw_json",
    "pretrade_grid_import_kw_json",
    "buyer_demand_in_base",
    "ev_power_factor_lagging",
    "pv_power_factor",
    "operating_state_model",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run balanced AC screening and monotone proportional back-off. "
            "Outputs are explicitly reference-network results, not Objective 1 results."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate" / "proposed_trades.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate" / "network_validated_trades.csv",
    )
    parser.add_argument(
        "--state-input",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate" / "proposed_network_states.csv",
        help=(
            "Companion full interval-state artifact from stage 06. It retains "
            "zero-trade intervals and prevents base violations from being skipped."
        ),
    )
    parser.add_argument("--config", type=Path, default=REPOSITORY_ROOT / "configs" / "network.yaml")
    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=None,
        help="required only when state evidence lacks interval_hours",
    )
    return parser


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"proposed-trade input does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"timestamp", "scenario_id", "case", "seller_id", "buyer_id"}
    if rows:
        missing = required - set(rows[0])
        if missing:
            raise ValueError(f"trade input is missing columns: {sorted(missing)}")
        if "proposed_kwh" not in rows[0] and "scheduled_kwh" not in rows[0]:
            raise ValueError("trade input requires proposed_kwh or scheduled_kwh")
        if "network_record_type" in rows[0]:
            rows = [row for row in rows if row.get("network_record_type") == "trade"]
    return rows


def _read_state_rows(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    if not path.exists():
        raise FileNotFoundError(f"full interval-state input does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []
    required = {"timestamp", "scenario_id", "case", "base_active_kw_json", "base_reactive_kvar_json"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"interval-state input is missing columns: {sorted(missing)}")
    if "network_record_type" in rows[0]:
        unexpected = {
            row.get("network_record_type", "")
            for row in rows
            if row.get("network_record_type", "") != "interval_state"
        }
        if unexpected:
            raise ValueError(
                "state input may contain only interval_state records; "
                f"found {sorted(unexpected)}"
            )
    return rows


def _json_mapping(row: dict[str, str], key: str) -> dict[str, float] | None:
    value = row.get(key, "").strip()
    if not value:
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError(f"{key} must encode a JSON object")
    return {str(name): float(amount) for name, amount in parsed.items()}


def _boolean(row: dict[str, str], key: str, default: bool = False) -> bool:
    value = row.get(key, "").strip().casefold()
    if not value:
        return default
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    raise ValueError(f"{key} must be a boolean value")


def run(
    input_path: Path,
    output_path: Path,
    config_path: Path,
    interval_minutes: float | None,
    state_input_path: Path | None = None,
) -> int:
    if interval_minutes is not None and interval_minutes <= 0:
        raise ValueError("interval-minutes must be positive")
    rows = _read_rows(input_path)
    state_rows = _read_state_rows(state_input_path)
    network = ReferenceRadialNetwork(config_path)
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(column, "") for column in GROUP_COLUMNS)].append(row)

    state_by_group: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in state_rows:
        key = tuple(row.get(column, "") for column in GROUP_COLUMNS)
        if key in state_by_group:
            raise ValueError(f"duplicate full interval state for group {key}")
        state_by_group[key] = row

    output_rows: list[dict[str, Any]] = []
    for group_key in sorted(set(grouped).union(state_by_group)):
        group = grouped.get(group_key, [])
        state_evidence = state_by_group.get(group_key)
        evidence = state_evidence or group[0]
        if state_evidence is not None:
            for row in group:
                for column in PHYSICAL_STATE_COLUMNS:
                    trade_value = row.get(column, "").strip()
                    state_value = state_evidence.get(column, "").strip()
                    if trade_value and state_value and trade_value != state_value:
                        raise ValueError(
                            f"trade/state physical evidence mismatch for {group_key}: {column}"
                        )
        raw_hours = evidence.get("interval_hours")
        if raw_hours not in (None, ""):
            hours = float(raw_hours)
        elif interval_minutes is not None:
            hours = interval_minutes / 60.0
        else:
            raise ValueError(
                f"interval_hours is missing for {group_key}; provide --interval-minutes explicitly"
            )
        trades = []
        for sequence, row in enumerate(group, start=1):
            group_identity = dict(zip(GROUP_COLUMNS, group_key))
            trades.append(
                {
                    "trade_id": row.get("trade_id") or f"{group_identity['scenario_id']}:{group_identity['timestamp']}:T{sequence:04d}",
                    "seller_id": row["seller_id"],
                    "buyer_id": row["buyer_id"],
                    "proposed_kwh": row.get("proposed_kwh") or row.get("scheduled_kwh"),
                    "seller_bus": row.get("seller_bus") or None,
                    "buyer_bus": row.get("buyer_bus") or None,
                }
            )
        screening = screen_trades(
            network,
            trades,
            interval_hours=hours,
            base_active_kw=_json_mapping(evidence, "base_active_kw_json"),
            base_reactive_kvar=_json_mapping(evidence, "base_reactive_kvar_json"),
            buyer_demand_in_base=_boolean(evidence, "buyer_demand_in_base"),
            ev_power_factor_lagging=float(evidence.get("ev_power_factor_lagging") or 0.95),
        )
        common_evidence = {
            "network_record_type": "trade",
            **{column: evidence.get(column, "") for column in PHYSICAL_STATE_COLUMNS},
            "base_network_feasible": screening.base_network_feasible,
            "base_converged": screening.base_result.converged,
            "base_min_voltage_pu": screening.base_min_voltage_pu,
            "base_max_voltage_pu": screening.base_max_voltage_pu,
            "base_max_current_a": screening.base_max_current_a,
            "base_voltage_violations": screening.base_voltage_violations,
            "base_current_violations": screening.base_current_violations,
            "pre_converged": screening.pre_result.converged,
            "pre_max_voltage_pu": screening.pre_max_voltage_pu,
            "post_converged": screening.post_result.converged,
            "post_max_voltage_pu": screening.post_max_voltage_pu,
            "network_interval_feasible": screening.feasible,
            "network_screening_executed": True,
            "base_total_i2r_loss_kwh": "",
            "full_state_total_i2r_loss_kwh": "",
            "base_power_balance_residual_kwh": "",
            "post_power_balance_residual_kwh": "",
            "buyer_demand_in_base": screening.buyer_demand_in_base,
            "loss_source": (
                "derived_nonnegative_incremental_full_state_branch_i2r"
                if screening.buyer_demand_in_base
                else "derived_incremental_branch_i2r"
            ),
        }
        group_identity = dict(zip(GROUP_COLUMNS, group_key))
        state_row = dict(evidence)
        state_row.update(
            {
                **common_evidence,
                "network_record_type": "interval_state",
                "trade_id": f"{group_identity['scenario_id']}:{group_identity['timestamp']}:NETWORK_STATE",
                "seller_id": "",
                "buyer_id": "",
                "seller_bus": "",
                "buyer_bus": "",
                "proposed_kwh": 0.0,
                "approved_sent_kwh": 0.0,
                "received_kwh": 0.0,
                "loss_kwh": 0.0,
                "loss_pct": 0.0,
                "backoff_factor": screening.backoff_factor,
                "pre_min_voltage_pu": screening.pre_min_voltage_pu,
                "pre_max_current_a": screening.pre_max_current_a,
                "pre_voltage_violations": screening.pre_voltage_violations,
                "pre_current_violations": screening.pre_current_violations,
                "post_min_voltage_pu": screening.post_min_voltage_pu,
                "post_max_current_a": screening.post_max_current_a,
                "post_voltage_violations": screening.post_voltage_violations,
                "post_current_violations": screening.post_current_violations,
                "network_runtime_ms": screening.network_runtime_ms,
                "network_id": screening.network_id,
                "topology_status": screening.topology_status,
                "network_feasible": screening.feasible,
                "network_decision_reason": screening.reason,
                "base_total_i2r_loss_kwh": screening.base_result.total_loss_kw * hours,
                "full_state_total_i2r_loss_kwh": screening.post_result.total_loss_kw * hours,
                "base_power_balance_residual_kwh": abs(
                    screening.base_result.active_power_balance_residual_kw()
                ) * hours,
                "post_power_balance_residual_kwh": abs(
                    screening.post_result.active_power_balance_residual_kw()
                ) * hours,
            }
        )
        output_rows.append(state_row)
        approved_by_id = {trade.trade_id: trade for trade in screening.approved_trades}
        for row, request in zip(group, trades, strict=True):
            approved = approved_by_id[request["trade_id"]]
            output = dict(row)
            output.update(
                {
                    **common_evidence,
                    "trade_id": approved.trade_id,
                    "proposed_kwh": approved.proposed_kwh,
                    "approved_sent_kwh": approved.approved_sent_kwh,
                    "received_kwh": approved.received_kwh,
                    "loss_kwh": approved.loss_kwh,
                    "loss_pct": approved.loss_pct,
                    "backoff_factor": screening.backoff_factor,
                    "pre_min_voltage_pu": screening.pre_min_voltage_pu,
                    "pre_max_current_a": screening.pre_max_current_a,
                    "pre_voltage_violations": screening.pre_voltage_violations,
                    "pre_current_violations": screening.pre_current_violations,
                    "post_min_voltage_pu": screening.post_min_voltage_pu,
                    "post_max_current_a": screening.post_max_current_a,
                    "post_voltage_violations": screening.post_voltage_violations,
                    "post_current_violations": screening.post_current_violations,
                    "network_runtime_ms": screening.network_runtime_ms,
                    "network_id": screening.network_id,
                    "topology_status": screening.topology_status,
                    "network_feasible": screening.feasible,
                    "network_decision_reason": screening.reason,
                }
            )
            output_rows.append(output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_columns: list[str] = []
    for source in rows + state_rows:
        for column in source:
            if column not in input_columns:
                input_columns.append(column)
    if not input_columns:
        input_columns = list(GROUP_COLUMNS) + ["seller_id", "buyer_id", "proposed_kwh"]
    added_columns = [
        "trade_id",
        "proposed_kwh",
        "approved_sent_kwh",
        "received_kwh",
        "loss_kwh",
        "loss_pct",
        "backoff_factor",
        "network_record_type",
        "base_network_feasible",
        "base_converged",
        "base_min_voltage_pu",
        "base_max_voltage_pu",
        "base_max_current_a",
        "base_voltage_violations",
        "base_current_violations",
        "pre_converged",
        "pre_min_voltage_pu",
        "pre_max_voltage_pu",
        "pre_max_current_a",
        "pre_voltage_violations",
        "pre_current_violations",
        "post_min_voltage_pu",
        "post_max_voltage_pu",
        "post_max_current_a",
        "post_voltage_violations",
        "post_current_violations",
        "network_runtime_ms",
        "network_id",
        "topology_status",
        "network_feasible",
        "network_decision_reason",
        "network_interval_feasible",
        "network_screening_executed",
        "base_total_i2r_loss_kwh",
        "full_state_total_i2r_loss_kwh",
        "base_power_balance_residual_kwh",
        "post_power_balance_residual_kwh",
        "buyer_demand_in_base",
        "loss_source",
    ]
    columns = input_columns + [column for column in added_columns if column not in input_columns]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)
    return len(output_rows)


def main() -> int:
    args = _parser().parse_args()
    count = run(
        args.input,
        args.output,
        args.config,
        args.interval_minutes,
        args.state_input,
    )
    print(f"Wrote {count} reference-network trade/state rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
