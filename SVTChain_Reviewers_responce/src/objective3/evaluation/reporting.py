"""Publication artifacts and conservative acceptance-gate reporting.

This module is deliberately evidence driven.  It never substitutes a benchmark,
fixture, configured constant, or hash for an unavailable measurement.  Missing
internal results are written as ``NA``; unavailable external MQTT/IPFS/Besu
results are written as ``PENDING_EXTERNAL``.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..scheduling import (
    DECISION_PATH_ORDER,
    DECISION_PATH_SCHEMA_VERSION,
    RUNTIME_DATA_CLASSIFICATION,
    RUNTIME_MEASUREMENT_METHOD,
)


NA_STATUS = "NA"
PENDING_EXTERNAL = "PENDING_EXTERNAL"
GATE_STATUSES = {
    "PASS",
    "FAIL",
    "NOT_EVALUATED",
    "PENDING_EXTERNAL",
    "MANUAL_REVIEW",
    "NOT_APPLICABLE",
}


@dataclass(frozen=True)
class TableSpec:
    number: int
    slug: str
    title: str
    source_key: str
    external: bool = False

    @property
    def stem(self) -> str:
        return f"Table_{self.number:02d}_{self.slug}"


@dataclass(frozen=True)
class FigureSpec:
    number: int
    slug: str
    title: str

    @property
    def filename(self) -> str:
        return f"Figure_{self.number:02d}_{self.slug}.png"


@dataclass(frozen=True)
class ReportArtifacts:
    final_report: Path
    claim_to_evidence: Path
    acceptance_gates: Path
    result_manifest: Path
    table_paths: tuple[Path, ...]
    figure_paths: tuple[Path, ...]
    project_status: str


TABLE_SPECS = (
    TableSpec(1, "dataset_statistics", "Dataset statistics", "dataset_statistics"),
    TableSpec(2, "pv_forecasting_comparison", "PV forecasting comparison", "pv_forecast"),
    TableSpec(3, "ev_forecasting_comparison", "EV forecasting comparison", "ev_forecast"),
    TableSpec(4, "forecast_horizon_sensitivity", "Forecast-horizon sensitivity", "horizon_sensitivity"),
    TableSpec(5, "case_comparison", "C0-C7 scheduling/trading comparison", "case_metrics"),
    TableSpec(6, "network_feasibility", "Network feasibility", "network"),
    TableSpec(7, "loss_settlement", "Loss/settlement comparison", "settlement"),
    TableSpec(8, "uncertainty_ablation", "Uncertainty ablation", "uncertainty"),
    TableSpec(9, "stress_test_summary", "Stress-test summary", "stress"),
    TableSpec(10, "statistical_comparison", "Statistical comparison", "statistics"),
    TableSpec(11, "runtime_performance", "Runtime/real-time performance", "runtime"),
    TableSpec(12, "mqtt_iot_overhead", "MQTT/IoT overhead", "iot", external=True),
    TableSpec(13, "besu_ipfs_merkle_overhead", "Besu/IPFS/Merkle overhead", "blockchain", external=True),
)


FIGURE_SPECS = (
    FigureSpec(1, "end_to_end_architecture", "End-to-end architecture"),
    FigureSpec(2, "receding_horizon_mechanism", "Receding-horizon mechanism"),
    FigureSpec(3, "pv_actual_vs_forecast", "PV actual versus forecast"),
    FigureSpec(4, "ev_actual_vs_forecast", "EV demand actual versus forecast"),
    FigureSpec(5, "forecast_origin_horizon", "Example forecast-origin horizon"),
    FigureSpec(6, "reactive_vs_forecast_charging", "Reactive versus forecast-aware charging"),
    FigureSpec(7, "grid_import_comparison", "Grid import comparison"),
    FigureSpec(8, "pv_utilization_curtailment", "PV utilization and curtailment"),
    FigureSpec(9, "p2p_sent_delivered_loss", "P2P sent, delivered, and loss"),
    FigureSpec(10, "voltage_profile", "Voltage profile"),
    FigureSpec(11, "current_profile", "Current profile"),
    FigureSpec(12, "uncertainty_correction", "Forecast uncertainty and correction"),
    FigureSpec(13, "stress_robustness", "Stress robustness"),
    FigureSpec(14, "runtime_distribution", "Runtime distribution"),
    FigureSpec(15, "blockchain_merkle_overhead", "Blockchain and Merkle overhead"),
    FigureSpec(16, "forecast_to_settlement_audit", "Forecast-to-settlement audit chain"),
)


GATE_NAMES = {
    1: "Current V0 archived",
    2: "Dataset audit complete",
    3: "Dependencies pinned",
    4: "Same requested EV demand across matched cases",
    5: "Boundary sessions correctly handled",
    6: "No operational future leakage",
    7: "EV forecast causally affects C3/C4",
    8: "Genuine receding-horizon optimization implemented",
    9: "Proposed scheduler cannot improve by dropping EV service",
    10: "Energy conservation passes",
    11: "Trade conservation passes",
    12: "Physical loss identity passes",
    13: "Post-screen voltage violations equal zero",
    14: "Post-screen current violations equal zero",
    15: "Settlement residual within tolerance",
    16: "C6 uses the same optimizer with oracle information",
    17: "IoT state arrives through real MQTT in C7",
    18: "Actual IPFS CID used in blockchain experiment",
    19: "Real Besu receipts used for gas and latency",
    20: "Merkle proof verifies",
    21: "Audit replay verifies",
    22: "Statistical comparison completed",
    23: "Real-time runtime measured",
    24: "All tests pass",
    25: "Final report and result manifest generated",
    26: "No fabricated value anywhere",
}


REQUIRED_CASES = (
    "C0_GRID_UNCONTROLLED",
    "C1_REACTIVE_P2P",
    "C2_PV_FORECAST",
    "C3_JOINT_FORECAST",
    "C4_PROPOSED",
    "C5_NO_AC",
    "C6_ORACLE",
    "C7_FULL_DIGITAL_TESTBED",
)


FRAME_ALIASES: Mapping[str, tuple[str, ...]] = {
    "dataset_statistics": ("dataset_statistics", "dataset_inventory", "datasets"),
    "forecasts": ("forecasts", "forecast_predictions", "forecast_metrics"),
    "pv_forecast": ("pv_forecast", "pv_forecast_metrics"),
    "ev_forecast": ("ev_forecast", "ev_forecast_metrics"),
    "horizon_sensitivity": ("horizon_sensitivity", "forecast_horizon_sensitivity"),
    "case_metrics": ("case_metrics", "cases", "scheduling_metrics"),
    "intervals": ("intervals", "case_intervals", "scheduling_intervals"),
    "network": ("network", "network_results", "network_validation"),
    "settlement": ("settlement", "settlement_results"),
    "uncertainty": ("uncertainty", "uncertainty_ablation"),
    "stress": ("stress", "stress_results", "stress_metrics"),
    "statistics": ("statistics", "statistical_results"),
    "runtime": ("runtime", "runtime_results"),
    "iot": ("iot", "iot_metrics", "mqtt_metrics"),
    "blockchain": ("blockchain", "blockchain_metrics", "audit_batches"),
    "audit": ("audit", "audit_replay", "audit_results"),
}


def _copy_frame(frames: Mapping[str, pd.DataFrame | None], logical_key: str) -> pd.DataFrame:
    for key in FRAME_ALIASES.get(logical_key, (logical_key,)):
        value = frames.get(key)
        if value is not None:
            if not isinstance(value, pd.DataFrame):
                raise TypeError(f"frames[{key!r}] must be a pandas DataFrame or None")
            return value.copy()
    return pd.DataFrame()


def _missing_table(title: str, *, external: bool, reason: str | None = None) -> pd.DataFrame:
    status = PENDING_EXTERNAL if external else NA_STATUS
    return pd.DataFrame(
        [{
            "status": status,
            "reason": reason or (
                "required external runtime evidence was not supplied"
                if external
                else "required generated input was not supplied"
            ),
            "data_classification": "unavailable",
            "table": title,
        }]
    )


def _join_unique(values: Iterable[Any], limit: int = 8) -> str:
    cleaned = sorted({str(value) for value in values if pd.notna(value) and str(value).strip()})
    if len(cleaned) > limit:
        return "; ".join(cleaned[:limit]) + f"; +{len(cleaned) - limit} more"
    return "; ".join(cleaned)


def _sum_numeric(frame: pd.DataFrame, column: str) -> float:
    if column not in frame:
        return math.nan
    values = pd.to_numeric(frame[column], errors="coerce")
    return float(values.sum(min_count=1)) if values.notna().any() else math.nan


def _numeric_series(frame: pd.DataFrame, column: str, default: float = math.nan) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _dataset_temporal_bounds(group: pd.DataFrame) -> tuple[Any, Any, str]:
    """Return honest dataset bounds without assigning UTC to naive local time."""

    parsed: list[tuple[str, pd.Timestamp]] = []
    for column in ("start_date", "end_date"):
        if column not in group:
            continue
        for raw in group[column]:
            text = str(raw).strip()
            if not text or text.casefold() in {"nan", "nat", "none"}:
                continue
            try:
                timestamp = pd.Timestamp(text)
            except (TypeError, ValueError, OverflowError):
                continue
            if not pd.isna(timestamp):
                parsed.append((column, timestamp))
    if not parsed:
        return pd.NA, pd.NA, "unavailable"

    awareness = [
        timestamp.tzinfo is not None and timestamp.utcoffset() is not None
        for _, timestamp in parsed
    ]
    if any(awareness) and not all(awareness):
        return (
            pd.NA,
            pd.NA,
            "mixed offset-aware and naive local timestamps; bounds not compared",
        )
    if all(awareness):
        starts = [
            timestamp.tz_convert("UTC")
            for column, timestamp in parsed
            if column == "start_date"
        ]
        ends = [
            timestamp.tz_convert("UTC")
            for column, timestamp in parsed
            if column == "end_date"
        ]
        return (
            min(starts).isoformat() if starts else pd.NA,
            max(ends).isoformat() if ends else pd.NA,
            "source offsets supplied; normalized to UTC",
        )

    starts = [timestamp for column, timestamp in parsed if column == "start_date"]
    ends = [timestamp for column, timestamp in parsed if column == "end_date"]
    return (
        min(starts).isoformat() if starts else pd.NA,
        max(ends).isoformat() if ends else pd.NA,
        "naive local wall time; UTC offset not inferred; see timezone metadata",
    )


def _dataset_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return _missing_table("Dataset statistics", external=False)
    if not {"dataset", "path"}.issubset(frame.columns):
        return frame
    rows: list[dict[str, Any]] = []
    for dataset, group in frame.groupby("dataset", dropna=False, sort=True):
        statuses = group["status"].astype(str).str.lower() if "status" in group else pd.Series([], dtype=str)
        start_time, end_time, time_semantics = _dataset_temporal_bounds(group)
        row: dict[str, Any] = {
            "dataset": dataset,
            "audited_files": int(group["path"].nunique()),
            "usable_files": int(statuses.isin({"ok", "usable", "valid"}).sum()) if len(statuses) else pd.NA,
            "unusable_files": int(statuses.eq("unusable").sum()) if len(statuses) else pd.NA,
            "size_bytes": _sum_numeric(group, "size_bytes"),
            "rows": _sum_numeric(group, "row_count"),
            "start_time": start_time,
            "end_time": end_time,
            "time_semantics": time_semantics,
            "native_resolution_seconds": _join_unique(group.get("native_resolution_seconds", [])),
            "timezone": _join_unique(group.get("timezone", [])),
            "provenance_label": _join_unique(group.get("provenance_label", [])),
            "research_use": _join_unique(group.get("use_in_research", [])),
            "quality_statuses": _join_unique(group.get("status", [])),
            "data_classification": "audited source inventory",
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _target_filter(frame: pd.DataFrame, token: str) -> pd.DataFrame:
    for column in ("target", "target_name", "variable", "series"):
        if column in frame:
            mask = frame[column].astype(str).str.lower().str.contains(token, regex=False)
            return frame.loc[mask].copy()
    return frame.copy()


def _forecast_table(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    if frame.empty:
        name = "PV" if target == "pv" else "EV"
        return _missing_table(f"{name} forecasting comparison", external=False)
    selected = _target_filter(frame, target)
    if selected.empty:
        return _missing_table(
            f"{target.upper()} forecasting comparison",
            external=False,
            reason=f"forecast input contained no {target.upper()} rows",
        )
    actual_col = next((name for name in ("actual", "observed", "y_true") if name in selected), None)
    pred_col = next((name for name in ("prediction", "predicted", "y_pred") if name in selected), None)
    metric_columns = {str(column).lower() for column in selected.columns}
    if actual_col is None or pred_col is None or {"mae", "rmse"}.issubset(metric_columns):
        return selected
    group_columns = [
        column for column in ("model_name", "model", "horizon_step", "microgrid_id")
        if column in selected
    ]
    groups: Iterable[tuple[Any, pd.DataFrame]]
    if group_columns:
        groups = selected.groupby(group_columns, dropna=False, sort=True)
    else:
        groups = [("all", selected)]
    rows: list[dict[str, Any]] = []
    for key, group in groups:
        actual = pd.to_numeric(group[actual_col], errors="coerce").to_numpy(float)
        predicted = pd.to_numeric(group[pred_col], errors="coerce").to_numpy(float)
        valid = np.isfinite(actual) & np.isfinite(predicted)
        actual, predicted = actual[valid], predicted[valid]
        if not len(actual):
            continue
        error = predicted - actual
        row = dict(zip(group_columns, key if isinstance(key, tuple) else (key,))) if group_columns else {}
        row.update(
            {
                "samples": len(actual),
                "MAE": float(np.mean(np.abs(error))),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "bias": float(np.mean(error)),
                "data_classification": "derived from measured/simulated actual and predicted values",
            }
        )
        if target == "pv":
            row["nRMSE"] = float(row["RMSE"] / max(np.mean(np.abs(actual)), 1e-12))
            if len(actual) > 1:
                row["ramp_MAE"] = float(np.mean(np.abs(np.diff(predicted) - np.diff(actual))))
            else:
                row["ramp_MAE"] = math.nan
        else:
            row["peak_error_kw"] = float(np.max(predicted) - np.max(actual))
        lower = next((name for name in ("lower", "lower_bound", "prediction_lower") if name in group), None)
        upper = next((name for name in ("upper", "upper_bound", "prediction_upper") if name in group), None)
        if lower and upper:
            lo = pd.to_numeric(group.loc[valid, lower], errors="coerce").to_numpy(float)
            hi = pd.to_numeric(group.loc[valid, upper], errors="coerce").to_numpy(float)
            bounds_valid = np.isfinite(lo) & np.isfinite(hi)
            row["interval_coverage"] = (
                float(np.mean((actual[bounds_valid] >= lo[bounds_valid]) & (actual[bounds_valid] <= hi[bounds_valid])))
                if bounds_valid.any()
                else math.nan
            )
        rows.append(row)
    return pd.DataFrame(rows) if rows else _missing_table(
        f"{target.upper()} forecasting comparison", external=False, reason="forecast rows contained no finite pairs"
    )


def _network_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return _missing_table("Network feasibility", external=False)
    if not any(column in frame for column in ("post_min_voltage_pu", "post_voltage_violations", "loss_kwh")):
        return frame
    group_columns = [column for column in ("scenario_id", "seed", "case") if column in frame]
    groups = frame.groupby(group_columns, dropna=False, sort=True) if group_columns else [("all", frame)]
    rows: list[dict[str, Any]] = []
    for key, group in groups:
        state_rows = (
            group.loc[group["network_record_type"] == "interval_state"].copy()
            if "network_record_type" in group
            else group
        )
        states = (
            state_rows.loc[_truthy(state_rows["network_screening_executed"])].copy()
            if "network_screening_executed" in state_rows
            else state_rows
        )
        trades = (
            group.loc[group["network_record_type"] == "trade"].copy()
            if "network_record_type" in group
            else group
        )
        row = dict(zip(group_columns, key if isinstance(key, tuple) else (key,))) if group_columns else {}
        factor = _numeric_series(trades, "backoff_factor", 1.0)
        proposed = _sum_numeric(trades, "proposed_kwh")
        approved = _sum_numeric(trades, "approved_sent_kwh")
        row.update(
            {
                "trades": len(trades),
                "interval_state_rows": len(state_rows),
                "screened_intervals": len(states),
                "unscreened_intervals": len(state_rows) - len(states),
                "base_min_voltage_pu": _numeric_series(states, "base_min_voltage_pu").min(),
                "base_max_voltage_pu": _numeric_series(states, "base_max_voltage_pu").max(),
                "base_max_current_a": _numeric_series(states, "base_max_current_a").max(),
                "base_voltage_violations": _sum_numeric(states, "base_voltage_violations"),
                "base_current_violations": _sum_numeric(states, "base_current_violations"),
                "min_voltage_pu": _numeric_series(states, "post_min_voltage_pu").min(),
                "max_voltage_pu": _numeric_series(states, "post_max_voltage_pu").max(),
                "max_current_a": _numeric_series(states, "post_max_current_a").max(),
                "pre_voltage_violations": _sum_numeric(states, "pre_voltage_violations"),
                "pre_current_violations": _sum_numeric(states, "pre_current_violations"),
                "post_voltage_violations": _sum_numeric(states, "post_voltage_violations"),
                "post_current_violations": _sum_numeric(states, "post_current_violations"),
                "backoff_events": int((factor < 1.0 - 1e-12).sum()) if len(factor) else 0,
                "backoff_energy_kwh": proposed - approved if np.isfinite(proposed) and np.isfinite(approved) else math.nan,
                "i2r_loss_kwh": _sum_numeric(trades, "loss_kwh"),
                "trade_i2r_loss_kwh": _sum_numeric(trades, "loss_kwh"),
                "full_state_i2r_loss_kwh": _sum_numeric(states, "full_state_total_i2r_loss_kwh"),
                "full_state_power_balance_residual_kwh": _sum_numeric(
                    states, "post_power_balance_residual_kwh"
                ),
                "full_state_power_balance_residual_max_kwh": _numeric_series(
                    states, "post_power_balance_residual_kwh"
                ).max(),
                "network_runtime_mean_ms": _numeric_series(states, "network_runtime_ms").mean(),
                "network_runtime_p95_ms": _numeric_series(states, "network_runtime_ms").quantile(0.95),
                "network_id": _join_unique(group.get("network_id", [])),
                "topology_status": _join_unique(group.get("topology_status", [])),
                "data_classification": "derived AC reference-network simulation",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _settlement_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return _missing_table("Loss/settlement comparison", external=False)
    if not any(column in frame for column in ("sent_kwh", "received_kwh", "settlement_residual")):
        return frame
    group_columns = [column for column in ("scenario_id", "seed", "case") if column in frame]
    groups = frame.groupby(group_columns, dropna=False, sort=True) if group_columns else [("all", frame)]
    rows: list[dict[str, Any]] = []
    for key, group in groups:
        row = dict(zip(group_columns, key if isinstance(key, tuple) else (key,))) if group_columns else {}
        sent = _sum_numeric(group, "sent_kwh")
        if not np.isfinite(sent):
            sent = _sum_numeric(group, "network_approved_kwh")
        received = _sum_numeric(group, "received_kwh")
        loss = _sum_numeric(group, "loss_kwh")
        row.update(
            {
                "trades": len(group),
                "sent_kwh": sent,
                "received_kwh": received,
                "i2r_loss_kwh": loss,
                "loss_identity_error_kwh": abs(sent - received - loss)
                if all(np.isfinite(value) for value in (sent, received, loss))
                else math.nan,
                "buyer_payment": _sum_numeric(group, "buyer_payment"),
                "seller_credit": _sum_numeric(group, "seller_credit"),
                "network_charge": _sum_numeric(group, "network_charge"),
                "buyer_savings": _sum_numeric(group, "buyer_savings"),
                "seller_revenue": _sum_numeric(group, "seller_revenue"),
                "settlement_residual": _sum_numeric(group, "settlement_residual"),
                "settlement_residual_microcurrency": _sum_numeric(group, "settlement_residual_microcurrency"),
                "delivery_source_kind": _join_unique(group.get("delivery_source_kind", [])),
                "data_classification": "derived from meter delivery and tariff inputs",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _runtime_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return _missing_table("Runtime/real-time performance", external=False)
    runtime_columns = [column for column in frame if str(column).endswith("runtime_ms")]
    if not runtime_columns:
        return frame
    already_summarized = any(
        str(column).endswith(("_mean_ms", "_p95_ms", "_p50_ms", "_max_ms"))
        for column in frame
    )
    if already_summarized:
        return frame
    group_columns = [column for column in ("scenario_id", "seed", "case") if column in frame]
    groups = frame.groupby(group_columns, dropna=False, sort=True) if group_columns else [("all", frame)]
    rows: list[dict[str, Any]] = []
    for key, group in groups:
        row = dict(zip(group_columns, key if isinstance(key, tuple) else (key,))) if group_columns else {}
        row["iterations"] = len(group)
        for column in runtime_columns:
            values = pd.to_numeric(group[column], errors="coerce")
            prefix = column.removesuffix("_ms")
            row[f"{prefix}_mean_ms"] = values.mean()
            row[f"{prefix}_p50_ms"] = values.quantile(0.50)
            row[f"{prefix}_p95_ms"] = values.quantile(0.95)
            row[f"{prefix}_max_ms"] = values.max()
        row["data_classification"] = "measured process runtime"
        rows.append(row)
    return pd.DataFrame(rows)


def _case_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return _missing_table("C0-C7 scheduling/trading comparison", external=False)
    output = frame.copy()
    if "case" not in output:
        return output
    if "evidence_status" not in output:
        output["evidence_status"] = "AVAILABLE"
    if "data_classification" not in output:
        output["data_classification"] = "supplied generated evidence; see source manifest"
    output = output.reset_index(drop=True)
    present = output["case"].astype(str)
    for required in REQUIRED_CASES:
        prefix = required.split("_", 1)[0]
        if not present.str.startswith(prefix).any():
            new_index = len(output)
            output = output.reindex(range(new_index + 1))
            output.at[new_index, "case"] = required
            output.at[new_index, "evidence_status"] = PENDING_EXTERNAL if prefix == "C7" else NA_STATUS
            output.at[new_index, "data_classification"] = "unavailable"
            present = output["case"].astype(str)
    output["_case_order"] = output["case"].astype(str).str.extract(r"^C(\d+)", expand=False)
    output["_case_order"] = pd.to_numeric(output["_case_order"], errors="coerce")
    return output.sort_values(["_case_order", "case"], na_position="last").drop(columns="_case_order").reset_index(drop=True)


def _iot_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return _missing_table("MQTT/IoT overhead", external=True)
    output = frame.copy()
    output["mqtt_evidence_status"] = PENDING_EXTERNAL
    research = (
        _truthy(output["is_research_evidence"])
        if "is_research_evidence" in output
        else ~output.get("input_classification", pd.Series("", index=output.index)).astype(str).str.lower().str.contains("fixture|self.test", regex=True)
    )
    real = _truthy(output["is_real_mqtt"]) if "is_real_mqtt" in output else pd.Series(False, index=output.index)
    success = output.get("status", pd.Series("", index=output.index)).astype(str).str.lower().eq("success")
    mqtt_transport = output.get("transport", pd.Series("", index=output.index)).astype(str).str.lower().str.contains("mqtt")
    valid = research & real & success & mqtt_transport
    output.loc[valid, "mqtt_evidence_status"] = "AVAILABLE_REAL_MQTT"
    if "latency_scope" not in output:
        output["latency_scope"] = np.where(
            valid,
            "real_mqtt_transport_wall_clock",
            "non_mqtt_or_non_research_transport",
        )
    if "data_classification" not in output:
        output["data_classification"] = "supplied IoT replay evidence; real MQTT explicitly gated"
    return output


def _blockchain_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Mask external fields unless their row contains receipt/API evidence.

    Local Merkle timings remain reportable with their supplied classification.
    A legacy ``estimated_gas`` column is always suppressed.
    """

    if frame.empty:
        return _missing_table("Besu/IPFS/Merkle overhead", external=True)
    output = frame.copy()
    output["ipfs_evidence_status"] = PENDING_EXTERNAL
    output["besu_evidence_status"] = PENDING_EXTERNAL
    if "estimated_gas" in output:
        output["estimated_gas"] = pd.NA
    for index, row in output.iterrows():
        cid = row.get("ipfs_cid")
        ipfs_ok = str(row.get("ipfs_status", "")).lower() == "success" and _valid_cid(cid)
        if ipfs_ok:
            output.at[index, "ipfs_evidence_status"] = "AVAILABLE_REAL_IPFS_RESPONSE"
        else:
            for column in ("ipfs_cid", "ipfs_latency_ms"):
                if column in output:
                    output.at[index, column] = pd.NA

        latency = row.get("besu_latency_ms", row.get("latency_ms"))
        status = str(row.get("besu_status", row.get("status", ""))).lower()
        transaction = str(row.get("transaction_hash", ""))
        gas = pd.to_numeric(pd.Series([row.get("gas_used")]), errors="coerce").iloc[0]
        block = pd.to_numeric(pd.Series([row.get("block_number")]), errors="coerce").iloc[0]
        latency_number = pd.to_numeric(pd.Series([latency]), errors="coerce").iloc[0]
        besu_ok = bool(
            re.fullmatch(r"0x[0-9a-fA-F]{64}", transaction)
            and np.isfinite(gas)
            and gas > 0
            and np.isfinite(block)
            and np.isfinite(latency_number)
            and latency_number >= 0
            and re.search(r"success|confirm|receipt|anchored|status_1", status)
        )
        if besu_ok:
            output.at[index, "besu_evidence_status"] = "AVAILABLE_REAL_RECEIPT"
        else:
            for column in (
                "gas_used",
                "besu_latency_ms",
                "latency_ms",
                "effective_gas_per_record",
                "throughput_records_per_second",
                "transaction_hash",
                "block_number",
            ):
                if column in output:
                    output.at[index, column] = pd.NA
    if "data_classification" not in output:
        output["data_classification"] = "supplied audit evidence; external metrics receipt-gated"
    return output


def build_publication_tables(frames: Mapping[str, pd.DataFrame | None]) -> dict[int, pd.DataFrame]:
    """Build the 13 required tables without manufacturing unavailable values."""

    forecasts = _copy_frame(frames, "forecasts")
    pv = _copy_frame(frames, "pv_forecast")
    ev = _copy_frame(frames, "ev_forecast")
    if pv.empty:
        pv = forecasts
    if ev.empty:
        ev = forecasts
    outputs: dict[int, pd.DataFrame] = {
        1: _dataset_table(_copy_frame(frames, "dataset_statistics")),
        2: _forecast_table(pv, "pv"),
        3: _forecast_table(ev, "ev"),
        4: _copy_frame(frames, "horizon_sensitivity"),
        5: _case_table(_copy_frame(frames, "case_metrics")),
        6: _network_table(_copy_frame(frames, "network")),
        7: _settlement_table(_copy_frame(frames, "settlement")),
        8: _copy_frame(frames, "uncertainty"),
        9: _copy_frame(frames, "stress"),
        10: _copy_frame(frames, "statistics"),
        11: _runtime_table(_copy_frame(frames, "runtime")),
        12: _iot_table(_copy_frame(frames, "iot")),
        13: _blockchain_table(_copy_frame(frames, "blockchain")),
    }
    for spec in TABLE_SPECS:
        if outputs[spec.number].empty:
            outputs[spec.number] = _missing_table(spec.title, external=spec.external)
        elif "data_classification" not in outputs[spec.number]:
            outputs[spec.number]["data_classification"] = (
                "supplied generated evidence; see source manifest"
            )
    return outputs


def _display_value(value: Any) -> str:
    if value is None or value is pd.NA:
        return "NA"
    try:
        if bool(pd.isna(value)):
            return "NA"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(float(value)):
            return "NA"
        return f"{float(value):.6g}"
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (np.bool_, bool)):
        return "true" if bool(value) else "false"
    text = str(value).replace("\n", " ").replace("|", "\\|")
    return text if text else "NA"


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """Render a DataFrame without requiring the optional ``tabulate`` package."""

    columns = [str(column) for column in frame.columns]
    if not columns:
        return "| status |\n| --- |\n| NA |\n"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(_display_value(value) for value in row) + " |")
    return "\n".join(lines) + "\n"


def _write_table(frame: pd.DataFrame, csv_path: Path, markdown_path: Path, title: str) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    safe = frame.replace([np.inf, -np.inf], np.nan)
    safe.to_csv(csv_path, index=False, na_rep="NA", lineterminator="\n")
    markdown_path.write_text(
        f"# {title}\n\n{dataframe_to_markdown(safe)}",
        encoding="utf-8",
    )


def _new_figure(title: str, *, figsize: tuple[float, float] = (10.0, 5.2)) -> tuple[Any, Any]:
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title)
    return fig, ax


def _save_figure(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", metadata={"Creator": "objective3.evaluation.reporting"})
    plt.close(fig)


def _unavailable_figure(path: Path, title: str, reason: str, *, status: str = NA_STATUS) -> None:
    fig, ax = _new_figure(title)
    ax.axis("off")
    ax.text(
        0.5,
        0.54,
        status,
        ha="center",
        va="center",
        fontsize=22,
        weight="bold",
        color="#9b2c2c" if status == PENDING_EXTERNAL else "#4a5568",
        transform=ax.transAxes,
    )
    ax.text(0.5, 0.42, reason, ha="center", va="center", fontsize=11, wrap=True, transform=ax.transAxes)
    ax.text(
        0.5,
        0.08,
        "No measurement or simulated result has been substituted.",
        ha="center",
        va="center",
        fontsize=9,
        color="#4a5568",
        transform=ax.transAxes,
    )
    _save_figure(fig, path)


def _draw_flow(path: Path, title: str, labels: Sequence[str], *, subtitle: str) -> None:
    fig, ax = _new_figure(title, figsize=(13.0, 4.2))
    ax.axis("off")
    count = len(labels)
    width = min(0.12, 0.80 / max(count, 1))
    positions = np.linspace(0.06, 0.94, count)
    for index, (x, label) in enumerate(zip(positions, labels)):
        ax.text(
            x,
            0.54,
            label,
            ha="center",
            va="center",
            fontsize=9,
            wrap=True,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#e7f0fa", "edgecolor": "#2b6cb0"},
            transform=ax.transAxes,
        )
        if index < count - 1:
            ax.annotate(
                "",
                xy=(positions[index + 1] - width / 2, 0.54),
                xytext=(x + width / 2, 0.54),
                arrowprops={"arrowstyle": "->", "color": "#2d3748", "lw": 1.4},
                xycoords=ax.transAxes,
            )
    ax.text(0.5, 0.13, subtitle, ha="center", fontsize=9, color="#4a5568", transform=ax.transAxes)
    _save_figure(fig, path)


def _time_column(frame: pd.DataFrame) -> str | None:
    return next(
        (column for column in ("target_timestamp", "timestamp", "time", "forecast_target") if column in frame),
        None,
    )


def _plot_forecast(path: Path, title: str, forecasts: pd.DataFrame, target: str) -> None:
    data = _target_filter(forecasts, target)
    time_col = _time_column(data)
    actual_col = next((column for column in ("actual", "observed", "y_true") if column in data), None)
    pred_col = next((column for column in ("prediction", "predicted", "y_pred") if column in data), None)
    if data.empty or time_col is None or actual_col is None or pred_col is None:
        _unavailable_figure(path, title, f"{target.upper()} time-series forecast evidence was not supplied")
        return
    if "horizon_step" in data:
        first_step = pd.to_numeric(data["horizon_step"], errors="coerce").min()
        data = data[pd.to_numeric(data["horizon_step"], errors="coerce") == first_step]
    for column in ("microgrid_id", "model_name", "model"):
        if column in data and data[column].notna().any():
            data = data[data[column] == data[column].dropna().astype(str).sort_values().iloc[0]]
    data = data.assign(_plot_time=pd.to_datetime(data[time_col], errors="coerce", utc=True)).dropna(subset=["_plot_time"])
    data = data.sort_values("_plot_time").head(672)
    if data.empty:
        _unavailable_figure(path, title, f"{target.upper()} timestamps could not be parsed")
        return
    fig, ax = _new_figure(title)
    ax.plot(data["_plot_time"], pd.to_numeric(data[actual_col], errors="coerce"), label="Actual", lw=1.6)
    ax.plot(data["_plot_time"], pd.to_numeric(data[pred_col], errors="coerce"), label="Forecast", lw=1.2)
    ax.set_xlabel("Forecast target time")
    ax.set_ylabel("PV power (kW)" if target == "pv" else "EV demand (kW)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    _save_figure(fig, path)


def _plot_origin_horizon(path: Path, forecasts: pd.DataFrame) -> None:
    title = "Example forecast-origin horizon"
    required = {"forecast_origin", "horizon_step"}
    if forecasts.empty or not required.issubset(forecasts.columns):
        _unavailable_figure(path, title, "forecast-origin and horizon-step evidence was not supplied")
        return
    target = "pv" if not _target_filter(forecasts, "pv").empty else "ev"
    data = _target_filter(forecasts, target)
    origins = pd.to_datetime(data["forecast_origin"], errors="coerce", utc=True)
    if not origins.notna().any():
        _unavailable_figure(path, title, "forecast origins could not be parsed")
        return
    origin = origins.dropna().sort_values().iloc[0]
    data = data.loc[origins == origin].copy()
    for column in ("microgrid_id", "model_name", "model"):
        if column in data and data[column].notna().any():
            data = data[data[column] == data[column].dropna().astype(str).sort_values().iloc[0]]
    pred_col = next((column for column in ("prediction", "predicted", "y_pred") if column in data), None)
    actual_col = next((column for column in ("actual", "observed", "y_true") if column in data), None)
    if pred_col is None:
        _unavailable_figure(path, title, "forecast values were not supplied")
        return
    data = data.sort_values("horizon_step")
    fig, ax = _new_figure(title)
    steps = pd.to_numeric(data["horizon_step"], errors="coerce")
    ax.plot(steps, pd.to_numeric(data[pred_col], errors="coerce"), marker="o", label="Forecast")
    if actual_col:
        ax.plot(steps, pd.to_numeric(data[actual_col], errors="coerce"), marker="s", label="Actual")
    ax.set_xlabel("Horizon step from origin")
    ax.set_ylabel("Power (kW)")
    ax.set_ylim(bottom=0)
    ax.set_xticks(sorted(set(steps.dropna().astype(int))))
    ax.grid(alpha=0.25)
    ax.legend()
    ax.text(0.01, 0.02, f"Origin: {origin.isoformat()}", transform=ax.transAxes, fontsize=8)
    _save_figure(fig, path)


def _plot_charging(path: Path, intervals: pd.DataFrame) -> None:
    title = "Reactive versus forecast-aware charging"
    time_col = _time_column(intervals)
    value_col = next((column for column in ("scheduled_kwh", "charged_kwh", "ev_served_kwh") if column in intervals), None)
    if intervals.empty or time_col is None or value_col is None or "case" not in intervals:
        _unavailable_figure(path, title, "case-level charging intervals were not supplied")
        return
    preferred = [case for case in ("C1_REACTIVE_P2P", "C4_PROPOSED") if case in set(intervals["case"])]
    if len(preferred) < 2:
        preferred = sorted(intervals["case"].dropna().astype(str).unique())[:2]
    if len(preferred) < 2:
        _unavailable_figure(path, title, "at least two matched cases are required")
        return
    data = intervals[intervals["case"].isin(preferred)].copy()
    data["_time"] = pd.to_datetime(data[time_col], errors="coerce", utc=True)
    data = data.dropna(subset=["_time"])
    grouped = data.groupby(["_time", "case"], as_index=False)[value_col].sum().sort_values("_time")
    cutoff = grouped["_time"].min() + pd.Timedelta(days=3)
    grouped = grouped[grouped["_time"] < cutoff]
    fig, ax = _new_figure(title)
    for case, group in grouped.groupby("case"):
        ax.plot(group["_time"], group[value_col], label=str(case), lw=1.2)
    ax.set_xlabel("Time (first three days shown)")
    ax.set_ylabel("Scheduled EV energy (kWh/interval)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    _save_figure(fig, path)


def _bar_from_case(path: Path, title: str, frame: pd.DataFrame, columns: Sequence[str], ylabel: str) -> None:
    case_col = next((column for column in ("case", "case_id") if column in frame), None)
    values = [column for column in columns if column in frame]
    if frame.empty or case_col is None or not values:
        _unavailable_figure(path, title, f"required columns were not supplied: {', '.join(columns)}")
        return
    data = frame.groupby(case_col, as_index=False)[values].mean(numeric_only=True).sort_values(case_col)
    fig, ax = _new_figure(title)
    x = np.arange(len(data))
    width = 0.8 / len(values)
    for index, column in enumerate(values):
        offset = (index - (len(values) - 1) / 2) * width
        ax.bar(x + offset, pd.to_numeric(data[column], errors="coerce"), width, label=column.replace("_", " "))
    ax.set_xticks(x, data[case_col].astype(str), rotation=35, ha="right")
    ax.set_xlabel("Matched case")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save_figure(fig, path)


def _plot_pv(path: Path, case_metrics: pd.DataFrame) -> None:
    title = "PV utilization and curtailment"
    case_col = next((column for column in ("case", "case_id") if column in case_metrics), None)
    util_col = next((column for column in ("pv_utilization", "pv_utilization_fraction") if column in case_metrics), None)
    curt_col = next((column for column in ("curtailment_kwh", "pv_curtailment_kwh") if column in case_metrics), None)
    if case_metrics.empty or case_col is None or (util_col is None and curt_col is None):
        _unavailable_figure(path, title, "case PV-utilization/curtailment metrics were not supplied")
        return
    grouped = case_metrics.groupby(case_col, as_index=False).mean(numeric_only=True).sort_values(case_col)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(title)
    x = np.arange(len(grouped))
    labels = grouped[case_col].astype(str)
    if util_col:
        axes[0].bar(x, grouped[util_col], color="#2f855a")
        axes[0].set_ylabel("PV utilization (fraction)")
        observed_max = pd.to_numeric(grouped[util_col], errors="coerce").max()
        axes[0].set_ylim(0, max(1.0, float(observed_max) * 1.05) if np.isfinite(observed_max) else 1.0)
    else:
        axes[0].text(0.5, 0.5, "NA", transform=axes[0].transAxes, ha="center")
    axes[0].set_xticks(x, labels, rotation=35, ha="right")
    axes[0].grid(axis="y", alpha=0.25)
    if curt_col:
        axes[1].bar(x, grouped[curt_col], color="#dd6b20")
        axes[1].set_ylabel("PV curtailment (kWh)")
        axes[1].set_ylim(bottom=0)
    else:
        axes[1].text(0.5, 0.5, "NA", transform=axes[1].transAxes, ha="center")
    axes[1].set_xticks(x, labels, rotation=35, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    _save_figure(fig, path)


def _plot_network_profile(path: Path, title: str, network: pd.DataFrame, value_col: str, ylabel: str) -> None:
    time_col = _time_column(network)
    if network.empty or time_col is None or value_col not in network:
        _unavailable_figure(path, title, f"{value_col} time-series evidence was not supplied")
        return
    data = network.copy()
    data["_time"] = pd.to_datetime(data[time_col], errors="coerce", utc=True)
    data = data.dropna(subset=["_time"])
    group_columns = ["_time"] + (["case"] if "case" in data else [])
    reducer = "min" if "voltage" in value_col else "max"
    grouped = getattr(data.groupby(group_columns, as_index=False)[value_col], reducer)().sort_values("_time")
    fig, ax = _new_figure(title)
    if "case" in grouped:
        for case, group in grouped.groupby("case"):
            ax.plot(group["_time"], group[value_col], label=str(case), lw=1.0)
        ax.legend()
    else:
        ax.plot(grouped["_time"], grouped[value_col], lw=1.0)
    ax.set_xlabel("Time")
    ax.set_ylabel(ylabel)
    values = pd.to_numeric(grouped[value_col], errors="coerce")
    if "voltage" in value_col and values.notna().any():
        ax.set_ylim(min(0.9, float(values.min()) - 0.01), max(1.1, float(values.max()) + 0.01))
    else:
        ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    _save_figure(fig, path)


def _plot_uncertainty(path: Path, forecasts: pd.DataFrame) -> None:
    title = "Forecast uncertainty and correction"
    time_col = _time_column(forecasts)
    pred_col = next((column for column in ("prediction", "predicted") if column in forecasts), None)
    lower_col = next((column for column in ("lower", "lower_bound", "prediction_lower") if column in forecasts), None)
    upper_col = next((column for column in ("upper", "upper_bound", "prediction_upper") if column in forecasts), None)
    safe_col = next((column for column in ("safe_prediction", "guarded_prediction", "corrected_prediction") if column in forecasts), None)
    if forecasts.empty or time_col is None or pred_col is None or (not lower_col and not upper_col and not safe_col):
        _unavailable_figure(path, title, "calibrated bounds or guarded forecasts were not supplied")
        return
    data = forecasts.copy()
    if "horizon_step" in data:
        first = pd.to_numeric(data["horizon_step"], errors="coerce").min()
        data = data[pd.to_numeric(data["horizon_step"], errors="coerce") == first]
    for column in ("microgrid_id", "target"):
        if column in data and data[column].notna().any():
            data = data[data[column] == data[column].dropna().astype(str).sort_values().iloc[0]]
    data["_time"] = pd.to_datetime(data[time_col], errors="coerce", utc=True)
    data = data.dropna(subset=["_time"]).sort_values("_time").head(288)
    fig, ax = _new_figure(title)
    x = data["_time"]
    pred = pd.to_numeric(data[pred_col], errors="coerce")
    ax.plot(x, pred, label="Point forecast", lw=1.2)
    if safe_col:
        ax.plot(x, pd.to_numeric(data[safe_col], errors="coerce"), label="Guarded forecast", lw=1.2)
    if lower_col and upper_col:
        ax.fill_between(
            x,
            pd.to_numeric(data[lower_col], errors="coerce"),
            pd.to_numeric(data[upper_col], errors="coerce"),
            alpha=0.22,
            label="Calibrated interval",
        )
    ax.set_xlabel("Forecast target time")
    ax.set_ylabel("Power (kW)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    _save_figure(fig, path)


def _plot_stress(path: Path, stress: pd.DataFrame) -> None:
    title = "Stress robustness"
    scenario_col = next((column for column in ("stress_name", "stress_scenario", "scenario") if column in stress), None)
    metric_col = next(
        (column for column in ("reliability", "unmet_kwh", "grid_import_kwh", "post_screen_violations") if column in stress),
        None,
    )
    if stress.empty or scenario_col is None or metric_col is None:
        _unavailable_figure(path, title, "stress-scenario metrics were not supplied")
        return
    group_cols = [scenario_col] + (["case"] if "case" in stress else [])
    grouped = stress.groupby(group_cols, as_index=False)[metric_col].mean().sort_values(scenario_col)
    fig, ax = _new_figure(title, figsize=(12, 5.4))
    if "case" in grouped:
        pivot = grouped.pivot(index=scenario_col, columns="case", values=metric_col)
        pivot.plot(kind="bar", ax=ax)
    else:
        ax.bar(grouped[scenario_col].astype(str), grouped[metric_col])
    ax.set_xlabel("Stress scenario")
    ax.set_ylabel(metric_col.replace("_", " "))
    metric_values = pd.to_numeric(grouped[metric_col], errors="coerce")
    if metric_col == "reliability" and metric_values.notna().any():
        ax.set_ylim(0, max(1.0, float(metric_values.max()) * 1.05))
    else:
        ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, path)


def _plot_runtime(path: Path, runtime: pd.DataFrame) -> None:
    title = "Runtime distribution"
    columns = [column for column in runtime if str(column).endswith("runtime_ms")]
    if runtime.empty or not columns:
        _unavailable_figure(path, title, "iteration-level runtime measurements were not supplied")
        return
    values = [pd.to_numeric(runtime[column], errors="coerce").dropna().to_numpy() for column in columns]
    keep = [(column, value) for column, value in zip(columns, values) if len(value)]
    if not keep:
        _unavailable_figure(path, title, "runtime columns contained no measured values")
        return
    fig, ax = _new_figure(title)
    ax.boxplot([value for _, value in keep], tick_labels=[name.replace("_", " ") for name, _ in keep], showfliers=True)
    ax.set_ylabel("Measured runtime (ms)")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, path)


def _plot_blockchain(path: Path, blockchain: pd.DataFrame) -> None:
    title = "Blockchain and Merkle overhead"
    evidence = _research_rows(blockchain)
    time_columns = [
        column for column in (
            "merkle_build_ms",
            "proof_generation_ms",
            "proof_verification_ms",
        ) if column in evidence and pd.to_numeric(evidence[column], errors="coerce").notna().any()
    ]
    if _real_ipfs_present(evidence) and "ipfs_latency_ms" in evidence:
        time_columns.append("ipfs_latency_ms")
    if _real_besu_present(evidence):
        besu_latency = next((column for column in ("besu_latency_ms", "latency_ms") if column in evidence), None)
        if besu_latency:
            time_columns.append(besu_latency)
    gas_available = _real_besu_present(evidence) and "gas_used" in evidence
    if evidence.empty or (not time_columns and not gas_available):
        _unavailable_figure(
            path,
            title,
            "no measured local Merkle or external IPFS/Besu overhead was supplied",
            status=PENDING_EXTERNAL,
        )
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.suptitle(title)
    if time_columns:
        labels = [column.replace("_", " ") for column in time_columns]
        values = [pd.to_numeric(evidence[column], errors="coerce").mean() for column in time_columns]
        axes[0].bar(np.arange(len(values)), values, color="#805ad5")
        axes[0].set_xticks(np.arange(len(values)), labels, rotation=30, ha="right")
        axes[0].set_ylabel("Measured mean latency (ms)")
        axes[0].set_ylim(bottom=0)
        axes[0].grid(axis="y", alpha=0.25)
    else:
        axes[0].axis("off")
        axes[0].text(0.5, 0.5, "Timing evidence NA", ha="center", transform=axes[0].transAxes)
    if gas_available:
        gas = pd.to_numeric(evidence["gas_used"], errors="coerce").dropna()
        axes[1].bar(["Besu receipt"], [gas.mean()], color="#2b6cb0")
        axes[1].set_ylabel("Receipt gasUsed (gas units)")
        axes[1].set_ylim(bottom=0)
        axes[1].grid(axis="y", alpha=0.25)
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, "Besu receipt gas PENDING_EXTERNAL", ha="center", transform=axes[1].transAxes)
    _save_figure(fig, path)


def generate_publication_figures(
    frames: Mapping[str, pd.DataFrame | None],
    case_table: pd.DataFrame,
    figures_dir: Path,
) -> tuple[Path, ...]:
    """Generate all 16 figures, using labelled unavailable panels when needed."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    by_number = {spec.number: figures_dir / spec.filename for spec in FIGURE_SPECS}
    forecasts = _copy_frame(frames, "forecasts")
    if forecasts.empty:
        pv = _copy_frame(frames, "pv_forecast")
        ev = _copy_frame(frames, "ev_forecast")
        forecasts = pd.concat([item for item in (pv, ev) if not item.empty], ignore_index=True) if not pv.empty or not ev.empty else pd.DataFrame()
    intervals = _copy_frame(frames, "intervals")
    network = _copy_frame(frames, "network")
    stress = _copy_frame(frames, "stress")
    runtime = _copy_frame(frames, "runtime")
    blockchain = _copy_frame(frames, "blockchain")

    _draw_flow(
        by_number[1],
        FIGURE_SPECS[0].title,
        ("IoT state", "Causal forecasts", "RHC scheduler", "P2P market", "AC screening", "Meters/settlement", "IPFS/Merkle/Besu"),
        subtitle="Conceptual architecture (not a measured result). Only the first horizon action is executed.",
    )
    _draw_flow(
        by_number[2],
        FIGURE_SPECS[1].title,
        ("State at t", "Forecast t+1…t+H", "Optimize H steps", "Execute step 1", "Observe t+1", "Re-optimize"),
        subtitle="Conceptual receding-horizon control sequence; future operational observations are not exposed at origin t.",
    )
    _plot_forecast(by_number[3], FIGURE_SPECS[2].title, forecasts, "pv")
    _plot_forecast(by_number[4], FIGURE_SPECS[3].title, forecasts, "ev")
    _plot_origin_horizon(by_number[5], forecasts)
    _plot_charging(by_number[6], intervals)
    _bar_from_case(by_number[7], FIGURE_SPECS[6].title, case_table, ("grid_import_kwh",), "Grid import (kWh)")
    _plot_pv(by_number[8], case_table)
    _bar_from_case(
        by_number[9],
        FIGURE_SPECS[8].title,
        case_table,
        ("p2p_sent_kwh", "p2p_delivered_kwh", "i2r_loss_kwh"),
        "Energy (kWh)",
    )
    _plot_network_profile(by_number[10], FIGURE_SPECS[9].title, network, "post_min_voltage_pu", "Minimum voltage (p.u.)")
    _plot_network_profile(by_number[11], FIGURE_SPECS[10].title, network, "post_max_current_a", "Maximum current (A)")
    _plot_uncertainty(by_number[12], forecasts)
    _plot_stress(by_number[13], stress)
    _plot_runtime(by_number[14], runtime)
    _plot_blockchain(by_number[15], blockchain)

    external = []
    iot = _copy_frame(frames, "iot")
    external.append("MQTT: available" if _real_mqtt_present(iot) else "MQTT: pending")
    external.append("IPFS: available" if _real_ipfs_present(blockchain) else "IPFS: pending")
    external.append("Besu: available" if _real_besu_present(blockchain) else "Besu: pending")
    _draw_flow(
        by_number[16],
        FIGURE_SPECS[15].title,
        ("Forecast", "Schedule", "Approved trade", "Meter delivery", "Settlement", "Canonical evidence", "Merkle proof", "External anchor"),
        subtitle="Conceptual audit path. Runtime evidence status — " + "; ".join(external) + ".",
    )
    return tuple(by_number[number] for number in sorted(by_number))


def _truthy(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "pass", "passed", "success", "verified"})


def _valid_cid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    if re.fullmatch(r"Qm[1-9A-HJ-NP-Za-km-z]{44}", value):
        return True
    return bool(re.fullmatch(r"b[a-z2-7]{20,}", value))


def _research_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    if "is_research_evidence" in frame:
        return frame[_truthy(frame["is_research_evidence"])].copy()
    classification = frame.get("input_classification", frame.get("classification", pd.Series(index=frame.index, dtype=object)))
    if len(classification):
        fixture = classification.astype(str).str.lower().str.contains("fixture|self.test", regex=True)
        return frame.loc[~fixture].copy()
    return frame


def _real_mqtt_present(frame: pd.DataFrame) -> bool:
    frame = _research_rows(frame)
    if frame.empty or "is_real_mqtt" not in frame:
        return False
    real = _truthy(frame["is_real_mqtt"])
    status = frame.get("status", pd.Series("success", index=frame.index)).astype(str).str.lower().eq("success")
    transport = frame.get("transport", pd.Series("mqtt", index=frame.index)).astype(str).str.lower().str.contains("mqtt")
    return bool((real & status & transport).any())


def _blockchain_batch_contract(
    frame: pd.DataFrame,
) -> tuple[str, pd.DataFrame, str]:
    """Validate the Stage-10 envelope before accepting external batch evidence.

    The flattened reporting frame also contains local benchmark rows.  External
    claims must cover every declared ``audit_batch`` row and must be tied to one
    successful top-level Stage-10 outcome; a single good row cannot upgrade a
    partial or internally failed run.
    """

    research = _research_rows(frame)
    if research.empty:
        return "missing", research, "no research blockchain stage evidence"
    if "status" not in research:
        return "missing", pd.DataFrame(), "top-level blockchain stage status was not supplied"
    statuses = set(research["status"].dropna().astype(str).str.strip())
    if len(statuses) != 1:
        return "invalid", pd.DataFrame(), "blockchain rows do not share one top-level stage status"
    stage_status = next(iter(statuses))
    if stage_status not in {"success_local_merkle", "external_service_unavailable"}:
        return "invalid", pd.DataFrame(), f"invalid top-level blockchain stage status={stage_status!r}"
    if "record_type" not in research:
        return "missing", pd.DataFrame(), "typed audit-batch rows were not supplied"
    batches = research.loc[research["record_type"].astype(str).eq("audit_batch")].copy()
    required = {
        "batch_index",
        "batch_count",
        "record_count",
        "proofs_verified",
        "audit_replay_verified",
    }
    if batches.empty or not required.issubset(batches.columns):
        missing = sorted(required - set(batches.columns))
        reason = "no audit-batch rows were supplied"
        if missing:
            reason += "; missing fields: " + ", ".join(missing)
        return "invalid", batches, reason
    batch_indices = pd.to_numeric(batches["batch_index"], errors="coerce")
    declared_batch_count = pd.to_numeric(batches["batch_count"], errors="coerce")
    batch_record_counts = pd.to_numeric(batches["record_count"], errors="coerce")
    coverage_ok = bool(
        batch_indices.notna().all()
        and not batch_indices.duplicated().any()
        and set(batch_indices.astype(int)) == set(range(len(batches)))
        and declared_batch_count.notna().all()
        and declared_batch_count.eq(len(batches)).all()
        and batch_record_counts.notna().all()
        and batch_record_counts.gt(0).all()
        and batches["proofs_verified"].notna().all()
        and _truthy(batches["proofs_verified"]).all()
        and research["audit_replay_verified"].notna().all()
        and _truthy(research["audit_replay_verified"]).all()
    )
    if not coverage_ok:
        return "invalid", batches, "declared blockchain batch/record coverage or local replay/proofs are inconsistent"
    state = "success" if stage_status == "success_local_merkle" else "external_unavailable"
    return state, batches, f"validated {len(batches)} declared audit batches under status={stage_status}"


def _real_ipfs_present(frame: pd.DataFrame) -> bool:
    state, batches, _ = _blockchain_batch_contract(frame)
    if state != "success" or "ipfs_cid" not in batches or "ipfs_status" not in batches:
        return False
    status = batches["ipfs_status"].astype(str).str.lower().eq("success")
    valid = batches["ipfs_cid"].map(_valid_cid)
    return bool(len(batches) and (status & valid).all())


def _real_besu_present(frame: pd.DataFrame) -> bool:
    state, frame, _ = _blockchain_batch_contract(frame)
    required = {"gas_used", "transaction_hash", "successful_besu_transactions"}
    if state != "success" or frame.empty or not required.issubset(frame.columns):
        return False
    latency_col = next((column for column in ("besu_latency_ms", "latency_ms") if column in frame), None)
    if latency_col is None:
        return False
    gas = pd.to_numeric(frame["gas_used"], errors="coerce")
    latency = pd.to_numeric(frame[latency_col], errors="coerce")
    transaction = frame["transaction_hash"].astype(str).str.match(r"^0x[0-9a-fA-F]{64}$")
    status_col = frame.get("besu_status", frame.get("status", pd.Series("", index=frame.index)))
    receipt_ok = status_col.astype(str).str.lower().str.contains("success|confirm|receipt|anchored|status_1", regex=True)
    block_ok = pd.to_numeric(frame.get("block_number", pd.Series(np.nan, index=frame.index)), errors="coerce").notna()
    successful_count = pd.to_numeric(
        frame["successful_besu_transactions"], errors="coerce"
    )
    return bool(
        len(frame)
        and successful_count.notna().all()
        and successful_count.eq(len(frame)).all()
        and ((gas > 0) & (latency >= 0) & transaction & receipt_ok & block_ok).all()
    )


def _gate_row(gate_id: int, status: str, evidence: str, result_file: str = "NA") -> dict[str, Any]:
    if status not in GATE_STATUSES:
        raise ValueError(f"invalid acceptance-gate status: {status}")
    return {
        "gate_id": gate_id,
        "gate": GATE_NAMES[gate_id],
        "status": status,
        "evidence": evidence,
        "result_file": result_file,
    }


def _metadata_boolean(metadata: Mapping[str, Any], key: str) -> bool | None:
    value = metadata.get(key)
    return bool(value) if isinstance(value, (bool, np.bool_)) else None


def _trade_conservation_audit(
    network: pd.DataFrame,
    settlement: pd.DataFrame,
    intervals: pd.DataFrame,
    tolerance: float,
) -> tuple[str, str]:
    """Validate market bounds and the approved-trade handoff to settlement."""

    required_network = {
        "network_record_type",
        "trade_id",
        "timestamp",
        "case",
        "proposed_kwh",
        "approved_sent_kwh",
        "seller_id",
        "buyer_id",
    }
    required_settlement = {
        "trade_id", "timestamp", "case", "sent_kwh", "seller_id", "buyer_id"
    }
    required_intervals = {
        "timestamp",
        "case",
        "pretrade_surplus_kwh",
        "pretrade_deficit_kwh",
        "microgrid_id",
    }
    missing = sorted(
        (required_network - set(network.columns))
        | (required_settlement - set(settlement.columns))
        | (required_intervals - set(intervals.columns))
    )
    if missing:
        return "NOT_EVALUATED", "trade-conservation fields missing: " + ", ".join(missing)

    trades = network.loc[network["network_record_type"].astype(str).eq("trade")].copy()
    if trades.empty:
        return "NOT_EVALUATED", "no bilateral trade rows were supplied"
    delivery = settlement.copy()
    operation = intervals.copy()
    for frame in (trades, delivery, operation):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)

    proposed = pd.to_numeric(trades["proposed_kwh"], errors="coerce")
    approved = pd.to_numeric(trades["approved_sent_kwh"], errors="coerce")
    sent = pd.to_numeric(delivery["sent_kwh"], errors="coerce")
    finite = proposed.notna().all() and approved.notna().all() and sent.notna().all()
    nonnegative = bool(
        finite
        and proposed.ge(-tolerance).all()
        and approved.ge(-tolerance).all()
        and sent.ge(-tolerance).all()
    )
    approval_excess = float((approved - proposed).max()) if finite else math.nan

    identity_keys = [
        column
        for column in (
            "scenario_id", "seed", "case", "timestamp", "trade_id", "seller_id", "buyer_id"
        )
        if column in trades and column in delivery
    ]
    if not {"case", "timestamp", "trade_id", "seller_id", "buyer_id"}.issubset(identity_keys):
        return "NOT_EVALUATED", "trade/settlement identity keys were not supplied"
    left = trades[identity_keys + ["approved_sent_kwh"]].copy()
    right = delivery[identity_keys + ["sent_kwh"]].copy()
    try:
        linked = left.merge(
            right,
            on=identity_keys,
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
    except pd.errors.MergeError:
        return "FAIL", "trade identifiers are not one-to-one across network and settlement evidence"
    complete_link = bool(len(linked) and linked["_merge"].eq("both").all())
    linked_error = (
        pd.to_numeric(linked["approved_sent_kwh"], errors="coerce")
        - pd.to_numeric(linked["sent_kwh"], errors="coerce")
    ).abs()
    max_link_error = float(linked_error.max()) if linked_error.notna().all() and len(linked_error) else math.nan

    interval_keys = [
        column
        for column in ("scenario_id", "seed", "case", "timestamp")
        if column in trades and column in operation
    ]
    if not {"case", "timestamp"}.issubset(interval_keys):
        return "NOT_EVALUATED", "trade/operating-state interval keys were not supplied"
    seller_proposed = trades.groupby(
        interval_keys + ["seller_id"], as_index=False, dropna=False
    ).agg(proposed_kwh=("proposed_kwh", "sum"))
    seller_available = operation.groupby(
        interval_keys + ["microgrid_id"], as_index=False, dropna=False
    ).agg(available_surplus_kwh=("pretrade_surplus_kwh", "sum"))
    seller_available = seller_available.rename(columns={"microgrid_id": "seller_id"})
    seller_bounds = seller_proposed.merge(
        seller_available,
        on=interval_keys + ["seller_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    buyer_proposed = trades.groupby(
        interval_keys + ["buyer_id"], as_index=False, dropna=False
    ).agg(proposed_kwh=("proposed_kwh", "sum"))
    buyer_available = operation.groupby(
        interval_keys + ["microgrid_id"], as_index=False, dropna=False
    ).agg(buyer_deficit_kwh=("pretrade_deficit_kwh", "sum"))
    buyer_available = buyer_available.rename(columns={"microgrid_id": "buyer_id"})
    buyer_bounds = buyer_proposed.merge(
        buyer_available,
        on=interval_keys + ["buyer_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    seller_numeric = seller_bounds[["proposed_kwh", "available_surplus_kwh"]].apply(
        pd.to_numeric, errors="coerce"
    )
    buyer_numeric = buyer_bounds[["proposed_kwh", "buyer_deficit_kwh"]].apply(
        pd.to_numeric, errors="coerce"
    )
    finite_bounds = bool(
        seller_bounds["_merge"].eq("both").all()
        and buyer_bounds["_merge"].eq("both").all()
        and seller_numeric.notna().all().all()
        and buyer_numeric.notna().all().all()
        and trades["seller_id"].astype(str).str.strip().ne("").all()
        and trades["buyer_id"].astype(str).str.strip().ne("").all()
    )
    supply_excess = (
        float((seller_numeric["proposed_kwh"] - seller_numeric["available_surplus_kwh"]).max())
        if finite_bounds else math.nan
    )
    demand_excess = (
        float((buyer_numeric["proposed_kwh"] - buyer_numeric["buyer_deficit_kwh"]).max())
        if finite_bounds else math.nan
    )
    passed = bool(
        nonnegative
        and approval_excess <= tolerance
        and complete_link
        and np.isfinite(max_link_error)
        and max_link_error <= tolerance
        and finite_bounds
        and supply_excess <= tolerance
        and demand_excess <= tolerance
    )
    evidence = (
        f"trade rows={len(trades)}; max approved-proposed={approval_excess:.12g} kWh; "
        f"max settlement sent-approved error={max_link_error:.12g} kWh; "
        f"max proposed-supply excess={supply_excess:.12g} kWh; "
        f"max proposed-demand excess={demand_excess:.12g} kWh"
    )
    return ("PASS" if passed else "FAIL"), evidence


def _statistics_audit(frame: pd.DataFrame) -> tuple[str, str]:
    expected_metrics = {
        "grid_import_kwh",
        "grid_energy_cost",
        "pv_utilization",
        "curtailment_kwh",
        "peak_grid_kw",
        "p2p_delivered_kwh",
        "reliability",
        "deadline_completion_rate",
    }
    required = {
        "case_a",
        "case_b",
        "metric",
        "matched_units",
        "a_mean",
        "b_mean",
        "paired_difference_mean_b_minus_a",
        "paired_difference_std",
        "paired_difference_median",
        "ci95_low",
        "ci95_high",
        "wilcoxon_p",
        "holm_adjusted_p",
        "rank_biserial_effect",
        "comparison_feasibility_gate",
        "claim_eligibility",
        "statistical_unit",
        "data_classification",
        "distinct_seed_count",
        "distinct_scenario_count",
        "replicate_scope",
        "configured_seed_count",
        "configured_seed_coverage_complete",
    }
    if frame.empty:
        return "NOT_EVALUATED", "matched statistical comparison not supplied"
    missing = sorted(required - set(frame.columns))
    if missing:
        return "NOT_EVALUATED", "required statistical fields missing: " + ", ".join(missing)
    numeric_columns = [
        "matched_units",
        "a_mean",
        "b_mean",
        "paired_difference_mean_b_minus_a",
        "paired_difference_std",
        "paired_difference_median",
        "ci95_low",
        "ci95_high",
        "wilcoxon_p",
        "holm_adjusted_p",
        "rank_biserial_effect",
        "distinct_seed_count",
        "distinct_scenario_count",
        "configured_seed_count",
    ]
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    paired_case = frame["case_a"].astype(str).eq("C1_REACTIVE_P2P") & frame["case_b"].astype(str).eq("C4_PROPOSED")
    metric_present = frame["metric"].astype(str).str.strip().ne("") & ~frame["metric"].duplicated(keep=False)
    units_ok = numeric["matched_units"].ge(2)
    replicates_ok = (
        numeric["distinct_seed_count"].ge(2)
        & numeric["distinct_scenario_count"].ge(2)
        & numeric["distinct_seed_count"].eq(numeric["configured_seed_count"])
        & _truthy(frame["configured_seed_coverage_complete"])
    )
    finite = np.isfinite(numeric.to_numpy(float)).all()
    p_ok = numeric["wilcoxon_p"].between(0.0, 1.0) & numeric["holm_adjusted_p"].between(0.0, 1.0)
    effect_ok = numeric["rank_biserial_effect"].between(-1.0, 1.0)
    ci_ok = numeric["ci95_low"].le(numeric["ci95_high"])
    feasibility_values = frame["comparison_feasibility_gate"].astype(str).str.strip().str.casefold()
    feasibility_present = feasibility_values.isin(
        {"true", "false", "1", "0", "yes", "no", "pass", "fail"}
    )
    eligibility = frame["claim_eligibility"].astype(str).str.strip()
    eligibility_present = eligibility.eq("ELIGIBLE") | eligibility.str.startswith("INELIGIBLE_")
    unit_present = frame["statistical_unit"].astype(str).eq(
        "matched_day_within_scenario_and_seed"
    )
    classification_present = frame["data_classification"].astype(str).str.strip().ne("")
    replicate_scope_present = frame["replicate_scope"].astype(str).eq(
        "unperturbed_normal_stress_scenario_across_configured_seeds"
    )
    difference_ok = np.isclose(
        numeric["b_mean"] - numeric["a_mean"],
        numeric["paired_difference_mean_b_minus_a"],
        rtol=1e-10,
        atol=1e-12,
    )
    ci_contains_mean = numeric["ci95_low"].le(
        numeric["paired_difference_mean_b_minus_a"]
    ) & numeric["ci95_high"].ge(numeric["paired_difference_mean_b_minus_a"])
    holm_valid = numeric["holm_adjusted_p"].ge(numeric["wilcoxon_p"] - 1e-15)
    ordered = frame.assign(_p=numeric["wilcoxon_p"], _adjusted=numeric["holm_adjusted_p"]).sort_values(
        "_p", kind="stable"
    )
    running = 0.0
    recomputed_holm: dict[object, float] = {}
    hypotheses = len(ordered)
    for rank, (index, row) in enumerate(ordered.iterrows()):
        running = max(running, min(1.0, float(row["_p"]) * (hypotheses - rank)))
        recomputed_holm[index] = running
    holm_recomputed_ok = all(
        np.isclose(
            float(numeric.loc[index, "holm_adjusted_p"]),
            recomputed_holm[index],
            rtol=1e-12,
            atol=1e-15,
        )
        for index in frame.index
    )
    metric_set_complete = set(frame["metric"].astype(str)) == expected_metrics
    passed = bool(
        len(frame)
        and finite
        and paired_case.all()
        and metric_present.all()
        and units_ok.all()
        and replicates_ok.all()
        and p_ok.all()
        and effect_ok.all()
        and ci_ok.all()
        and feasibility_present.all()
        and eligibility_present.all()
        and unit_present.all()
        and classification_present.all()
        and replicate_scope_present.all()
        and difference_ok.all()
        and ci_contains_mean.all()
        and holm_valid.all()
        and holm_recomputed_ok
        and metric_set_complete
    )
    evidence = (
        f"paired rows={len(frame)}; minimum matched units={numeric['matched_units'].min():.12g}; "
        f"minimum seeds={numeric['distinct_seed_count'].min():.12g}; "
        f"required fields complete={finite}; C1-C4 pairing={bool(paired_case.all())}; "
        f"configured seed coverage={bool(replicates_ok.all())}; "
        f"required metrics={metric_set_complete}; Holm recomputed={holm_recomputed_ok}"
    )
    return ("PASS" if passed else "FAIL"), evidence


def evaluate_acceptance_gates(
    frames: Mapping[str, pd.DataFrame | None],
    *,
    metadata: Mapping[str, Any] | None = None,
    generated_paths: Mapping[str, Path] | None = None,
) -> pd.DataFrame:
    """Evaluate only gates supported by supplied or locally verifiable evidence.

    Complex method assertions (causality, oracle equivalence, and the absence of
    fabrication) require explicit test/audit metadata; they are not inferred from
    a favorable result table.
    """

    meta = dict(metadata or {})
    repo_root = Path(meta.get("repo_root", Path.cwd())).resolve()
    tolerance = float(meta.get("energy_tolerance_kwh", 1e-8))
    rows: dict[int, dict[str, Any]] = {}

    archive = repo_root / "archive" / "prototype_v0"
    archive_ok = archive.is_dir() and any(path.is_file() for path in archive.rglob("*"))
    rows[1] = _gate_row(1, "PASS" if archive_ok else "FAIL", str(archive) if archive_ok else "archive/prototype_v0 is absent or empty")

    dataset = _copy_frame(frames, "dataset_statistics")
    dataset_ok = not dataset.empty and {"path", "sha256", "status"}.issubset(dataset.columns)
    explicit = _metadata_boolean(meta, "dataset_audit_complete")
    dataset_ok = explicit if explicit is not None else dataset_ok
    rows[2] = _gate_row(2, "PASS" if dataset_ok else "NOT_EVALUATED", "audited inventory with path/hash/status supplied" if dataset_ok else "complete dataset-audit evidence not supplied", "results/final/dataset_inventory.csv")

    pinned = (repo_root / "requirements.lock").is_file() or (repo_root / "poetry.lock").is_file()
    rows[3] = _gate_row(3, "PASS" if pinned else "FAIL", "dependency lock found" if pinned else "dependency lock not found")

    cases = _copy_frame(frames, "case_metrics")
    requested_col = next((column for column in ("requested_kwh", "requested_energy_kwh") if column in cases), None)
    requested = pd.to_numeric(cases[requested_col], errors="coerce") if requested_col else pd.Series(dtype=float)
    expected_cases = tuple(meta.get("matched_case_names", REQUIRED_CASES[:7]))
    available_names = set(cases.get("case", pd.Series(dtype=object)).dropna().astype(str))
    missing_expected = [name for name in expected_cases if name not in available_names]
    same_demand = (
        len(cases) == len(expected_cases)
        and len(requested) == len(expected_cases)
        and requested.notna().all()
        and np.isfinite(requested.to_numpy(float)).all()
        and not missing_expected
        and float(requested.max() - requested.min()) <= tolerance
    )
    if missing_expected:
        demand_status = "NOT_EVALUATED"
        demand_evidence = "missing matched cases: " + ", ".join(missing_expected)
    elif len(requested) == len(expected_cases) and requested.notna().all():
        demand_range = float(requested.max() - requested.min())
        demand_status = "PASS" if demand_range <= tolerance else "FAIL"
        demand_evidence = f"requested-energy range={demand_range:.12g} kWh across {len(expected_cases)} expected cases"
    else:
        demand_status = "NOT_EVALUATED"
        demand_evidence = "matched case requested-energy values not supplied"
    rows[4] = _gate_row(4, demand_status, demand_evidence, "results/tables/Table_05_case_comparison.csv")

    for gate_id, key in ((5, "boundary_sessions_handled"), (7, "ev_forecast_causal_effect"), (8, "genuine_receding_horizon")):
        value = _metadata_boolean(meta, key)
        detail = str(meta.get(f"{key}_evidence", "")).strip()
        evidence = (
            f"evidence-derived audit {key}={value}" + (f"; {detail}" if detail else "")
            if value is not None
            else f"evidence-derived audit {key} not supplied"
        )
        rows[gate_id] = _gate_row(gate_id, "PASS" if value is True else ("FAIL" if value is False else "NOT_EVALUATED"), evidence)

    future_flag = _metadata_boolean(meta, "no_future_leakage")
    causal_test = _metadata_boolean(meta, "causal_history_partition_test_passed")
    scenario_verified = _metadata_boolean(meta, "forecast_scenario_metadata_verified")
    actual_policy = str(meta.get("forecast_history_policy", "")).strip()
    expected_policy = str(meta.get("expected_forecast_history_policy", "")).strip()
    policy_matches = bool(actual_policy and expected_policy and actual_policy == expected_policy)
    causal_parts = {
        "origin_and_feature_audit": future_flag,
        "causal_history_partition_test": causal_test,
        "forecast_scenario_metadata": scenario_verified,
    }
    if any(value is None for value in causal_parts.values()) or not actual_policy or not expected_policy:
        missing = [name for name, value in causal_parts.items() if value is None]
        if not actual_policy or not expected_policy:
            missing.append("history_policy")
        rows[6] = _gate_row(
            6,
            "NOT_EVALUATED",
            "causal forecast audit incomplete: " + ", ".join(missing),
        )
    else:
        causal_ok = bool(all(causal_parts.values()) and policy_matches)
        detail = str(meta.get("no_future_leakage_evidence", "")).strip()
        rows[6] = _gate_row(
            6,
            "PASS" if causal_ok else "FAIL",
            (
                f"origin/features={future_flag}; partition test={causal_test}; "
                f"forecast/scenario metadata={scenario_verified}; policy={actual_policy!r}; "
                f"expected policy match={policy_matches}"
                + (f"; {detail}" if detail else "")
            ),
        )

    case_name = cases.get("case", pd.Series(index=cases.index, dtype=object)).astype(str)
    reactive = cases[case_name.eq("C1_REACTIVE_P2P")]
    proposed = cases[case_name.eq("C4_PROPOSED")]
    served_col = next((column for column in ("served_kwh", "served_energy_kwh") if column in cases), None)
    if same_demand and served_col and not reactive.empty and not proposed.empty:
        reactive_served = pd.to_numeric(reactive[served_col], errors="coerce").mean()
        proposed_served = pd.to_numeric(proposed[served_col], errors="coerce").mean()
        gate_columns = [
            column
            for column in ("reliability_gate", "deadline_gate", "feasible_gate")
            if column in cases
        ]
        gates_present = len(gate_columns) == 3
        eligible_rows = pd.concat([reactive, proposed], ignore_index=True)
        gates_pass = bool(
            gates_present
            and all(_truthy(eligible_rows[column]).all() for column in gate_columns)
            and all(eligible_rows[column].notna().all() for column in gate_columns)
        )
        service_ok = bool(
            np.isfinite(reactive_served)
            and np.isfinite(proposed_served)
            and proposed_served + tolerance >= reactive_served
            and gates_pass
        )
        evidence = f"C4 served={proposed_served:.12g} kWh; C1 served={reactive_served:.12g} kWh; identical demand={same_demand}; reliability/deadline/feasible gates={gates_pass}"
        rows[9] = _gate_row(9, "PASS" if service_ok else "FAIL", evidence, "results/tables/Table_05_case_comparison.csv")
    else:
        rows[9] = _gate_row(9, "NOT_EVALUATED", "matched C1/C4 requested and served energy were not supplied")

    raw_sessions = _copy_frame(frames, "sessions")
    intervals = _copy_frame(frames, "intervals")
    network = _copy_frame(frames, "network")
    session_required = {
        "case", "requested_energy_kwh", "served_energy_kwh", "unmet_energy_kwh"
    }
    interval_pv_column = next(
        (column for column in ("pv_used_kwh", "local_pv_used_kwh") if column in intervals),
        None,
    )
    interval_required = {"case", "timestamp", "scheduled_kwh", "grid_import_kwh"}
    raw_complete = bool(
        not raw_sessions.empty
        and session_required.issubset(raw_sessions.columns)
        and not intervals.empty
        and interval_pv_column
        and interval_required.issubset(intervals.columns)
    )
    if raw_complete:
        session_numeric = raw_sessions[
            ["requested_energy_kwh", "served_energy_kwh", "unmet_energy_kwh"]
        ].apply(pd.to_numeric, errors="coerce")
        session_case_complete = set(raw_sessions["case"].astype(str)) == set(expected_cases)
        session_group = pd.concat(
            [raw_sessions[["case"]].reset_index(drop=True), session_numeric.reset_index(drop=True)],
            axis=1,
        ).groupby("case", as_index=False).sum()
        session_residual = (
            session_group["requested_energy_kwh"]
            - session_group["served_energy_kwh"]
            - session_group["unmet_energy_kwh"]
        ).abs()

        ledger = intervals.copy()
        ledger["timestamp"] = pd.to_datetime(ledger["timestamp"], errors="coerce", utc=True)
        ledger_numeric = ledger[["scheduled_kwh", "grid_import_kwh", interval_pv_column]].apply(
            pd.to_numeric, errors="coerce"
        )
        ledger[["scheduled_kwh", "grid_import_kwh", interval_pv_column]] = ledger_numeric
        ledger_keys = [
            column for column in ("scenario_id", "seed", "case", "timestamp") if column in ledger
        ]
        ledger_group = ledger.groupby(ledger_keys, as_index=False, dropna=False).agg(
            scheduled_kwh=("scheduled_kwh", "sum"),
            grid_import_kwh=("grid_import_kwh", "sum"),
            pv_used_kwh=(interval_pv_column, "sum"),
        )
        trades = network.loc[
            network.get("network_record_type", pd.Series("", index=network.index))
            .astype(str)
            .eq("trade")
        ].copy()
        if not trades.empty and "loss_kwh" in trades:
            trades["timestamp"] = pd.to_datetime(trades["timestamp"], errors="coerce", utc=True)
            loss_keys = [column for column in ledger_keys if column in trades]
            losses = trades.groupby(loss_keys, as_index=False, dropna=False).agg(
                transaction_loss_kwh=("loss_kwh", lambda values: pd.to_numeric(values, errors="coerce").sum(min_count=1))
            )
            ledger_group = ledger_group.merge(
                losses,
                on=loss_keys,
                how="left",
                validate="one_to_one",
            )
        else:
            ledger_group["transaction_loss_kwh"] = 0.0
        ledger_group["transaction_loss_kwh"] = ledger_group["transaction_loss_kwh"].fillna(0.0)
        ledger_residual = (
            ledger_group["pv_used_kwh"]
            + ledger_group["grid_import_kwh"]
            - ledger_group["scheduled_kwh"]
            - ledger_group["transaction_loss_kwh"]
        ).abs()

        expected_physical_cases = {case for case in expected_cases if case != "C5_NO_AC"}
        states = network.loc[
            network.get("network_record_type", pd.Series("", index=network.index))
            .astype(str)
            .eq("interval_state")
        ].copy()
        physical_complete = bool(
            not states.empty
            and {"network_screening_executed", "post_power_balance_residual_kwh"}.issubset(states.columns)
        )
        maximum_physical = math.nan
        if physical_complete:
            states["timestamp"] = pd.to_datetime(states["timestamp"], errors="coerce", utc=True)
            state_keys = [column for column in ledger_keys if column in states]
            expected_state_keys = ledger_group.loc[
                ledger_group["case"].astype(str).isin(expected_physical_cases), state_keys
            ].drop_duplicates()
            observed_states = states.loc[
                states["case"].astype(str).isin(expected_physical_cases)
                & _truthy(states["network_screening_executed"]), state_keys + ["post_power_balance_residual_kwh"]
            ].copy()
            state_coverage = expected_state_keys.merge(
                observed_states[state_keys],
                on=state_keys,
                how="outer",
                indicator=True,
            )
            physical_values = pd.to_numeric(
                observed_states["post_power_balance_residual_kwh"], errors="coerce"
            ).abs()
            physical_complete = bool(
                len(expected_state_keys)
                and not observed_states.duplicated(state_keys).any()
                and state_coverage["_merge"].eq("both").all()
                and physical_values.notna().all()
                and np.isfinite(physical_values).all()
            )
            maximum_physical = float(physical_values.max()) if physical_complete else math.nan
        complete = bool(
            session_case_complete
            and session_numeric.notna().all().all()
            and np.isfinite(session_numeric.to_numpy(float)).all()
            and set(ledger_group["case"].astype(str)) == set(expected_cases)
            and ledger_group[["scheduled_kwh", "grid_import_kwh", "pv_used_kwh", "transaction_loss_kwh"]].notna().all().all()
            and physical_complete
        )
        maximum_session = float(session_residual.max()) if complete else math.nan
        maximum_interval = float(ledger_residual.max()) if complete else math.nan
        interval_tolerance = float(meta.get("interval_energy_tolerance_kwh", 1e-6))
        passed = bool(
            complete
            and maximum_session <= tolerance
            and maximum_interval <= interval_tolerance
            and maximum_physical <= interval_tolerance
        )
        rows[10] = _gate_row(
            10,
            "PASS" if passed else "FAIL",
            (
                f"raw evidence recomputed; complete={complete}; maximum session identity error="
                f"{maximum_session:.12g} kWh; maximum interval ledger error={maximum_interval:.12g} kWh; "
                f"maximum solved feeder residual={maximum_physical:.12g} kWh"
            ),
            "results/tables/Table_05_case_comparison.csv",
        )
    else:
        rows[10] = _gate_row(
            10,
            "NOT_EVALUATED",
            "raw session, interval ledger, and solved feeder evidence are required for recomputation",
        )

    settlement = _copy_frame(frames, "settlement")
    sent_col = next((column for column in ("sent_kwh", "approved_sent_kwh", "network_approved_kwh") if column in settlement), None)
    received_col = next((column for column in ("received_kwh", "delivered_kwh") if column in settlement), None)
    loss_col = next((column for column in ("loss_kwh", "i2r_loss_kwh") if column in settlement), None)
    trade_tolerance = float(meta.get("trade_energy_tolerance_kwh", max(tolerance, 1e-6)))
    trade_status, trade_evidence = _trade_conservation_audit(
        _copy_frame(frames, "network"), settlement, intervals, trade_tolerance
    )
    rows[11] = _gate_row(
        11,
        trade_status,
        trade_evidence,
        "results/tables/Table_07_loss_settlement.csv",
    )

    if sent_col and received_col and loss_col and not settlement.empty:
        sent = pd.to_numeric(settlement[sent_col], errors="coerce")
        received = pd.to_numeric(settlement[received_col], errors="coerce")
        loss = pd.to_numeric(settlement[loss_col], errors="coerce")
        valid = sent.notna() & received.notna() & loss.notna()
        max_error = (sent[valid] - received[valid] - loss[valid]).abs().max() if valid.any() else math.nan
        nonnegative = bool(
            valid.all()
            and sent.ge(-tolerance).all()
            and received.ge(-tolerance).all()
            and loss.ge(-tolerance).all()
        )
        network_trades = network.loc[
            network.get("network_record_type", pd.Series("", index=network.index))
            .astype(str)
            .eq("trade")
        ].copy()
        link_keys = [
            column
            for column in ("scenario_id", "seed", "case", "timestamp", "trade_id")
            if column in network_trades and column in settlement
        ]
        link_complete = False
        network_link_error = math.nan
        if (
            {"case", "timestamp", "trade_id"}.issubset(link_keys)
            and {"received_kwh", "loss_kwh"}.issubset(network_trades.columns)
        ):
            left = network_trades[link_keys + ["received_kwh", "loss_kwh"]].copy()
            right = settlement[link_keys + [received_col, loss_col]].copy()
            left = left.rename(
                columns={
                    "received_kwh": "received_kwh_network",
                    "loss_kwh": "loss_kwh_network",
                }
            )
            right = right.rename(
                columns={
                    received_col: "received_kwh_settlement",
                    loss_col: "loss_kwh_settlement",
                }
            )
            try:
                linked = left.merge(
                    right,
                    on=link_keys,
                    how="outer",
                    validate="one_to_one",
                    indicator=True,
                )
                link_errors = pd.concat(
                    [
                        (
                            pd.to_numeric(linked["received_kwh_network"], errors="coerce")
                            - pd.to_numeric(linked["received_kwh_settlement"], errors="coerce")
                        ).abs(),
                        (
                            pd.to_numeric(linked["loss_kwh_network"], errors="coerce")
                            - pd.to_numeric(linked["loss_kwh_settlement"], errors="coerce")
                        ).abs(),
                    ],
                    ignore_index=True,
                )
                link_complete = bool(
                    len(linked)
                    and linked["_merge"].eq("both").all()
                    and link_errors.notna().all()
                )
                network_link_error = float(link_errors.max()) if link_complete else math.nan
            except pd.errors.MergeError:
                link_complete = False
        status = "PASS" if (
            np.isfinite(max_error)
            and max_error <= tolerance
            and nonnegative
            and link_complete
            and np.isfinite(network_link_error)
            and network_link_error <= trade_tolerance
        ) else "FAIL"
        evidence = (
            f"maximum per-trade sent-received-loss error={max_error:.12g} kWh; "
            f"maximum network-to-settlement received/loss error={network_link_error:.12g} kWh"
            if np.isfinite(max_error)
            else "no finite trade identity rows"
        )
        rows[12] = _gate_row(12, status, evidence, "results/tables/Table_07_loss_settlement.csv")
    else:
        rows[12] = _gate_row(12, "NOT_EVALUATED", "physical loss-identity evidence was not supplied")

    if {"network_record_type", "network_screening_executed"}.issubset(network.columns):
        network_gate_view = network.loc[
            network["network_record_type"].astype(str).eq("interval_state")
            & _truthy(network["network_screening_executed"])
        ].copy()
    else:
        network_gate_view = pd.DataFrame()
    expected_network_cases = {
        case for case in expected_cases if case != "C5_NO_AC"
    }
    interval_keys = [
        column for column in ("scenario_id", "seed", "case", "timestamp")
        if column in intervals and column in network_gate_view
    ]
    expected_screened_intervals = (
        intervals.loc[intervals.get("case", pd.Series("", index=intervals.index)).isin(expected_network_cases), interval_keys]
        .drop_duplicates()
        if interval_keys and not intervals.empty
        else pd.DataFrame()
    )
    observed_screened_intervals = (
        network_gate_view[interval_keys].drop_duplicates()
        if interval_keys and not network_gate_view.empty
        else pd.DataFrame()
    )
    if not expected_screened_intervals.empty:
        coverage = expected_screened_intervals.merge(
            observed_screened_intervals,
            on=interval_keys,
            how="outer",
            indicator=True,
        )
        complete_network_coverage = bool(coverage["_merge"].eq("both").all())
    else:
        complete_network_coverage = False
    for gate_id, column, label in (
        (13, "post_voltage_violations", "post-screen voltage violations"),
        (14, "post_current_violations", "post-screen current violations"),
    ):
        if not network_gate_view.empty and column in network_gate_view:
            values = pd.to_numeric(network_gate_view[column], errors="coerce")
            complete = bool(values.notna().all())
            count = float(values.sum()) if complete else math.nan
            if "network_interval_feasible" in network_gate_view:
                feasible = _truthy(network_gate_view["network_interval_feasible"])
                infeasible_intervals = int((~feasible).sum())
                feasibility_present = network_gate_view["network_interval_feasible"].notna().all()
            else:
                infeasible_intervals = len(network_gate_view)
                feasibility_present = False
            passed = bool(
                complete
                and complete_network_coverage
                and feasibility_present
                and count == 0
                and infeasible_intervals == 0
            )
            rows[gate_id] = _gate_row(
                gate_id,
                "PASS" if passed else "FAIL",
                (
                    f"screened interval-state rows={len(network_gate_view)}; complete case/interval coverage={complete_network_coverage}; {label}={count:.12g}; "
                    f"infeasible/non-converged intervals={infeasible_intervals}"
                ),
                "results/tables/Table_06_network_feasibility.csv",
            )
        else:
            rows[gate_id] = _gate_row(
                gate_id,
                "NOT_EVALUATED",
                f"no executed AC-screen interval_state rows supplied for {label}",
            )

    residual_col = next((column for column in ("settlement_residual_microcurrency", "settlement_residual") if column in settlement), None)
    if residual_col and not settlement.empty:
        residual_values = pd.to_numeric(settlement[residual_col], errors="coerce")
        complete_residual = bool(residual_values.notna().all() and np.isfinite(residual_values).all())
        residual = residual_values.abs().max() if complete_residual else math.nan
        residual_tolerance = 0.0 if residual_col.endswith("microcurrency") else tolerance
        rows[15] = _gate_row(15, "PASS" if complete_residual and residual <= residual_tolerance else "FAIL", f"complete finite residual rows={complete_residual}; maximum absolute {residual_col}={residual:.12g}", "results/tables/Table_07_loss_settlement.csv")
    else:
        rows[15] = _gate_row(15, "NOT_EVALUATED", "settlement residual was not supplied")

    oracle = _metadata_boolean(meta, "oracle_same_optimizer")
    oracle_detail = str(meta.get("oracle_same_optimizer_evidence", "")).strip()
    rows[16] = _gate_row(
        16,
        "PASS" if oracle is True else ("FAIL" if oracle is False else "NOT_EVALUATED"),
        (
            f"explicit oracle audit flag={oracle}"
            + (f"; {oracle_detail}" if oracle_detail else "")
            if oracle is not None
            else "same-optimizer exact-future-arrival oracle audit was not supplied"
        ),
    )

    iot = _copy_frame(frames, "iot")
    c7_rows = iot.loc[
        iot.get("case", pd.Series("", index=iot.index)).astype(str).eq("C7_FULL_DIGITAL_TESTBED")
    ].copy() if not iot.empty else iot
    c7_status = c7_rows.get(
        "status", pd.Series("", index=c7_rows.index, dtype=object)
    ).astype(str).str.strip().str.casefold()
    c7_explicitly_unavailable = c7_status.isin(
        {"unavailable", "external_service_unavailable"}
    )
    c7_real_mqtt = (
        _truthy(c7_rows["is_real_mqtt"])
        if "is_real_mqtt" in c7_rows
        else pd.Series(False, index=c7_rows.index)
    )
    # Do not pass an attempted real C7 run through _real_mqtt_present here:
    # that helper intentionally removes rows marked as non-research evidence.
    # Such a mark is itself a failed integrity outcome, not evidence that the
    # external MQTT service was absent.
    c7_attempt_rows = c7_rows.loc[
        c7_real_mqtt & ~c7_explicitly_unavailable
    ].copy()
    c7_required = {
        "status",
        "transport",
        "is_research_evidence",
        "mode",
        "gateway_to_scheduler_state_path",
        "future_rows_visible_to_scheduler",
        "energy_decisions_match_c4",
        "maximum_c4_c7_scheduled_difference_kwh",
        "compared_decision_rows",
        "state_intervals",
        "state_messages",
        "market_network_decision_committed_before_delivery",
        "plan_delivery_order_valid",
        "settlement_consumed_committed_decisions",
        "causal_execution_order",
    }
    if c7_attempt_rows.empty:
        unavailable_detail = (
            "C7 evidence explicitly reports external service unavailability"
            if bool(c7_explicitly_unavailable.any())
            else "no real-MQTT C7 attempt was supplied"
        )
        rows[17] = _gate_row(
            17,
            "PENDING_EXTERNAL",
            unavailable_detail,
            "results/tables/Table_12_mqtt_iot_overhead.csv",
        )
    elif not c7_required.issubset(c7_attempt_rows.columns):
        rows[17] = _gate_row(
            17,
            "FAIL",
            "attempted real C7 MQTT row lacks closed-loop integrity fields: "
            + ", ".join(sorted(c7_required - set(c7_attempt_rows.columns))),
            "results/tables/Table_12_mqtt_iot_overhead.csv",
        )
    else:
        decision_tolerance = float(meta.get("c7_decision_tolerance_kwh", 1e-6))
        maximum_difference = pd.to_numeric(
            c7_attempt_rows["maximum_c4_c7_scheduled_difference_kwh"], errors="coerce"
        )
        compared = pd.to_numeric(c7_attempt_rows["compared_decision_rows"], errors="coerce")
        state_intervals = pd.to_numeric(c7_attempt_rows["state_intervals"], errors="coerce")
        state_messages = pd.to_numeric(c7_attempt_rows["state_messages"], errors="coerce")
        successful = c7_attempt_rows["status"].astype(str).str.casefold().eq("success")
        mqtt_transport = (
            c7_attempt_rows["transport"]
            .astype(str)
            .str.casefold()
            .str.contains("mqtt")
        )
        research_evidence = _truthy(c7_attempt_rows["is_research_evidence"])
        closed_loop = c7_attempt_rows["mode"].astype(str).str.casefold().eq("closed-loop")
        gateway_path = _truthy(c7_attempt_rows["gateway_to_scheduler_state_path"])
        future_hidden = ~_truthy(c7_attempt_rows["future_rows_visible_to_scheduler"])
        decisions_match = _truthy(c7_attempt_rows["energy_decisions_match_c4"])
        market_before_delivery = _truthy(
            c7_attempt_rows["market_network_decision_committed_before_delivery"]
        )
        order_valid = _truthy(c7_attempt_rows["plan_delivery_order_valid"])
        settlement_committed = _truthy(
            c7_attempt_rows["settlement_consumed_committed_decisions"]
        )
        expected_execution_order = (
            "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
        )
        execution_order = c7_attempt_rows["causal_execution_order"].astype(str).eq(
            expected_execution_order
        )
        complete = (
            successful
            & mqtt_transport
            & research_evidence
            & closed_loop
            & gateway_path
            & future_hidden
            & decisions_match
            & market_before_delivery
            & order_valid
            & settlement_committed
            & execution_order
            & c7_attempt_rows["gateway_to_scheduler_state_path"].notna()
            & c7_attempt_rows["future_rows_visible_to_scheduler"].notna()
            & c7_attempt_rows["energy_decisions_match_c4"].notna()
            & maximum_difference.notna()
            & maximum_difference.le(decision_tolerance)
            & compared.gt(0)
            & state_intervals.gt(0)
            & state_messages.gt(0)
        )
        # A successful row must not mask another attempted real-MQTT run that
        # failed integrity. Explicit service-unavailable rows were excluded
        # above; every remaining attempt is therefore required to qualify.
        mqtt_ok = bool(len(complete) and complete.all())
        rows[17] = _gate_row(
            17,
            "PASS" if mqtt_ok else "FAIL",
            (
                "real MQTT C7 integrity: gateway state path, no future rows, causal market/network "
                "commit-before-delivery order, committed-decision settlement, and exact matched "
                f"C4 decisions within {decision_tolerance:.12g} kWh; "
                f"attempted rows={len(c7_attempt_rows)}; qualifying rows={int(complete.sum())}"
            ),
            "results/tables/Table_12_mqtt_iot_overhead.csv",
        )

    blockchain = _copy_frame(frames, "blockchain")
    blockchain_state, blockchain_batches, blockchain_evidence = _blockchain_batch_contract(
        blockchain
    )
    ipfs_ok = _real_ipfs_present(blockchain)
    besu_ok = _real_besu_present(blockchain)
    external_missing_status = "FAIL" if blockchain_state == "invalid" else "PENDING_EXTERNAL"
    rows[18] = _gate_row(
        18,
        "PASS" if ipfs_ok else external_missing_status,
        (
            f"all {len(blockchain_batches)} declared batches have successful IPFS API responses and syntactically valid CIDs"
            if ipfs_ok
            else f"no complete genuine IPFS batch evidence; {blockchain_evidence}"
        ),
        "results/tables/Table_13_besu_ipfs_merkle_overhead.csv",
    )
    rows[19] = _gate_row(
        19,
        "PASS" if besu_ok else external_missing_status,
        (
            f"all {len(blockchain_batches)} declared batches have status-confirmed receipts with hash, block, gasUsed, and measured latency"
            if besu_ok
            else f"no complete successful real Besu receipt evidence; {blockchain_evidence}"
        ),
        "results/tables/Table_13_besu_ipfs_merkle_overhead.csv",
    )

    proof_col = next(
        (
            column
            for column in (
                "proofs_verified",
                "proof_verified",
                "merkle_proof_verified",
            )
            if column in blockchain_batches
        ),
        None,
    )
    if blockchain_state == "invalid":
        rows[20] = _gate_row(
            20,
            "FAIL",
            f"canonical audit-batch evidence is invalid; {blockchain_evidence}",
            "results/tables/Table_13_besu_ipfs_merkle_overhead.csv",
        )
    elif proof_col and len(blockchain_batches):
        proof_values = blockchain_batches[proof_col]
        verified = bool(
            proof_values.notna().all() and _truthy(proof_values).all()
        )
        rows[20] = _gate_row(
            20,
            "PASS" if verified else "FAIL",
            (
                f"all {len(blockchain_batches)} canonical audit batches have "
                f"{proof_col}={verified}"
            ),
            "results/tables/Table_13_besu_ipfs_merkle_overhead.csv",
        )
    else:
        rows[20] = _gate_row(20, "NOT_EVALUATED", "Merkle-proof verification result was not supplied")

    audit = _copy_frame(frames, "audit")
    replay_frame = audit if not audit.empty else blockchain
    replay_col = next((column for column in ("replay_success", "replay_verified", "audit_replay_verified") if column in replay_frame), None)
    required_chain = {
        "pre_delivery_plan_replay_verified",
        "plan_payload_hashes_verified",
        "plan_receipt_verified",
        "plan_commitment_timing_verified",
        "on_chain_plan_query_verified",
        "interval_id",
        "plan_transaction_hash",
        "plan_block_number",
        "plan_gas_used",
        "plan_latency_microseconds",
        "classification",
    }
    if replay_col and len(replay_frame) and required_chain.issubset(replay_frame.columns):
        classification = replay_frame["classification"].astype(str).eq(
            "c7_pre_delivery_plan_receipt_linked_to_post_delivery_replay"
        )
        chain_boolean_columns = {
            "pre_delivery_plan_replay_verified",
            "plan_payload_hashes_verified",
            "plan_receipt_verified",
            "plan_commitment_timing_verified",
            "on_chain_plan_query_verified",
        }
        has_chain_claim = bool(
            classification.any()
            or any(_truthy(replay_frame[column]).any() for column in chain_boolean_columns)
        )
        if not has_chain_claim and _truthy(replay_frame[replay_col]).all():
            rows[21] = _gate_row(
                21,
                "PENDING_EXTERNAL",
                "offline replay verifies, but pre-delivery on-chain C7 plan linkage is externally pending",
                "results/audit/audit_replay.csv",
            )
        else:
            transaction_ok = replay_frame["plan_transaction_hash"].astype(str).str.match(
                r"^0x[0-9a-fA-F]{64}$"
            )
            numeric_plan = replay_frame[
                ["plan_block_number", "plan_gas_used", "plan_latency_microseconds"]
            ].apply(pd.to_numeric, errors="coerce")
            interval_ids = replay_frame["interval_id"].astype(str).str.strip()
            research_blockchain = _research_rows(blockchain)
            stage_chain_required = {
                "audit_replay_verified",
                "audit_replay_record_count",
                "pre_delivery_plan_record_count",
                "pre_delivery_plan_replay_verified",
            }
            stage_link_ok = False
            if not research_blockchain.empty and stage_chain_required.issubset(
                research_blockchain.columns
            ):
                replay_counts = pd.to_numeric(
                    research_blockchain["audit_replay_record_count"], errors="coerce"
                )
                plan_counts = pd.to_numeric(
                    research_blockchain["pre_delivery_plan_record_count"], errors="coerce"
                )
                stage_link_ok = bool(
                    _truthy(research_blockchain["audit_replay_verified"]).all()
                    and _truthy(
                        research_blockchain["pre_delivery_plan_replay_verified"]
                    ).all()
                    and replay_counts.notna().all()
                    and plan_counts.notna().all()
                    and replay_counts.eq(len(replay_frame)).all()
                    and plan_counts.eq(len(replay_frame)).all()
                )
            replay_ok = bool(
                replay_frame[replay_col].notna().all()
                and _truthy(replay_frame[replay_col]).all()
                and all(
                    replay_frame[column].notna().all()
                    and _truthy(replay_frame[column]).all()
                    for column in chain_boolean_columns
                )
                and classification.all()
                and interval_ids.ne("").all()
                and not interval_ids.duplicated().any()
                and transaction_ok.all()
                and numeric_plan.notna().all().all()
                and np.isfinite(numeric_plan.to_numpy(float)).all()
                and numeric_plan["plan_block_number"].ge(0).all()
                and numeric_plan["plan_gas_used"].gt(0).all()
                and numeric_plan["plan_latency_microseconds"].ge(0).all()
                and stage_link_ok
            )
            rows[21] = _gate_row(
                21,
                "PASS" if replay_ok else "FAIL",
                "C7 replay requires unique interval IDs, recomputed plan payloads, pre-delivery timing, status-1 receipt details, on-chain getPlan equality, matching stage counts, and post-delivery chain linkage",
                "results/audit/audit_replay.csv",
            )
    elif replay_col and len(replay_frame):
        local_replay_ok = bool(
            replay_frame[replay_col].notna().all()
            and _truthy(replay_frame[replay_col]).all()
        )
        rows[21] = _gate_row(
            21,
            "PENDING_EXTERNAL" if local_replay_ok else "FAIL",
            (
                "offline replay verifies but lacks verified pre-delivery on-chain C7 plan linkage"
                if local_replay_ok
                else "supplied local audit replay did not verify"
            ),
            "results/audit/audit_replay.csv",
        )
    else:
        rows[21] = _gate_row(
            21,
            "NOT_EVALUATED",
            "forecast-to-settlement replay result was not supplied",
            "results/audit/audit_replay.csv",
        )

    statistics = _copy_frame(frames, "statistics")
    stats_status, stats_evidence = _statistics_audit(statistics)
    stress_complete = _metadata_boolean(meta, "stress_matrix_complete")
    stress_evidence = str(
        meta.get(
            "stress_matrix_complete_evidence",
            "configured seed/scenario/C1-C4 stress-matrix audit was not supplied",
        )
    )
    if stats_status == "FAIL" or stress_complete is False:
        gate22_status = "FAIL"
    elif stats_status == "PASS" and stress_complete is True:
        gate22_status = "PASS"
    else:
        gate22_status = "NOT_EVALUATED"
    rows[22] = _gate_row(
        22,
        gate22_status,
        f"statistics: {stats_evidence}; stress completeness: {stress_evidence}",
        "results/tables/Table_10_statistical_comparison.csv",
    )

    runtime = _copy_frame(frames, "runtime")
    complete_path = _metadata_boolean(meta, "runtime_path_complete")
    runtime_case = str(meta.get("runtime_gate_case", "C4_PROPOSED"))
    scoped_runtime = (
        runtime.loc[runtime["case"].astype(str).eq(runtime_case)].copy()
        if "case" in runtime
        else pd.DataFrame()
    )
    required_runtime = {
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
        "one_minute_data_claim",
    }
    row_certified = False
    values = pd.Series(dtype=float)
    if not scoped_runtime.empty and required_runtime.issubset(scoped_runtime.columns):
        applicable = _truthy(scoped_runtime["decision_path_applicable"])
        applicable_rows = scoped_runtime.loc[applicable].copy()
        stage_columns = (
            "state_stage_completed",
            "causal_forecast_stage_completed",
            "optimizer_stage_completed",
            "market_stage_completed",
            "ac_screen_stage_completed",
            "execution_stage_completed",
        )
        timing = applicable_rows[
            ["optimizer_runtime_ms", "market_network_runtime_ms", "full_loop_runtime_ms"]
        ].apply(pd.to_numeric, errors="coerce")
        interval_seconds = float(meta.get("control_interval_seconds", 60.0))
        row_interval_seconds = pd.to_numeric(
            scoped_runtime["control_interval_minutes"], errors="coerce"
        ) * 60.0
        row_certified = bool(
            len(applicable_rows)
            and _truthy(applicable_rows["decision_path_complete"]).all()
            and not _truthy(scoped_runtime.loc[~applicable, "decision_path_complete"]).any()
            and all(_truthy(applicable_rows[column]).all() for column in stage_columns)
            and scoped_runtime["decision_path_schema_version"].astype(str).eq(
                DECISION_PATH_SCHEMA_VERSION
            ).all()
            and scoped_runtime["decision_path_order"].astype(str).eq(
                DECISION_PATH_ORDER
            ).all()
            and scoped_runtime["runtime_data_classification"].astype(str).eq(
                RUNTIME_DATA_CLASSIFICATION
            ).all()
            and scoped_runtime["runtime_measurement_method"].astype(str).eq(
                RUNTIME_MEASUREMENT_METHOD
            ).all()
            and row_interval_seconds.notna().all()
            and np.isfinite(row_interval_seconds.to_numpy(float)).all()
            and np.isclose(
                row_interval_seconds.to_numpy(float), interval_seconds, rtol=0.0, atol=1e-9
            ).all()
            and not _truthy(scoped_runtime["one_minute_data_claim"]).any()
            and timing.notna().all().all()
            and np.isfinite(timing.to_numpy(float)).all()
            and timing.ge(0.0).all().all()
            and (
                timing["full_loop_runtime_ms"] + 1e-9
                >= timing["optimizer_runtime_ms"]
                + timing["market_network_runtime_ms"]
            ).all()
        )
        values = timing["full_loop_runtime_ms"]
    runtime_ok = bool(len(values) and values.notna().all())
    if runtime_ok and complete_path is True and row_certified:
        p95 = float(values.quantile(0.95)) if len(values) else math.nan
        interval_ms = float(meta.get("control_interval_seconds", 60.0)) * 1000.0
        status = "PASS" if np.isfinite(p95) and p95 <= interval_ms else "FAIL"
        provenance = str(
            meta.get(
                "runtime_path_complete_evidence",
                "row-level state/causal-forecast/optimizer/market/AC/execution evidence verified",
            )
        )
        rows[23] = _gate_row(
            23,
            status,
            f"{provenance}; measured complete-path p95={p95:.6g} ms; "
            f"control interval={interval_ms:.6g} ms; no one-minute data claim",
            "results/tables/Table_11_runtime_performance.csv",
        )
    elif not runtime.empty:
        rows[23] = _gate_row(
            23,
            "NOT_EVALUATED",
            "runtime values exist, but row-level state, causal forecast, optimizer, "
            "market, AC-screen, execution, resolution, and composition evidence was "
            "not completely certified",
        )
    else:
        rows[23] = _gate_row(23, "NOT_EVALUATED", "measured full-loop runtime was not supplied")

    tests_passed = _metadata_boolean(meta, "all_tests_passed")
    rows[24] = _gate_row(24, "PASS" if tests_passed is True else ("FAIL" if tests_passed is False else "NOT_EVALUATED"), f"explicit all_tests_passed={tests_passed}" if tests_passed is not None else "complete test-run result was not supplied")

    generated = generated_paths or {}
    final_report = generated.get("final_report")
    manifest = generated.get("result_manifest")
    final_ok = bool(final_report and manifest and final_report.is_file() and manifest.is_file())
    rows[25] = _gate_row(25, "PASS" if final_ok else "NOT_EVALUATED", "final report and result manifest exist" if final_ok else "final report/manifest not yet generated")

    integrity = _metadata_boolean(meta, "independent_no_fabrication_audit")
    rows[26] = _gate_row(26, "PASS" if integrity is True else ("FAIL" if integrity is False else "MANUAL_REVIEW"), f"explicit independent audit flag={integrity}" if integrity is not None else "requires independent provenance review; favorable metrics cannot prove absence of fabrication")

    overrides = meta.get("acceptance_gates", {})
    if overrides:
        if not isinstance(overrides, Mapping):
            raise TypeError("metadata['acceptance_gates'] must be a mapping")
        for raw_id, override in overrides.items():
            gate_id = int(raw_id)
            if gate_id not in GATE_NAMES:
                raise ValueError(f"unknown acceptance gate override: {gate_id}")
            if isinstance(override, str):
                status, evidence, result_file = override, "explicit pipeline override", rows[gate_id]["result_file"]
            elif isinstance(override, Mapping):
                status = str(override.get("status", rows[gate_id]["status"]))
                evidence = str(override.get("evidence", "explicit pipeline override"))
                result_file = str(override.get("result_file", rows[gate_id]["result_file"]))
            else:
                raise TypeError(f"acceptance gate {gate_id} override must be a string or mapping")
            rows[gate_id] = _gate_row(gate_id, status, evidence, result_file)
    if _metadata_boolean(meta, "stale_artifacts_invalidated") is True:
        warning = str(
            meta.get(
                "stale_artifact_warning",
                "generated research artifacts were explicitly marked stale",
            )
        )
        for gate_id in (*range(4, 24), 25):
            # Preserve an already-honest external pending classification, but
            # never allow a stale local artifact to yield PASS or FAIL.
            if rows[gate_id]["status"] != "PENDING_EXTERNAL":
                rows[gate_id] = _gate_row(
                    gate_id,
                    "NOT_EVALUATED",
                    f"stale evidence invalidated: {warning}",
                    rows[gate_id]["result_file"],
                )
    return pd.DataFrame([rows[index] for index in sorted(rows)])


def _claim_row(
    claim_id: str,
    candidate_claim: str,
    metric: str,
    result_file: str,
    column: str,
    scenario: str,
    statistical_test: str,
    support: str,
    limitations: str,
) -> dict[str, str]:
    return {
        "claim_id": claim_id,
        "candidate_claim": candidate_claim,
        "metric": metric,
        "result_file": result_file,
        "column": column,
        "scenario": scenario,
        "statistical_test": statistical_test,
        "supported_yes_no": support,
        "limitations": limitations,
    }


def build_claim_to_evidence(
    frames: Mapping[str, pd.DataFrame | None],
    gates: pd.DataFrame,
) -> pd.DataFrame:
    """Create conservative candidate claims linked to generated evidence."""

    status = dict(zip(gates["gate_id"].astype(int), gates["status"].astype(str)))
    cases = _copy_frame(frames, "case_metrics")
    statistics = _copy_frame(frames, "statistics")
    network = _copy_frame(frames, "network")
    settlement = _copy_frame(frames, "settlement")
    runtime = _copy_frame(frames, "runtime")
    rows = [
        _claim_row(
            "CLM-001",
            "Matched cases use the same requested EV-energy denominator.",
            "requested EV energy",
            "results/tables/Table_05_case_comparison.csv",
            "requested_kwh",
            "all matched cases",
            "range/tolerance gate",
            "YES" if status.get(4) == "PASS" else "NO",
            "Equality of the reported denominator does not by itself prove identical session trajectories.",
        ),
        _claim_row(
            "CLM-002",
            "The proposed C4 scheduler does not obtain a lower energy metric by serving less EV energy than C1.",
            "served and requested EV energy",
            "results/tables/Table_05_case_comparison.csv",
            "served_kwh; requested_kwh",
            "C1 versus C4",
            "matched service gate",
            "YES" if status.get(9) == "PASS" else "NO",
            "Requires the configured service/deadline criteria in addition to aggregate energy.",
        ),
        _claim_row(
            "CLM-003",
            "C4 differs from C1 on the pre-specified matched performance metrics.",
            "paired C4 minus C1 difference",
            "results/tables/Table_10_statistical_comparison.csv",
            "paired_difference_mean_b_minus_a; wilcoxon_p",
            "matched day/scenario/seed units",
            "paired Wilcoxon with reported multiplicity correction",
            "YES" if status.get(22) == "PASS" else "NO",
            "Direction and significance must be read from the table; this candidate does not assert superiority.",
        ),
        _claim_row(
            "CLM-004",
            "AC screening leaves zero post-screen voltage and current violations on the named reference network.",
            "post-screen violations",
            "results/tables/Table_06_network_feasibility.csv",
            "post_voltage_violations; post_current_violations",
            "screened trades",
            "deterministic feasibility gate",
            "YES" if status.get(13) == status.get(14) == "PASS" else "NO",
            "The generic reference feeder is not the unavailable Objective 1 topology.",
        ),
        _claim_row(
            "CLM-005",
            "Delivered-energy settlement reconciles sent energy, received energy, physical loss, and monetary balance.",
            "loss identity and settlement residual",
            "results/tables/Table_07_loss_settlement.csv",
            "loss_identity_error_kwh; settlement_residual",
            "metered approved trades",
            "conservation and residual gates",
            "YES" if status.get(12) == status.get(15) == "PASS" else "NO",
            "Meter observations may be emulator-derived unless explicitly classified as hardware measurements.",
        ),
        _claim_row(
            "CLM-006",
            "C7 state traverses a real MQTT broker.",
            "real MQTT replay",
            "results/tables/Table_12_mqtt_iot_overhead.csv",
            "is_real_mqtt; receive latency",
            "C7",
            "external-runtime acceptance gate",
            "YES" if status.get(17) == "PASS" else "PENDING_EXTERNAL",
            "In-process replay is an interface test and does not support this claim.",
        ),
        _claim_row(
            "CLM-007",
            "Audit batches were stored under genuine IPFS CIDs and anchored with successful Besu receipts.",
            "IPFS CID, receipt gasUsed, and receipt latency",
            "results/tables/Table_13_besu_ipfs_merkle_overhead.csv",
            "ipfs_cid; transaction_hash; gas_used; besu_latency_ms",
            "blockchain audit batches",
            "external-runtime receipt validation",
            "YES" if status.get(18) == status.get(19) == "PASS" else "PENDING_EXTERNAL",
            "Local hashes, synthetic CIDs, configured gas, or failed receipts cannot support this claim.",
        ),
        _claim_row(
            "CLM-008",
            "The measured complete decision path meets its configured control-interval p95 runtime gate.",
            "full-loop runtime p95",
            "results/tables/Table_11_runtime_performance.csv",
            "full_loop_runtime_p95_ms",
            "configured evaluation mode",
            "measured p95 threshold",
            "YES" if status.get(23) == "PASS" else "NO",
            "Timestamp resolution alone is not evidence of real-time execution.",
        ),
    ]
    # Preserve an explicit note when key source frames were absent.
    availability = {
        "case metrics": not cases.empty,
        "statistics": not statistics.empty,
        "network": not network.empty,
        "settlement": not settlement.empty,
        "runtime": not runtime.empty,
    }
    if not all(availability.values()):
        missing = ", ".join(key for key, present in availability.items() if not present)
        for row in rows:
            if row["supported_yes_no"] == "NO":
                row["limitations"] += f" Reporting inputs unavailable: {missing}."
    return pd.DataFrame(rows)


def _relative_link(target: Path, source_dir: Path) -> str:
    try:
        return target.resolve().relative_to(source_dir.resolve()).as_posix()
    except ValueError:
        import os

        return Path(os.path.relpath(target.resolve(), source_dir.resolve())).as_posix()


def _report_markdown(
    tables: Mapping[int, pd.DataFrame],
    table_paths: Mapping[int, Path],
    figure_paths: Sequence[Path],
    gates: pd.DataFrame,
    claims: pd.DataFrame,
    final_dir: Path,
    metadata: Mapping[str, Any],
) -> str:
    counts = gates["status"].value_counts().to_dict()
    all_pass = bool(len(gates) and gates["status"].eq("PASS").all())
    project_status = "COMPLETE" if all_pass else "INCOMPLETE"
    case_table = tables[5]
    results_excerpt = dataframe_to_markdown(case_table.head(12))
    commands = metadata.get("commands", [])
    if isinstance(commands, str):
        commands = [commands]
    command_text = "\n".join(f"- `{command}`" for command in commands) if commands else "- NA — exact pipeline commands were not supplied to the reporting layer."
    table_index = "\n".join(
        f"- Table {spec.number}: [{spec.title}]({_relative_link(table_paths[spec.number], final_dir)})"
        for spec in TABLE_SPECS
    )
    figure_index = "\n".join(
        f"- Figure {spec.number}: [{spec.title}]({_relative_link(path, final_dir)})"
        for spec, path in zip(FIGURE_SPECS, figure_paths)
    )
    pending = gates[gates["status"].ne("PASS")]
    pending_text = dataframe_to_markdown(pending[["gate_id", "gate", "status", "evidence"]])
    supported = claims[claims["supported_yes_no"].eq("YES")]
    unsupported = claims[~claims["supported_yes_no"].eq("YES")]
    if metadata.get("native_one_minute_site_file_acquired") is True:
        dataset_summary = (
            "Table 1 reports the supplied audited source inventory. ACN traces are "
            "treated as measured EV-behavior pools rather than synchronized physical "
            "microgrids. NSRDB/Pasadena is the location-consistent 15-minute prototype "
            "PV source, and India solar data is external forecast validation only. The "
            "official Windsor OEDI site file was acquired unchanged with 60-second raw "
            "row timestamps, but usable in-envelope INVACP has 300-second modal cadence. "
            "Measured one-minute AC-power validation therefore remains PENDING_EXTERNAL; "
            "the Windsor file was not used in the scored run and no one-minute scheduling "
            "experiment is claimed."
        )
        one_minute_limitation = (
            "The official one-minute-row Windsor file is a negative cadence result: "
            "usable in-envelope AC power is five-minute modal. Fifteen-minute NSRDB "
            "experiments and nominal raw row cadence do not establish measured "
            "one-minute PV validation."
        )
    else:
        dataset_summary = (
            "Table 1 reports the supplied audited source inventory. ACN traces are "
            "treated as measured EV-behavior pools rather than synchronized physical "
            "microgrids. NSRDB/Pasadena is the location-consistent prototype PV source. "
            "India solar data is external forecast validation only. Usable genuine "
            "one-minute floating-PV AC-power data were not evidenced and must not be "
            "inferred from 15-minute observations."
        )
        one_minute_limitation = (
            "Fifteen-minute NSRDB experiments do not establish one-minute PV validation."
        )
    return f"""# Objective 3 Final Research Report

**Research completion status: {project_status}.** Acceptance status counts: {json.dumps(counts, sort_keys=True)}.

This report is generated from the evidence frames supplied to the reporting layer. `NA` means a required internal result was not supplied. `PENDING_EXTERNAL` means a claim requires an external runtime or service that was not successfully evidenced. Neither status is replaced by a fixture or assumed value.

## Objective

Design and develop a forecast-aware scheduling mechanism for efficient and real-time EV–PV microgrid energy trading. The primary contribution is the causal forecast-to-receding-horizon scheduling mechanism; IoT, AC screening, metering/settlement, and IPFS/Besu form its sensing, feasibility, and accountability layers.

## Research gap

The evaluated closed loop must connect causal short-horizon PV and EV forecasts to first-action-only scheduling and multi-microgrid trading while holding EV service constant, screening electrical feasibility, reconciling physical losses, and preserving replayable evidence. A forecasting result, market result, or blockchain trace alone does not answer that question.

## Datasets

{dataset_summary}

## Architecture

Figure 1 shows the conceptual end-to-end loop. Figure 16 separates the forecast, schedule, trade, meter, settlement, canonical evidence, Merkle, IPFS, and Besu stages. Conceptual diagrams are method descriptions, not performance measurements.

## Method and causality rules

At each forecast origin, operational models may access observations at or before that origin only. The scheduler optimizes a configured horizon, executes only its first action, receives the next state, and re-optimizes. C6 is an oracle upper bound using the same optimizer, not an operational method. C7 is for cyber/audit overhead and cannot establish energy superiority.

## Forecasting

Tables 2 and 3 report PV and EV metrics with explicit units and horizons where supplied. Figure 5 displays one origin-specific horizon. Reported predictions must retain forecast origin and target timestamps so a leakage audit can be reproduced.

## Uncertainty

Table 8 and Figure 12 report calibrated interval/guard behavior when supplied. A configured constant is not relabeled as calibrated uncertainty. Missing ablation evidence remains `NA`.

## Scheduler

The research mechanism is a genuine receding-horizon optimizer with deadline, charger, grid, PV, and energy constraints. Cases are eligible for performance comparison only after requested-energy equality, service, conservation, and feasibility gates pass.

## Fairness and market

Buyer/seller formation and fairness-aware P2P allocation are evaluated across named microgrids. Aggregate fairness, buyer savings, seller revenue, network charge, sent energy, and delivered energy are retained only when present in the case/settlement evidence.

## Network

Table 6 and Figures 10–11 report the supplied AC-screening results. The generic feeder is an explicitly named reference/test network and is not claimed to be the unavailable Objective 1 topology. Post-screen voltage and current gates are evaluated independently.

## IoT

Table 12 reports MQTT/IoT evidence. An in-process replay can verify schemas and determinism but does not pass the real-MQTT C7 gate. Latency is reported only from the transport classification present in the evidence.

## Settlement

Table 7 tests sent = received + I²R loss and monetary residuals. Meter-emulator values are classified as simulated/derived unless physical hardware measurements are explicitly supplied.

## Blockchain and provenance

Table 13 and Figure 15 distinguish local Merkle measurements from external IPFS/Besu measurements. An actual CID must come from a successful IPFS API response. Gas and latency require a successful Besu transaction receipt; placeholders and failed transactions remain `PENDING_EXTERNAL`.

## Experiments

Table 5 contains the matched C0–C7 comparison supplied to this reporter. C0/C1 baselines, causal forecast cases, uncertainty-aware C4, no-AC ablation C5, oracle C6, and digital-testbed C7 must share the documented scenario denominator where applicable.

## Statistics

Table 10 reports matched day/scenario/seed statistics when available. The primary comparison is C1 versus C4. Individual high-frequency intervals are not treated as independent statistical replicates.

## Results

The case-level evidence excerpt is:

{results_excerpt}
Only claims marked `YES` in `docs/CLAIM_TO_EVIDENCE.csv` are candidates for manuscript use. Directional superiority is not inferred from missing or infeasible cases.

## Negative and null results

Unsupported, null, failed, and externally blocked claims are retained rather than suppressed. Current unsupported/pending candidate claims:

{dataframe_to_markdown(unsupported[["claim_id", "candidate_claim", "supported_yes_no", "limitations"]])}

## Limitations

- Results depend on the supplied evidence frames and their provenance classifications.
- The reference feeder does not establish performance on an unavailable Objective 1 topology.
- {one_minute_limitation}
- In-process IoT tests do not establish real MQTT transport performance.
- Local canonical hashes and Merkle proofs do not establish IPFS persistence or Besu receipt performance.
- Statistical conclusions require matched scenario/day/seed units and adequate replicate counts.

## Reproducibility

Generated CSV tables use `NA` for unavailable numeric/text values. Markdown mirrors the CSVs. Figures use labelled unavailable panels when their source evidence is absent. `RESULT_MANIFEST.csv` records SHA-256 digests and byte sizes for generated artifacts, excluding its own recursively unstable hash.

## Exact commands

{command_text}

## Acceptance gates not passing

{pending_text}

## Publication tables

{table_index}

## Publication figures

{figure_index}

## Supported candidate claims

{dataframe_to_markdown(supported[["claim_id", "candidate_claim", "result_file", "limitations"]])}
"""


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_result_manifest(paths: Iterable[Path], manifest_path: Path, *, repo_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    unique = sorted({Path(path).resolve() for path in paths if Path(path).is_file() and Path(path).resolve() != manifest_path.resolve()})
    for path in unique:
        try:
            relative = path.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            relative = path.as_posix()
        rows.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
                "artifact_type": path.suffix.lower().lstrip(".") or "file",
                "manifest_status": "HASHED",
            }
        )
    rows.append(
        {
            "path": _relative_link(manifest_path, repo_root),
            "size_bytes": pd.NA,
            "sha256": "SELF_EXCLUDED_NON_RECURSIVE",
            "artifact_type": "csv",
            "manifest_status": "SELF_EXCLUDED",
        }
    )
    manifest = pd.DataFrame(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False, na_rep="NA", lineterminator="\n")
    return manifest


def generate_publication_package(
    output_dir: Path,
    frames: Mapping[str, pd.DataFrame | None],
    *,
    docs_dir: Path | None = None,
    tables_dir: Path | None = None,
    figures_dir: Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ReportArtifacts:
    """Write tables 1–13, figures 1–16, report, claims, gates, and manifest.

    Parameters
    ----------
    output_dir:
        Usually ``results/final``.
    frames:
        Mapping of generated DataFrames.  Canonical logical keys are documented
        in ``FRAME_ALIASES``; common filename-style aliases are accepted.
    metadata:
        Reproducibility facts and explicit audit flags.  Assertions that cannot
        be inferred from result frames remain ``NOT_EVALUATED`` unless backed by
        these flags.
    """

    final_dir = Path(output_dir).resolve()
    results_root = final_dir.parent
    repo_root = results_root.parent
    tables_path = Path(tables_dir).resolve() if tables_dir else results_root / "tables"
    figures_path = Path(figures_dir).resolve() if figures_dir else results_root / "figures"
    docs_path = Path(docs_dir).resolve() if docs_dir else repo_root / "docs"
    final_dir.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)
    docs_path.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})
    meta.setdefault("repo_root", str(repo_root))

    tables = build_publication_tables(frames)
    table_csv_paths: dict[int, Path] = {}
    all_table_paths: list[Path] = []
    for spec in TABLE_SPECS:
        csv_path = tables_path / f"{spec.stem}.csv"
        markdown_path = tables_path / f"{spec.stem}.md"
        _write_table(tables[spec.number], csv_path, markdown_path, f"Table {spec.number}. {spec.title}")
        table_csv_paths[spec.number] = csv_path
        all_table_paths.extend((csv_path, markdown_path))

    figure_paths = generate_publication_figures(frames, tables[5], figures_path)
    gates = evaluate_acceptance_gates(frames, metadata=meta)
    claims = build_claim_to_evidence(frames, gates)
    claims_path = docs_path / "CLAIM_TO_EVIDENCE.csv"
    claims.to_csv(claims_path, index=False, na_rep="NA", lineterminator="\n")

    report_path = final_dir / "FINAL_RESEARCH_REPORT.md"
    gates_csv = final_dir / "ACCEPTANCE_GATES.csv"
    gates_md = final_dir / "ACCEPTANCE_GATES.md"
    manifest_path = final_dir / "RESULT_MANIFEST.csv"

    # First materialize report and manifest, then re-evaluate Gate 25 against the
    # actual paths and rewrite dependent artifacts deterministically.
    report_path.write_text(
        _report_markdown(tables, table_csv_paths, figure_paths, gates, claims, final_dir, meta),
        encoding="utf-8",
    )
    gates.to_csv(gates_csv, index=False, na_rep="NA", lineterminator="\n")
    gates_md.write_text("# Final acceptance gates\n\n" + dataframe_to_markdown(gates), encoding="utf-8")
    pre_manifest_paths = [*all_table_paths, *figure_paths, claims_path, report_path, gates_csv, gates_md]
    write_result_manifest(pre_manifest_paths, manifest_path, repo_root=repo_root)

    gates = evaluate_acceptance_gates(
        frames,
        metadata=meta,
        generated_paths={"final_report": report_path, "result_manifest": manifest_path},
    )
    claims = build_claim_to_evidence(frames, gates)
    claims.to_csv(claims_path, index=False, na_rep="NA", lineterminator="\n")
    gates.to_csv(gates_csv, index=False, na_rep="NA", lineterminator="\n")
    gates_md.write_text("# Final acceptance gates\n\n" + dataframe_to_markdown(gates), encoding="utf-8")
    report_path.write_text(
        _report_markdown(tables, table_csv_paths, figure_paths, gates, claims, final_dir, meta),
        encoding="utf-8",
    )
    write_result_manifest(pre_manifest_paths, manifest_path, repo_root=repo_root)

    complete = bool(len(gates) and gates["status"].eq("PASS").all())
    return ReportArtifacts(
        final_report=report_path,
        claim_to_evidence=claims_path,
        acceptance_gates=gates_csv,
        result_manifest=manifest_path,
        table_paths=tuple(all_table_paths),
        figure_paths=figure_paths,
        project_status="COMPLETE" if complete else "INCOMPLETE",
    )


__all__ = [
    "FIGURE_SPECS",
    "TABLE_SPECS",
    "ReportArtifacts",
    "build_claim_to_evidence",
    "build_publication_tables",
    "dataframe_to_markdown",
    "evaluate_acceptance_gates",
    "generate_publication_figures",
    "generate_publication_package",
    "write_result_manifest",
]
