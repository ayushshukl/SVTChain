"""Convert generated C4 results into canonical forecast-to-settlement evidence.

This is an offline research-replay artifact.  It proves deterministic linkage
and tamper detection, but it is not a substitute for a pre-delivery Besu
commitment or a physical meter observation.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping

import pandas as pd

from .canonical import canonical_hash, to_scaled_integer
from .evidence import EvidenceEnvelope, build_interval_evidence
from .replay import AuditTrail


MICROGRIDS = ("MG1", "MG2", "MG3", "MG4", "MG5")


@dataclass(frozen=True)
class ResultsEvidenceSummary:
    record_count: int
    replay_verified: bool
    evidence_path: Path
    replay_path: Path
    pre_delivery_plan_record_count: int = 0
    pre_delivery_plan_replay_verified: bool = False


def _scaled(value: object, scale: int = 1_000_000) -> int:
    if pd.isna(value):
        raise ValueError("canonical evidence values cannot be null or NaN")
    return to_scaled_integer(str(value), scale=scale)


def _utc(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _read(path: Path, *, required: bool = True) -> pd.DataFrame:
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _integer_value(row: object, name: str) -> int:
    value = getattr(row, name)
    if pd.isna(value):
        raise ValueError(f"{name} cannot be null in settlement evidence")
    integer = int(value)
    if float(value) != integer:
        raise ValueError(f"{name} must be an integer-unit value")
    return integer


def _energy_mwh(row: object, stem: str) -> int:
    """Read native mWh when present, otherwise scale the stage-09 kWh export."""

    mwh_name = f"{stem}_mwh"
    if hasattr(row, mwh_name) and not pd.isna(getattr(row, mwh_name)):
        return _integer_value(row, mwh_name)
    kwh_name = f"{stem}_kwh"
    if not hasattr(row, kwh_name):
        raise ValueError(f"settlement evidence requires {mwh_name} or {kwh_name}")
    return _scaled(getattr(row, kwh_name))


def _records_at(frame: pd.DataFrame, timestamp: pd.Timestamp, case: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    selected = frame
    if "case" in selected:
        selected = selected.loc[selected["case"].eq(case)]
    parsed = (
        selected["_timestamp_utc"]
        if "_timestamp_utc" in selected
        else pd.to_datetime(selected["timestamp"], utc=True)
    )
    return selected.loc[parsed.eq(timestamp)].copy()


def _forecast_at(
    forecasts: pd.DataFrame,
    timestamp: pd.Timestamp,
    target: str,
) -> tuple[list[int], dict[str, object], dict[str, str]]:
    try:
        rows = forecasts.loc[(target, timestamp)].copy()
    except KeyError:
        rows = pd.DataFrame()
    if rows.empty:
        return [], {"lower_mw": [], "upper_mw": [], "method": "unavailable_at_boundary"}, {}
    if isinstance(rows, pd.Series):
        rows = rows.to_frame().T
    rows = rows.sort_values(["microgrid_id", "horizon_step"])
    value_column = "safe_prediction" if "safe_prediction" in rows else "prediction"
    vector = [_scaled(value) for value in rows[value_column]]
    bounds = {
        "lower_mw": [_scaled(value) for value in rows.get("lower_bound", pd.Series(0, index=rows.index))],
        "upper_mw": [_scaled(value) for value in rows.get("upper_bound", pd.Series(0, index=rows.index))],
        "method": str(rows.get("uncertainty_method", pd.Series("point_only", index=rows.index)).iloc[0]),
    }
    versions = {
        f"{target}:{row.microgrid_id}:h{int(row.horizon_step)}": f"{row.model_name}@{row.model_version}"
        for row in rows.itertuples()
    }
    return vector, bounds, versions


def _stage_trail(record: Mapping[str, object]) -> tuple[bool, str | None, str | None]:
    timestamp = str(record["forecast_origin"])
    trail = AuditTrail()
    stage_sections = (
        ("forecast", ("pv_forecast_mw", "ev_forecast_mw", "uncertainty_bounds", "model_versions")),
        ("schedule", ("active_ev_state_summary", "scheduler_output")),
        ("network", ("proposed_trades", "network_validation")),
        ("delivery", ("meter_observations", "loss_mwh")),
        ("settlement", ("settlement",)),
    )
    for stage, names in stage_sections:
        payload = {
            "schema_version": "objective3-stage-link/1.0",
            "interval_id": str(record["interval_id"]),
            "section_sha256": canonical_hash(
                {
                    "schema_version": "objective3-stage-sections/1.0",
                    **{name: record[name] for name in names},
                },
                require_schema_version=True,
            ),
        }
        trail.append(stage, timestamp, payload)
    tree = trail.merkle_tree()
    verification = trail.verify(expected_merkle_root=tree.root_hex)
    return verification.valid, verification.final_commitment_sha256, verification.merkle_root


_PLAN_COMMITMENT_FIELDS = (
    ("state_payload", "state_commitment"),
    ("pv_forecast_payload", "pv_forecast_commitment"),
    ("ev_forecast_payload", "ev_forecast_commitment"),
    ("uncertainty_payload", "uncertainty_commitment"),
    ("schedule_payload", "schedule_commitment"),
)


def verify_plan_commitment_records(
    path: str | Path,
    *,
    plan_query: object | None = None,
) -> tuple[dict[pd.Timestamp, Mapping[str, object]], list[dict[str, object]]]:
    """Recompute C7 pre-delivery payload hashes and receipt linkage.

    A valid record proves that the exact canonical payloads persisted by the
    current-state controller hash to the values submitted to ``commitPlan`` and
    that a status-1 transaction receipt was returned before delivery.
    """

    source = Path(path)
    if not source.is_file():
        return {}, []
    records: dict[pd.Timestamp, Mapping[str, object]] = {}
    rows: list[dict[str, object]] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, Mapping):
                raise ValueError(f"plan record line {line_number} is not an object")
            errors: list[str] = []
            if raw.get("schema_version") != "objective3-plan-commitment-record/1.0":
                errors.append("unsupported schema_version")
            for payload_name, commitment_name in _PLAN_COMMITMENT_FIELDS:
                payload = raw.get(payload_name)
                commitment = raw.get(commitment_name)
                if not isinstance(payload, Mapping) or not isinstance(commitment, str):
                    errors.append(f"missing {payload_name}/{commitment_name}")
                    continue
                if canonical_hash(payload, require_schema_version=True) != commitment:
                    errors.append(f"{commitment_name} mismatch")
            state_commitment = raw.get("state_commitment")
            timestamp = _utc(raw.get("timestamp"))
            expected_interval_id = canonical_hash(
                {
                    "schema_version": "objective3-plan-interval-id/1.0",
                    "timestamp_utc": timestamp.isoformat(),
                    "state_commitment": state_commitment,
                },
                require_schema_version=True,
            )
            if raw.get("interval_id") != expected_interval_id:
                errors.append("interval_id mismatch")
            receipt_ok = bool(
                raw.get("submission_status") == "success"
                and raw.get("receipt_status") == 1
                and isinstance(raw.get("transaction_hash"), str)
                and str(raw.get("transaction_hash")).startswith("0x")
                and len(str(raw.get("transaction_hash"))) == 66
                and isinstance(raw.get("gas_used"), int)
                and int(raw.get("gas_used")) > 0
                and isinstance(raw.get("block_number"), int)
                and int(raw.get("block_number")) >= 0
                and isinstance(raw.get("latency_microseconds"), int)
                and int(raw.get("latency_microseconds")) >= 0
            )
            if not receipt_ok:
                errors.append("missing successful status-1 plan receipt evidence")
            timing_ok = raw.get("commitment_timing") == "before_physical_session_delivery"
            schedule_payload = raw.get("schedule_payload")
            decision_content_ok = bool(
                isinstance(schedule_payload, Mapping)
                and schedule_payload.get("schema_version")
                == "objective3-charge-trade-network-schedule-commitment/2.0"
                and isinstance(
                    schedule_payload.get("market_network_decision"), Mapping
                )
                and schedule_payload["market_network_decision"].get("schema_version")
                == "objective3-market-network-decision/1.0"
                and canonical_hash(
                    schedule_payload["market_network_decision"],
                    require_schema_version=True,
                )
                == schedule_payload.get("market_network_decision_commitment")
                == raw.get("market_network_decision_commitment")
            )
            if not decision_content_ok:
                errors.append("schedule lacks a valid market/network decision commitment")
            try:
                commitment_completed = int(
                    raw["commitment_completed_monotonic_ns"]
                )
                delivery_started = int(raw["delivery_started_monotonic_ns"])
                delivery_completed = int(raw["delivery_completed_monotonic_ns"])
                monotonic_timing_ok = bool(
                    raw.get("delivery_started_after_commitment") is True
                    and raw.get("delivery_completed") is True
                    and 0 < commitment_completed <= delivery_started <= delivery_completed
                )
            except (KeyError, TypeError, ValueError):
                monotonic_timing_ok = False
            timing_ok = bool(timing_ok and monotonic_timing_ok)
            if not timing_ok:
                errors.append("commitment timing is not pre-delivery")
            on_chain_ok = False
            if callable(plan_query):
                try:
                    stored = plan_query(str(raw.get("interval_id")))
                    stored_values = list(stored)
                    expected_values = [
                        raw.get("state_commitment"),
                        raw.get("pv_forecast_commitment"),
                        raw.get("ev_forecast_commitment"),
                        raw.get("uncertainty_commitment"),
                        raw.get("schedule_commitment"),
                    ]
                    normalized = [
                        (
                            value.removeprefix("0x")
                            if isinstance(value, str)
                            else bytes(value).hex()
                        )
                        for value in stored_values[:5]
                    ]
                    on_chain_ok = bool(
                        normalized == [str(value).removeprefix("0x") for value in expected_values]
                        and int(stored_values[5]) == int(raw.get("logical_timestamp"))
                    )
                except Exception as exc:
                    errors.append(f"on-chain plan query failed: {exc}")
            else:
                errors.append("on-chain plan query was not supplied")
            if not on_chain_ok and not any("on-chain plan query" in error for error in errors):
                errors.append("on-chain plan commitments differ from persisted payload hashes")
            valid = not errors
            if timestamp in records:
                raise ValueError(f"duplicate plan record timestamp {timestamp}")
            records[timestamp] = raw
            rows.append(
                {
                    "plan_timestamp": timestamp.isoformat(),
                    "plan_interval_id": raw.get("interval_id"),
                    "pre_delivery_plan_replay_verified": valid,
                    "plan_payload_hashes_verified": not any(
                        "mismatch" in error or "missing " in error
                        for error in errors
                        if "receipt" not in error
                    ),
                    "plan_receipt_verified": receipt_ok,
                    "plan_commitment_timing_verified": timing_ok,
                    "on_chain_plan_query_verified": on_chain_ok,
                    "plan_market_network_decision_verified": decision_content_ok,
                    "plan_transaction_hash": raw.get("transaction_hash"),
                    "plan_block_number": raw.get("block_number"),
                    "plan_gas_used": raw.get("gas_used"),
                    "plan_latency_microseconds": raw.get("latency_microseconds"),
                    "plan_replay_errors": " | ".join(errors),
                }
            )
    return records, rows


def build_results_evidence(
    results_dir: str | Path,
    evidence_path: str | Path,
    replay_path: str | Path,
    *,
    config_sha256: str,
    case: str = "C4_PROPOSED",
    plan_commitments_path: str | Path | None = None,
    forecast_path: str | Path | None = None,
    plan_query: object | None = None,
) -> ResultsEvidenceSummary:
    """Build one complete integer-unit envelope per C4 control interval."""

    source = Path(results_dir)
    intervals = _read(source / "case_interval_results.csv")
    forecasts = _read(
        Path(forecast_path)
        if forecast_path is not None
        else source / "rolling_origin_forecasts.csv"
    )
    network = _read(source / "network_validated_trades.csv", required=True)
    settlement = _read(source / "settlement.csv", required=True)
    if network.empty or settlement.empty:
        raise ValueError("network and settlement evidence must be non-empty")
    required_forecast_columns = {
        "forecast_origin",
        "target",
        "microgrid_id",
        "horizon_step",
        "prediction",
        "model_name",
        "model_version",
    }
    missing_forecast = required_forecast_columns - set(forecasts)
    if missing_forecast:
        raise ValueError(f"forecast evidence is missing columns: {sorted(missing_forecast)}")
    forecasts["_forecast_origin_utc"] = pd.to_datetime(
        forecasts["forecast_origin"], utc=True
    )
    forecasts = forecasts.set_index(["target", "_forecast_origin_utc"]).sort_index()
    for frame in (network, settlement):
        if not frame.empty:
            if "timestamp" not in frame:
                raise ValueError("trade and settlement evidence require timestamp")
            frame["_timestamp_utc"] = pd.to_datetime(frame["timestamp"], utc=True)
    case_intervals = intervals.loc[intervals["case"].eq(case)].copy()
    if case_intervals.empty:
        raise ValueError(f"no {case} interval results are available")
    case_intervals["_timestamp_utc"] = pd.to_datetime(case_intervals["timestamp"], utc=True)
    destination = Path(evidence_path)
    replay_destination = Path(replay_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    replay_destination.parent.mkdir(parents=True, exist_ok=True)
    record_count = 0
    replay_rows: list[dict[str, object]] = []
    plan_records: dict[pd.Timestamp, Mapping[str, object]] = {}
    plan_replay_by_timestamp: dict[pd.Timestamp, dict[str, object]] = {}
    if plan_commitments_path is not None:
        plan_records, plan_replay_rows = verify_plan_commitment_records(
            plan_commitments_path,
            plan_query=plan_query,
        )
        plan_replay_by_timestamp = {
            _utc(row["plan_timestamp"]): row for row in plan_replay_rows
        }
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for timestamp, group in case_intervals.groupby("_timestamp_utc", sort=True):
            timestamp = _utc(timestamp)
            observed_microgrids = group["microgrid_id"].astype(str)
            if len(group) != len(MICROGRIDS) or set(observed_microgrids) != set(MICROGRIDS):
                raise ValueError(
                    f"{case} interval {timestamp} does not contain exactly one row for each microgrid"
                )
            group = group.set_index("microgrid_id").reindex(MICROGRIDS)
            pv_vector, pv_bounds, pv_versions = _forecast_at(forecasts, timestamp, "pv_kw")
            ev_vector, ev_bounds, ev_versions = _forecast_at(forecasts, timestamp, "ev_kw")
            network_interval = _records_at(network, timestamp, case)
            if "network_record_type" in network_interval:
                trades = network_interval.loc[
                    network_interval["network_record_type"].eq("trade")
                ].copy()
                state_rows = network_interval.loc[
                    network_interval["network_record_type"].eq("interval_state")
                ].copy()
                if len(state_rows) != 1:
                    raise ValueError(
                        f"{case} interval {timestamp} requires exactly one full-state network row"
                    )
                network_evidence = state_rows
            else:
                raise ValueError(
                    "network evidence requires explicit trade/interval_state record types"
                )
            if network_evidence.empty:
                raise ValueError(f"{case} interval {timestamp} lacks full-state network evidence")
            settled = _records_at(settlement, timestamp, case)
            if len(trades) != len(settled):
                raise ValueError(
                    f"{case} interval {timestamp} trade/settlement row counts differ"
                )
            proposed = [
                {
                    "trade_id": str(row.trade_id),
                    "seller_id": str(row.seller_id),
                    "buyer_id": str(row.buyer_id),
                    "proposed_mwh": _scaled(row.proposed_kwh),
                }
                for row in trades.itertuples()
            ]
            meter_observations: list[dict[str, object]] = []
            for row in settled.itertuples():
                sent_mwh = _energy_mwh(row, "sent")
                received_mwh = _energy_mwh(row, "received")
                meter_observations.extend(
                    [
                        {
                            "trade_id": str(row.trade_id),
                            "participant_id": str(row.seller_id),
                            "side": "seller_sent",
                            "energy_mwh": sent_mwh,
                            "source_kind": str(getattr(row, "delivery_source_kind", "derived")),
                        },
                        {
                            "trade_id": str(row.trade_id),
                            "participant_id": str(row.buyer_id),
                            "side": "buyer_received",
                            "energy_mwh": received_mwh,
                            "source_kind": str(getattr(row, "delivery_source_kind", "derived")),
                        },
                    ]
                )
            sent_mwh = sum(_energy_mwh(row, "sent") for row in settled.itertuples())
            delivered_mwh = sum(_energy_mwh(row, "received") for row in settled.itertuples())
            loss_mwh = sum(_energy_mwh(row, "loss") for row in settled.itertuples())
            payment = sum(
                _integer_value(row, "buyer_payment_microcurrency")
                for row in settled.itertuples()
            )
            credit = sum(
                _integer_value(row, "seller_credit_microcurrency")
                for row in settled.itertuples()
            )
            network_charge = sum(
                _integer_value(row, "network_charge_microcurrency")
                for row in settled.itertuples()
            )
            record_envelope: EvidenceEnvelope = build_interval_evidence(
                interval_id=f"{case}:{timestamp.strftime('%Y%m%dT%H%M%SZ')}",
                created_at=timestamp.to_pydatetime(),
                forecast_origin=timestamp.to_pydatetime(),
                pv_forecast_mw=pv_vector,
                ev_forecast_mw=ev_vector,
                uncertainty_bounds={"pv": pv_bounds, "ev": ev_bounds},
                active_ev_state_summary={
                    mg: {"remaining_energy_mwh": _scaled(group.loc[mg, "requested_active_kwh"])}
                    for mg in MICROGRIDS
                },
                scheduler_output={
                    mg: {
                        "charge_mwh": _scaled(group.loc[mg, "scheduled_kwh"]),
                        "grid_import_mwh": _scaled(group.loc[mg, "grid_import_kwh"]),
                        "pv_used_mwh": _scaled(group.loc[mg, "pv_used_kwh"]),
                        "p2p_sent_mwh": _scaled(group.loc[mg, "p2p_sent_kwh"]),
                        "p2p_delivered_mwh": _scaled(group.loc[mg, "p2p_delivered_kwh"]),
                    }
                    for mg in MICROGRIDS
                },
                proposed_trades=proposed,
                network_validation={
                    "network_id": str(network_evidence["network_id"].iloc[0]),
                    "record_scope": (
                        "full_scheduled_operating_state"
                        if "network_record_type" in network_interval
                        else "legacy_trade_only"
                    ),
                    "post_min_voltage_millipu": _scaled(network_evidence["post_min_voltage_pu"].min(), 1_000),
                    "post_max_current_ma": _scaled(network_evidence["post_max_current_a"].max(), 1_000),
                    "post_voltage_violations": int(network_evidence["post_voltage_violations"].sum()),
                    "post_current_violations": int(network_evidence["post_current_violations"].sum()),
                },
                meter_observations=meter_observations,
                loss_mwh=loss_mwh,
                settlement={
                    "buyer_payment_microcurrency": payment,
                    "seller_credit_microcurrency": credit,
                    "network_charge_microcurrency": network_charge,
                    "settlement_residual_microcurrency": payment - credit - network_charge,
                    "settlement_micro_currency": payment,
                },
                model_versions={**pv_versions, **ev_versions},
                scheduler_version="objective3.scipy-highs-rhc.v1",
                config_sha256=config_sha256,
            )
            record = dict(record_envelope.record)
            plan_record = plan_records.get(timestamp)
            plan_replay = plan_replay_by_timestamp.get(timestamp)
            record.update(
                {
                    "sent_energy_mwh": sent_mwh,
                    "delivered_energy_mwh": delivered_mwh,
                    "settlement_micro_currency": payment,
                    "pre_delivery_plan_anchor": (
                        {
                            key: plan_record.get(key)
                            for key in (
                                "interval_id",
                                "state_commitment",
                                "pv_forecast_commitment",
                                "ev_forecast_commitment",
                                "uncertainty_commitment",
                                "schedule_commitment",
                                "transaction_hash",
                                "receipt_status",
                                "gas_used",
                                "block_number",
                                "logical_timestamp",
                            )
                        }
                        if plan_record is not None
                        else None
                    ),
                    "pre_delivery_plan_replay_verified": bool(
                        plan_replay
                        and plan_replay["pre_delivery_plan_replay_verified"]
                    ),
                    "evidence_classification": (
                        "c7_pre_delivery_plan_receipt_linked_to_post_delivery_replay"
                        if plan_record is not None
                        else "derived_offline_research_replay_not_pre_delivery_besu_commitment"
                    ),
                }
            )
            envelope = EvidenceEnvelope.create(record)
            handle.write(envelope.to_json_line() + "\n")
            valid, final_commitment, merkle_root = _stage_trail(record)
            replay_rows.append(
                {
                    "interval_id": record["interval_id"],
                    "replay_success": valid,
                    "final_commitment_sha256": final_commitment,
                    "stage_merkle_root": merkle_root,
                    "evidence_commitment_sha256": envelope.commitment_sha256,
                    "classification": record["evidence_classification"],
                    **(
                        plan_replay
                        if plan_replay is not None
                        else {
                            "pre_delivery_plan_replay_verified": False,
                            "plan_payload_hashes_verified": False,
                            "plan_receipt_verified": False,
                            "plan_commitment_timing_verified": False,
                            "on_chain_plan_query_verified": False,
                            "plan_transaction_hash": None,
                            "plan_block_number": None,
                            "plan_gas_used": None,
                            "plan_latency_microseconds": None,
                            "plan_replay_errors": "no pre-delivery C7 plan record supplied",
                        }
                    ),
                }
            )
            record_count += 1
    replay = pd.DataFrame(replay_rows)
    replay.to_csv(replay_destination, index=False)
    return ResultsEvidenceSummary(
        record_count=record_count,
        replay_verified=bool(len(replay) and replay["replay_success"].all()),
        evidence_path=destination,
        replay_path=replay_destination,
        pre_delivery_plan_record_count=len(plan_records),
        pre_delivery_plan_replay_verified=bool(
            plan_records
            and len(plan_records) == record_count
            and replay["pre_delivery_plan_replay_verified"].all()
        ),
    )


__all__ = [
    "ResultsEvidenceSummary",
    "build_results_evidence",
    "verify_plan_commitment_records",
]
