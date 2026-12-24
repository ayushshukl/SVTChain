"""Deterministic reviewer-revision experiments for IoT and meter robustness.

This module replays authoritative C10 settlement records through the existing
strict IoT gateway, canonical commitment/Merkle implementation, delivered-
energy reconciliation, and integer settlement accounting.  Fault latency is a
deterministic virtual-clock value; it is not presented as measured MQTT or HIL
latency.  Meter perturbations are simulated from the recorded C10 quantities.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from objective3.blockchain.canonical import canonical_hash
from objective3.blockchain.merkle import MerkleTree, verify_proof
from objective3.iot.gateway import IoTGateway
from objective3.iot.schemas import IoTMessage, MeasurementType, QualityFlag
from objective3.settlement.accounting import settle_delivered_trade
from objective3.settlement.delivered_energy import (
    MeterObservation,
    MeterSide,
    reconcile_meter_observations,
)


SCHEMA_VERSION = "objective3.reviewer-revision-iot-meter.v1"
FAULT_CONDITIONS = (
    "no_fault_control",
    "communication_delay",
    "packet_loss",
    "message_duplication",
    "message_reordering",
    "broker_network_interruption",
    "publisher_failure",
    "subscriber_failure",
    "node_failure",
)
METER_CONDITIONS = (
    "perfect_meter_control",
    "calibration_bias",
    "measurement_noise",
    "clock_skew",
    "measurement_dropout",
    "conflicting_observations",
)
REQUIRED_SOURCE_COLUMNS = {
    "timestamp",
    "case",
    "trade_id",
    "seller_id",
    "buyer_id",
    "proposed_mwh",
    "network_approved_mwh",
    "sent_mwh",
    "received_mwh",
    "loss_mwh",
    "energy_price_microcurrency_per_kwh",
    "network_charge_microcurrency_per_kwh",
}
MICRO = Decimal(1_000_000)


@dataclass(slots=True)
class _TransportEvent:
    event_id: str
    trade_id: str
    direction: str
    topic: str
    message: IoTMessage
    publish_ms: int
    arrival_ms: int | None
    event_kind: str = "primary"
    fault_action: str = "none"
    published: bool = True


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _derived_seed(seed: int, *labels: object) -> int:
    payload = "|".join([str(seed), *(str(label) for label in labels)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def _percentile(values: Iterable[float], percentile: float) -> float | None:
    materialized = np.asarray(list(values), dtype=float)
    if materialized.size == 0:
        return None
    return float(np.percentile(materialized, percentile, method="higher"))


def _decimal_kwh(energy_mwh: int) -> Decimal:
    return Decimal(int(energy_mwh)) / MICRO


def _rate_decimal(rate_microcurrency_per_kwh: int) -> Decimal:
    return Decimal(int(rate_microcurrency_per_kwh)) / MICRO


def _charge_micro(energy_mwh: int, total_rate_micro_per_kwh: int) -> int:
    return int(
        (
            Decimal(int(energy_mwh))
            * Decimal(int(total_rate_micro_per_kwh))
            / MICRO
        ).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    )


def load_config(path: Path) -> dict[str, Any]:
    """Load the JSON-compatible YAML configuration and validate its coverage."""

    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("schema_version") != "objective3.reviewer-revision-iot-meter-config.v1":
        raise ValueError("unsupported reviewer-revision IoT/meter configuration")
    faults = tuple(config.get("iot_fault_conditions", ()))
    meters = tuple(config.get("meter_conditions", ()))
    if faults != FAULT_CONDITIONS:
        raise ValueError(f"iot_fault_conditions must be exactly {FAULT_CONDITIONS}")
    if meters != METER_CONDITIONS:
        raise ValueError(f"meter_conditions must be exactly {METER_CONDITIONS}")
    if int(config.get("trials_per_condition", 0)) <= 0:
        raise ValueError("trials_per_condition must be positive")
    if int(config.get("trades_per_trial", 0)) < 2:
        raise ValueError("trades_per_trial must be at least two")
    if int(config["transport_model"].get("maximum_retries", -1)) < 1:
        raise ValueError("maximum_retries must be at least one to test recovery")
    return config


def load_source_trades(path: Path, case: str) -> pd.DataFrame:
    """Load eligible authoritative settlement rows for a single source case."""

    frame = pd.read_csv(path, low_memory=False)
    missing = REQUIRED_SOURCE_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"source settlement is missing columns: {sorted(missing)}")
    frame = frame.loc[frame["case"].eq(case), sorted(REQUIRED_SOURCE_COLUMNS)].copy()
    if frame.empty:
        raise ValueError(f"source settlement has no rows for {case}")
    integer_columns = [
        "proposed_mwh",
        "network_approved_mwh",
        "sent_mwh",
        "received_mwh",
        "loss_mwh",
        "energy_price_microcurrency_per_kwh",
        "network_charge_microcurrency_per_kwh",
    ]
    for column in integer_columns:
        numeric = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError(f"{column} must contain finite integer audit units")
        frame[column] = numeric.astype("int64")
    if frame["trade_id"].duplicated().any():
        raise ValueError("source settlement contains duplicate trade IDs")
    if not (frame["sent_mwh"] == frame["received_mwh"] + frame["loss_mwh"]).all():
        raise ValueError("source settlement violates sent = received + loss")
    if not (frame["network_approved_mwh"] <= frame["proposed_mwh"] + 1).all():
        raise ValueError("source settlement approval exceeds proposal")
    if not (frame["sent_mwh"] <= frame["network_approved_mwh"] + 1).all():
        raise ValueError("source settlement sent energy exceeds approval")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values(["timestamp", "trade_id"], kind="stable").reset_index(drop=True)
    return frame


def _sample_trades(frame: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    if count > len(frame):
        raise ValueError(f"requested {count} trades from only {len(frame)} source rows")
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(frame), size=count, replace=False))
    return frame.iloc[indices].sort_values(["timestamp", "trade_id"], kind="stable").reset_index(drop=True)


def _build_events(trades: pd.DataFrame, model: Mapping[str, Any], rng: np.random.Generator) -> list[_TransportEvent]:
    spacing = int(model["message_spacing_ms"])
    base_latency = int(model["base_latency_ms"])
    jitter = int(model["jitter_ms"])
    sequences: dict[str, int] = defaultdict(int)
    events: list[_TransportEvent] = []
    order = 0
    for row in trades.itertuples(index=False):
        timestamp = pd.Timestamp(row.timestamp).to_pydatetime()
        specifications = (
            (str(row.seller_id), "sent", int(row.sent_mwh)),
            (str(row.buyer_id), "received", int(row.received_mwh)),
        )
        for participant, direction, energy_mwh in specifications:
            device_id = f"{participant}-smart-meter"
            sequence = sequences[device_id]
            sequences[device_id] += 1
            message = IoTMessage.create(
                device_id=device_id,
                timestamp=timestamp,
                sequence=sequence,
                measurement_type=MeasurementType.METER_ENERGY,
                values={
                    "trade_id": str(row.trade_id),
                    "direction": direction,
                    "interval_energy_mwh": energy_mwh,
                },
                unit="mWh",
                quality_flag=QualityFlag.GOOD,
            )
            publish_ms = order * spacing
            latency = base_latency + int(rng.integers(0, jitter + 1))
            events.append(
                _TransportEvent(
                    event_id=f"E{order:04d}",
                    trade_id=str(row.trade_id),
                    direction=direction,
                    topic=f"mg/{participant}/meter",
                    message=message,
                    publish_ms=publish_ms,
                    arrival_ms=publish_ms + latency,
                )
            )
            order += 1
    return events


def _selected_indices(
    rng: np.random.Generator,
    population: Sequence[int],
    fraction: float,
    *,
    minimum: int = 1,
) -> list[int]:
    if not population:
        return []
    size = min(len(population), max(minimum, int(round(len(population) * fraction))))
    selected = rng.choice(np.asarray(population, dtype=int), size=size, replace=False)
    return sorted(int(value) for value in selected)


def _apply_fault(
    events: list[_TransportEvent],
    condition: str,
    model: Mapping[str, Any],
    rng: np.random.Generator,
) -> tuple[list[_TransportEvent], int, int]:
    """Apply one fault class and return events, exposure count, recovery delay."""

    if condition not in FAULT_CONDITIONS:
        raise ValueError(f"unknown IoT fault condition: {condition}")
    fraction = float(model["fault_fraction"])
    population = list(range(len(events)))
    recovery_delay = 0
    exposures = 0
    if condition == "no_fault_control":
        return events, 0, 0
    if condition == "communication_delay":
        selected = _selected_indices(rng, population, fraction)
        for index in selected:
            delay = int(rng.integers(int(model["delay_min_ms"]), int(model["delay_max_ms"]) + 1))
            events[index].arrival_ms = int(events[index].arrival_ms or 0) + delay
            events[index].fault_action = "delayed"
        return events, len(selected), 0
    if condition == "packet_loss":
        selected = _selected_indices(rng, population, fraction)
        for index in selected:
            events[index].arrival_ms = None
            events[index].fault_action = "packet_lost"
        return events, len(selected), int(model["retry_backoff_ms"])
    if condition == "message_duplication":
        selected = _selected_indices(rng, population, fraction)
        copies: list[_TransportEvent] = []
        for copy_number, index in enumerate(selected):
            original = events[index]
            copies.append(
                _TransportEvent(
                    event_id=f"{original.event_id}-D{copy_number:03d}",
                    trade_id=original.trade_id,
                    direction=original.direction,
                    topic=original.topic,
                    message=original.message,
                    publish_ms=original.publish_ms,
                    arrival_ms=int(original.arrival_ms or 0) + int(model["duplicate_gap_ms"]),
                    event_kind="duplicate",
                    fault_action="duplicate_copy",
                    published=True,
                )
            )
            original.fault_action = "duplicated_original"
        return events + copies, len(selected), 0
    if condition == "message_reordering":
        by_device: dict[str, list[int]] = defaultdict(list)
        for index, event in enumerate(events):
            by_device[event.message.device_id].append(index)
        candidate_pairs: list[tuple[int, int]] = []
        for indices in by_device.values():
            candidate_pairs.extend(zip(indices[:-1], indices[1:]))
        if not candidate_pairs:
            raise ValueError("reordering fault needs at least two messages from one device")
        pair_count = max(1, int(round(len(events) * fraction / 2)))
        shuffled = list(rng.permutation(len(candidate_pairs)))
        used: set[int] = set()
        selected_pairs: list[tuple[int, int]] = []
        for pair_index in shuffled:
            first, second = candidate_pairs[int(pair_index)]
            if first in used or second in used:
                continue
            selected_pairs.append((first, second))
            used.update((first, second))
            if len(selected_pairs) >= pair_count:
                break
        for first, second in selected_pairs:
            events[first].arrival_ms = int(events[second].arrival_ms or 0) + int(model["delay_min_ms"])
            events[first].fault_action = "reordered_late"
            events[second].fault_action = "reordered_early"
        return events, len(selected_pairs), int(model["retry_backoff_ms"])

    if condition == "broker_network_interruption":
        width = max(1, int(round(len(events) * fraction)))
        start = max(0, (len(events) - width) // 2)
        selected = list(range(start, min(len(events), start + width)))
        recovery_delay = int(model["broker_network_recovery_ms"])
        action = "broker_network_unavailable"
    elif condition == "subscriber_failure":
        selected = _selected_indices(rng, population, fraction)
        recovery_delay = int(model["subscriber_recovery_ms"])
        action = "subscriber_unavailable"
    else:
        by_device: dict[str, list[int]] = defaultdict(list)
        for index, event in enumerate(events):
            by_device[event.message.device_id].append(index)
        devices = sorted(by_device)
        target = devices[int(rng.integers(0, len(devices)))]
        candidates = by_device[target]
        if condition == "publisher_failure":
            selected = _selected_indices(rng, candidates, fraction)
            recovery_delay = int(model["publisher_recovery_ms"])
            action = "publisher_unavailable"
        elif condition == "node_failure":
            selected = list(candidates)
            recovery_delay = int(model["node_recovery_ms"])
            action = "node_unavailable"
        else:
            raise AssertionError("unreachable fault condition")
    for index in selected:
        events[index].arrival_ms = None
        events[index].fault_action = action
        if condition in {"publisher_failure", "node_failure"}:
            events[index].published = False
    exposures = len(selected)
    return events, exposures, recovery_delay


def _trade_row_map(trades: pd.DataFrame) -> dict[str, Any]:
    return {str(row.trade_id): row for row in trades.itertuples(index=False)}


def _iot_audit_record(
    row: Any,
    *,
    condition: str,
    trial: int,
    completed: bool,
    within_deadline: bool,
    completion_latency_ms: int | None,
    retries: int,
) -> dict[str, Any]:
    source = {
        "schema_version": "objective3.reviewer-revision-source-trade.v1",
        "trade_id": str(row.trade_id),
        "proposed_mwh": int(row.proposed_mwh),
        "network_approved_mwh": int(row.network_approved_mwh),
        "sent_mwh": int(row.sent_mwh),
        "received_mwh": int(row.received_mwh),
        "loss_mwh": int(row.loss_mwh),
    }
    return {
        "schema_version": "objective3.reviewer-revision-iot-audit.v1",
        "condition": condition,
        "trial": int(trial),
        "trade_id": str(row.trade_id),
        "source_trade_sha256": canonical_hash(source, require_schema_version=True),
        "terminal_state": "completed" if completed else "failed_closed",
        "within_deadline": bool(within_deadline),
        "completion_latency_ms": -1 if completion_latency_ms is None else int(completion_latency_ms),
        "retry_messages": int(retries),
        "sent_mwh": int(row.sent_mwh) if completed else -1,
        "received_mwh": int(row.received_mwh) if completed else -1,
        "loss_mwh": int(row.loss_mwh) if completed else -1,
    }


def simulate_fault_trial(
    trades: pd.DataFrame,
    *,
    condition: str,
    trial: int,
    config: Mapping[str, Any],
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run one virtual-clock IoT fault/recovery trial through ``IoTGateway``."""

    model = config["transport_model"]
    rng = np.random.default_rng(seed)
    events = _build_events(trades, model, rng)
    primary_events = list(events)
    events, exposures, recovery_delay = _apply_fault(events, condition, model, rng)
    gateway = IoTGateway(strict_sequence=True)
    event_rows: list[dict[str, Any]] = []
    accepted: dict[tuple[str, str], tuple[IoTMessage, int, str]] = {}

    def deliver(event: _TransportEvent) -> None:
        if event.arrival_ms is None:
            event_rows.append(
                {
                    "condition": condition,
                    "trial": trial,
                    "event_id": event.event_id,
                    "event_kind": event.event_kind,
                    "fault_action": event.fault_action,
                    "trade_id": event.trade_id,
                    "direction": event.direction,
                    "device_id": event.message.device_id,
                    "sequence": event.message.sequence,
                    "publish_ms": event.publish_ms,
                    "arrival_ms": np.nan,
                    "virtual_latency_ms": np.nan,
                    "published": event.published,
                    "delivered_to_gateway": False,
                    "gateway_accepted": False,
                    "gateway_reason": "not_delivered",
                }
            )
            return
        receipt = gateway.ingest(event.topic, event.message)
        key = (event.trade_id, event.direction)
        if receipt.accepted and key not in accepted:
            accepted[key] = (event.message, int(event.arrival_ms), event.event_kind)
        event_rows.append(
            {
                "condition": condition,
                "trial": trial,
                "event_id": event.event_id,
                "event_kind": event.event_kind,
                "fault_action": event.fault_action,
                "trade_id": event.trade_id,
                "direction": event.direction,
                "device_id": event.message.device_id,
                "sequence": event.message.sequence,
                "publish_ms": event.publish_ms,
                "arrival_ms": int(event.arrival_ms),
                "virtual_latency_ms": int(event.arrival_ms) - event.publish_ms,
                "published": event.published,
                "delivered_to_gateway": True,
                "gateway_accepted": receipt.accepted,
                "gateway_reason": receipt.reason,
            }
        )

    for event in sorted(
        events,
        key=lambda item: (
            int(item.arrival_ms) if item.arrival_ms is not None else 10**15,
            item.event_id,
        ),
    ):
        deliver(event)

    expected: dict[tuple[str, str], _TransportEvent] = {
        (event.trade_id, event.direction): event for event in primary_events
    }
    initial_missing = sorted(set(expected).difference(accepted))
    max_sequences: dict[str, int] = defaultdict(int)
    for event in primary_events:
        max_sequences[event.message.device_id] = max(
            max_sequences[event.message.device_id], event.message.sequence + 1
        )
    delivered_arrivals = [int(event.arrival_ms) for event in events if event.arrival_ms is not None]
    retry_anchor = (
        max(delivered_arrivals, default=0)
        + int(recovery_delay)
        + int(model["retry_backoff_ms"])
    )
    retry_count = 0
    for retry_order, key in enumerate(initial_missing):
        original = expected[key]
        for attempt in range(1, int(model["maximum_retries"]) + 1):
            device = original.message.device_id
            sequence = max_sequences[device]
            max_sequences[device] += 1
            replacement = IoTMessage.create(
                device_id=device,
                timestamp=original.message.timestamp,
                sequence=sequence,
                measurement_type=original.message.measurement_type,
                values=original.message.values,
                unit=original.message.unit,
                quality_flag=original.message.quality_flag,
            )
            retry_event = _TransportEvent(
                event_id=f"{original.event_id}-R{attempt}",
                trade_id=original.trade_id,
                direction=original.direction,
                topic=original.topic,
                message=replacement,
                publish_ms=retry_anchor + retry_order * int(model["message_spacing_ms"]),
                arrival_ms=(
                    retry_anchor
                    + retry_order * int(model["message_spacing_ms"])
                    + int(model["base_latency_ms"])
                ),
                event_kind="recovery_retry",
                fault_action="retransmitted_after_recovery",
            )
            deliver(retry_event)
            retry_count += 1
            if key in accepted:
                break

    rows_by_trade = _trade_row_map(trades)
    primary_accepts = {
        key for key, (_message, _arrival, kind) in accepted.items() if kind != "recovery_retry"
    }
    transaction_rows: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    accounting_failures = 0
    settlement_failures = 0
    completed_count = 0
    deadline_count = 0
    recovered_count = 0
    deadline_ms = int(model["completion_deadline_ms"])
    for trade_id, row in rows_by_trade.items():
        keys = ((trade_id, "sent"), (trade_id, "received"))
        primary_complete = all(key in primary_accepts for key in keys)
        completed = all(key in accepted for key in keys)
        completion_latency: int | None = None
        within_deadline = False
        retries_for_trade = sum(
            1
            for event_row in event_rows
            if event_row["trade_id"] == trade_id
            and event_row["event_kind"] == "recovery_retry"
        )
        identity_ok = False
        settlement_ok = False
        if completed:
            completed_count += 1
            completion_arrival = max(accepted[key][1] for key in keys)
            first_publish = min(expected[key].publish_ms for key in keys)
            completion_latency = completion_arrival - first_publish
            within_deadline = completion_latency <= deadline_ms
            deadline_count += int(within_deadline)
            recovered_count += int(not primary_complete)
            try:
                sent = MeterObservation.from_iot_message(
                    accepted[keys[0]][0], participant_id=str(row.seller_id), source_kind="simulated"
                )
                received = MeterObservation.from_iot_message(
                    accepted[keys[1]][0], participant_id=str(row.buyer_id), source_kind="simulated"
                )
                delivery = reconcile_meter_observations(
                    sent,
                    received,
                    seller_id=str(row.seller_id),
                    buyer_id=str(row.buyer_id),
                    proposed_kwh=_decimal_kwh(int(row.proposed_mwh)),
                    network_approved_kwh=_decimal_kwh(int(row.network_approved_mwh)),
                    network_predicted_loss_kwh=_decimal_kwh(int(row.loss_mwh)),
                )
                identity_ok = delivery.sent_mwh == delivery.received_mwh + delivery.loss_mwh
                settled = settle_delivered_trade(
                    delivery,
                    unit_energy_price=_rate_decimal(int(row.energy_price_microcurrency_per_kwh)),
                    network_charge_per_kwh=_rate_decimal(
                        int(row.network_charge_microcurrency_per_kwh)
                    ),
                )
                settlement_ok = settled.settlement_residual_microcurrency == 0
            except (ValueError, RuntimeError):
                identity_ok = False
                settlement_ok = False
            accounting_failures += int(not identity_ok)
            settlement_failures += int(not settlement_ok)
        audit_records.append(
            _iot_audit_record(
                row,
                condition=condition,
                trial=trial,
                completed=completed,
                within_deadline=within_deadline,
                completion_latency_ms=completion_latency,
                retries=retries_for_trade,
            )
        )
        transaction_rows.append(
            {
                "condition": condition,
                "trial": trial,
                "trade_id": trade_id,
                "primary_completed": primary_complete,
                "eventually_completed": completed,
                "recovered_after_fault": completed and not primary_complete,
                "within_deadline": within_deadline,
                "completion_latency_ms": np.nan if completion_latency is None else completion_latency,
                "retry_messages": retries_for_trade,
                "energy_identity_ok": identity_ok,
                "settlement_balance_ok": settlement_ok,
            }
        )

    tree = MerkleTree.from_records(audit_records)
    verified = sum(
        verify_proof(record, tree.proof(index), tree.root_hex)
        for index, record in enumerate(audit_records)
    )
    mutated = dict(audit_records[0])
    mutated["terminal_state"] = (
        "failed_closed" if mutated["terminal_state"] == "completed" else "completed"
    )
    tamper_detected = not verify_proof(mutated, tree.proof(0), tree.root_hex)
    completion_latencies = [
        int(row["completion_latency_ms"])
        for row in transaction_rows
        if bool(row["eventually_completed"])
    ]
    recovery_attempted = len(initial_missing) > 0
    recovery_success = recovery_attempted and completed_count == len(trades)
    metrics = {
        "condition": condition,
        "trial": trial,
        "seed": seed,
        "source_trades": len(trades),
        "fault_exposures": exposures,
        "published_messages": sum(bool(row["published"]) for row in event_rows),
        "gateway_deliveries": sum(bool(row["delivered_to_gateway"]) for row in event_rows),
        "gateway_accepted_messages": gateway.accepted_count,
        "gateway_rejected_messages": gateway.rejected_count,
        "gateway_duplicate_rejections": gateway.duplicate_count,
        "gateway_out_of_order_rejections": gateway.out_of_order_count,
        "retry_messages": retry_count,
        "primary_completed_trades": sum(bool(row["primary_completed"]) for row in transaction_rows),
        "eventually_completed_trades": completed_count,
        "deadline_completed_trades": deadline_count,
        "recovered_trades": recovered_count,
        "recovery_attempted": recovery_attempted,
        "recovery_success": recovery_success,
        "mean_completion_latency_ms": float(np.mean(completion_latencies)),
        "p95_completion_latency_ms": _percentile(completion_latencies, 95),
        "max_completion_latency_ms": max(completion_latencies),
        "audit_records": len(audit_records),
        "audit_proofs_verified": verified,
        "audit_integrity_rate": verified / len(audit_records),
        "tamper_control_detected": tamper_detected,
        "energy_identity_failures": accounting_failures,
        "settlement_balance_failures": settlement_failures,
    }
    audit_metadata = {
        "condition": condition,
        "trial": trial,
        "record_count": len(audit_records),
        "merkle_root_sha256": tree.root_hex,
        "proofs_verified": verified,
        "tamper_control_detected": tamper_detected,
    }
    return metrics, event_rows, transaction_rows, audit_metadata


def _timestamp_with_offset(timestamp: pd.Timestamp, seconds: int) -> str:
    value = timestamp.to_pydatetime() + timedelta(seconds=int(seconds))
    return value.isoformat().replace("+00:00", "Z")


def _meter_observation(
    *,
    meter_id: str,
    trade_id: str,
    participant_id: str,
    side: MeterSide,
    timestamp: str,
    energy_mwh: int,
    quality_flag: str,
) -> MeterObservation:
    return MeterObservation(
        schema_version="objective3.meter.v1",
        meter_id=meter_id,
        trade_id=trade_id,
        participant_id=participant_id,
        side=side,
        timestamp=timestamp,
        energy_mwh=int(energy_mwh),
        source_kind="simulated",
        quality_flag=quality_flag,
    )


def _meter_audit_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "objective3.reviewer-revision-meter-audit.v1",
        "condition": str(raw["condition"]),
        "trial": int(raw["trial"]),
        "trade_id": str(raw["trade_id"]),
        "fault_exposed": bool(raw["fault_exposed"]),
        "policy_outcome": str(raw["policy_outcome"]),
        "policy_reason": str(raw["policy_reason"]),
        "true_sent_mwh": int(raw["true_sent_mwh"]),
        "true_received_mwh": int(raw["true_received_mwh"]),
        "observed_sent_mwh": int(raw["observed_sent_mwh"]),
        "observed_received_mwh": int(raw["observed_received_mwh"]),
        "settlement_error_microcurrency": int(raw["settlement_error_microcurrency"]),
        "settlement_residual_microcurrency": int(raw["settlement_residual_microcurrency"]),
    }


def simulate_meter_trial(
    trades: pd.DataFrame,
    *,
    condition: str,
    trial: int,
    config: Mapping[str, Any],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one imperfect-meter trial with tolerance checks and fail-closed policy."""

    if condition not in METER_CONDITIONS:
        raise ValueError(f"unknown meter condition: {condition}")
    model = config["meter_model"]
    rng = np.random.default_rng(seed)
    population = list(range(len(trades)))
    exposed_indices = set()
    if condition != "perfect_meter_control":
        exposed_indices = set(
            _selected_indices(rng, population, float(model["fault_fraction"]))
        )
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(trades.itertuples(index=False)):
        exposed = index in exposed_indices
        true_sent = int(row.sent_mwh)
        true_received = int(row.received_mwh)
        observed_sent: int | None = true_sent
        observed_received: int | None = true_received
        redundant_received: int | None = true_received
        sent_timestamp = _timestamp_with_offset(pd.Timestamp(row.timestamp), 0)
        received_timestamp = sent_timestamp
        quality = "good"
        if exposed and condition == "calibration_bias":
            ppm = int(model["calibration_bias_ppm"])
            observed_sent = max(0, int(round(true_sent * (1 + ppm / 1_000_000))))
            observed_received = max(0, int(round(true_received * (1 + ppm / 1_000_000))))
            redundant_received = observed_received
            quality = "estimated"
        elif exposed and condition == "measurement_noise":
            ppm = int(round(rng.normal(0.0, float(model["noise_sigma_ppm"]))))
            observed_sent = max(0, int(round(true_sent * (1 + ppm / 1_000_000))))
            observed_received = max(0, int(round(true_received * (1 + ppm / 1_000_000))))
            redundant_received = observed_received
            quality = "estimated"
        elif exposed and condition == "clock_skew":
            received_timestamp = _timestamp_with_offset(
                pd.Timestamp(row.timestamp), int(model["clock_skew_seconds"])
            )
        elif exposed and condition == "measurement_dropout":
            observed_received = None
            redundant_received = None
            quality = "missing"
        elif exposed and condition == "conflicting_observations":
            delta = max(
                1,
                int(
                    round(
                        true_received
                        * int(model["conflicting_observation_delta_ppm"])
                        / 1_000_000
                    )
                ),
            )
            redundant_received = true_received + delta
            quality = "bad"

        sent_tolerance = max(
            int(model["energy_tolerance_floor_mwh"]),
            int(round(true_sent * int(model["energy_tolerance_ppm"]) / 1_000_000)),
        )
        received_tolerance = max(
            int(model["energy_tolerance_floor_mwh"]),
            int(round(true_received * int(model["energy_tolerance_ppm"]) / 1_000_000)),
        )
        reasons: list[str] = []
        if observed_sent is None or observed_received is None:
            reasons.append("missing_observation")
        else:
            if abs(observed_sent - true_sent) > sent_tolerance:
                reasons.append("sent_energy_outside_tolerance")
            if abs(observed_received - true_received) > received_tolerance:
                reasons.append("received_energy_outside_tolerance")
            if observed_received > observed_sent:
                reasons.append("received_exceeds_sent")
            if redundant_received is not None and abs(redundant_received - observed_received) > received_tolerance:
                reasons.append("conflicting_redundant_observation")
            sent_time = datetime.fromisoformat(sent_timestamp.replace("Z", "+00:00"))
            received_time = datetime.fromisoformat(received_timestamp.replace("Z", "+00:00"))
            if abs((received_time - sent_time).total_seconds()) > int(
                model["timestamp_tolerance_seconds"]
            ):
                reasons.append("clock_skew_outside_tolerance")
        accepted = not reasons
        energy_rate = int(row.energy_price_microcurrency_per_kwh)
        network_rate = int(row.network_charge_microcurrency_per_kwh)
        # Match production settlement exactly: each ledger leg is rounded
        # independently before buyer payment is formed from their integer sum.
        ideal_payment = _charge_micro(true_received, energy_rate) + _charge_micro(
            true_received, network_rate
        )
        unprotected_payment = (
            None
            if observed_received is None
            else _charge_micro(int(observed_received), energy_rate)
            + _charge_micro(int(observed_received), network_rate)
        )
        unprotected_error = (
            0 if unprotected_payment is None else int(unprotected_payment - ideal_payment)
        )
        settlement_error = 0
        settlement_residual = 0
        identity_ok = False
        balance_ok = False
        actual_payment: int | None = None
        if accepted:
            try:
                sent_observation = _meter_observation(
                    meter_id=f"{row.seller_id}-smart-meter",
                    trade_id=str(row.trade_id),
                    participant_id=str(row.seller_id),
                    side=MeterSide.SELLER_SENT,
                    timestamp=sent_timestamp,
                    energy_mwh=int(observed_sent),
                    quality_flag=quality,
                )
                received_observation = _meter_observation(
                    meter_id=f"{row.buyer_id}-smart-meter",
                    trade_id=str(row.trade_id),
                    participant_id=str(row.buyer_id),
                    side=MeterSide.BUYER_RECEIVED,
                    timestamp=received_timestamp,
                    energy_mwh=int(observed_received),
                    quality_flag=quality,
                )
                delivery = reconcile_meter_observations(
                    sent_observation,
                    received_observation,
                    seller_id=str(row.seller_id),
                    buyer_id=str(row.buyer_id),
                    proposed_kwh=_decimal_kwh(int(row.proposed_mwh)),
                    network_approved_kwh=_decimal_kwh(int(row.network_approved_mwh)),
                    network_predicted_loss_kwh=_decimal_kwh(int(row.loss_mwh)),
                    approved_tolerance_mwh=sent_tolerance,
                )
                settlement = settle_delivered_trade(
                    delivery,
                    unit_energy_price=_rate_decimal(
                        int(row.energy_price_microcurrency_per_kwh)
                    ),
                    network_charge_per_kwh=_rate_decimal(
                        int(row.network_charge_microcurrency_per_kwh)
                    ),
                )
                actual_payment = settlement.buyer_payment_microcurrency
                settlement_error = int(actual_payment - ideal_payment)
                settlement_residual = settlement.settlement_residual_microcurrency
                identity_ok = delivery.sent_mwh == delivery.received_mwh + delivery.loss_mwh
                balance_ok = settlement_residual == 0
            except (ValueError, RuntimeError) as exc:
                accepted = False
                reasons.append(f"core_reconciliation_rejection:{type(exc).__name__}")
        policy_outcome = "settled_within_tolerance" if accepted else "rejected_fail_closed"
        raw = {
            "condition": condition,
            "trial": trial,
            "seed": seed,
            "trade_id": str(row.trade_id),
            "fault_exposed": exposed,
            "policy_outcome": policy_outcome,
            "policy_reason": "accepted" if accepted else ";".join(reasons),
            "true_sent_mwh": true_sent,
            "true_received_mwh": true_received,
            "observed_sent_mwh": -1 if observed_sent is None else int(observed_sent),
            "observed_received_mwh": -1 if observed_received is None else int(observed_received),
            "redundant_received_mwh": -1 if redundant_received is None else int(redundant_received),
            "sent_tolerance_mwh": sent_tolerance,
            "received_tolerance_mwh": received_tolerance,
            "timestamp_skew_seconds": int(
                (
                    datetime.fromisoformat(received_timestamp.replace("Z", "+00:00"))
                    - datetime.fromisoformat(sent_timestamp.replace("Z", "+00:00"))
                ).total_seconds()
            ),
            "ideal_buyer_payment_microcurrency": ideal_payment,
            "actual_buyer_payment_microcurrency": -1 if actual_payment is None else actual_payment,
            "unprotected_settlement_error_microcurrency": unprotected_error,
            "settlement_error_microcurrency": settlement_error if accepted else 0,
            "absolute_error_avoided_by_fail_closed_microcurrency": (
                abs(unprotected_error) if not accepted else 0
            ),
            "settlement_residual_microcurrency": settlement_residual,
            "energy_identity_ok": identity_ok if accepted else True,
            "settlement_balance_ok": balance_ok if accepted else True,
            "false_accept_outside_tolerance": accepted and bool(reasons),
        }
        rows.append(raw)

    audit_records = [_meter_audit_record(row) for row in rows]
    tree = MerkleTree.from_records(audit_records)
    verified = 0
    for index, (record, raw) in enumerate(zip(audit_records, rows, strict=True)):
        proof_ok = verify_proof(record, tree.proof(index), tree.root_hex)
        raw["audit_proof_verified"] = proof_ok
        verified += int(proof_ok)
    mutated = dict(audit_records[0])
    mutated["observed_received_mwh"] += 1
    tamper_detected = not verify_proof(mutated, tree.proof(0), tree.root_hex)
    metadata = {
        "condition": condition,
        "trial": trial,
        "record_count": len(audit_records),
        "fault_exposures": len(exposed_indices),
        "merkle_root_sha256": tree.root_hex,
        "proofs_verified": verified,
        "tamper_control_detected": tamper_detected,
    }
    return rows, metadata


def _fault_summary(trials: pd.DataFrame, transactions: pd.DataFrame, order: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in order:
        trial_group = trials.loc[trials["condition"].eq(condition)]
        tx = transactions.loc[transactions["condition"].eq(condition)]
        attempts = len(tx)
        row = {
            "condition": condition,
            "trials": len(trial_group),
            "trade_attempts": attempts,
            "fault_exposures": int(trial_group["fault_exposures"].sum()),
            "eventual_completion_pct": 100.0 * float(tx["eventually_completed"].mean()),
            "deadline_completion_pct": 100.0 * float(tx["within_deadline"].mean()),
            "primary_completion_pct": 100.0 * float(tx["primary_completed"].mean()),
            "recovered_trades": int(tx["recovered_after_fault"].sum()),
            "retry_messages_per_trade": float(tx["retry_messages"].sum() / attempts),
            "gateway_rejections_per_100_publishes": (
                100.0
                * float(trial_group["gateway_rejected_messages"].sum())
                / float(trial_group["published_messages"].sum())
            ),
            "mean_virtual_completion_latency_ms": float(
                tx.loc[tx["eventually_completed"], "completion_latency_ms"].mean()
            ),
            "p95_virtual_completion_latency_ms": _percentile(
                tx.loc[tx["eventually_completed"], "completion_latency_ms"], 95
            ),
            "audit_integrity_pct": (
                100.0
                * float(trial_group["audit_proofs_verified"].sum())
                / float(trial_group["audit_records"].sum())
            ),
            "tamper_controls_detected": int(trial_group["tamper_control_detected"].sum()),
            "energy_identity_failures": int(trial_group["energy_identity_failures"].sum()),
            "settlement_balance_failures": int(
                trial_group["settlement_balance_failures"].sum()
            ),
        }
        rows.append(row)
    summary = pd.DataFrame(rows)
    baseline = summary.loc[summary["condition"].eq("no_fault_control")].iloc[0]
    summary["deadline_completion_change_pp"] = (
        summary["deadline_completion_pct"] - baseline["deadline_completion_pct"]
    )
    summary["p95_latency_increase_ms"] = (
        summary["p95_virtual_completion_latency_ms"]
        - baseline["p95_virtual_completion_latency_ms"]
    )
    return summary


def _meter_summary(raw: pd.DataFrame, order: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in order:
        group = raw.loc[raw["condition"].eq(condition)]
        settled = group["policy_outcome"].eq("settled_within_tolerance")
        rows.append(
            {
                "condition": condition,
                "records": len(group),
                "fault_exposures": int(group["fault_exposed"].sum()),
                "settled_records": int(settled.sum()),
                "fail_closed_records": int((~settled).sum()),
                "settlement_acceptance_pct": 100.0 * float(settled.mean()),
                "fail_closed_pct": 100.0 * float((~settled).mean()),
                "mean_absolute_settlement_error_microcurrency": float(
                    group.loc[settled, "settlement_error_microcurrency"].abs().mean()
                ),
                "p95_absolute_settlement_error_microcurrency": (
                    _percentile(
                        group.loc[settled, "settlement_error_microcurrency"].abs(), 95
                    )
                    or 0.0
                ),
                "maximum_absolute_settlement_error_microcurrency": int(
                    group.loc[settled, "settlement_error_microcurrency"].abs().max()
                ),
                "unprotected_absolute_error_microcurrency": int(
                    group["unprotected_settlement_error_microcurrency"].abs().sum()
                ),
                "absolute_error_avoided_by_fail_closed_microcurrency": int(
                    group["absolute_error_avoided_by_fail_closed_microcurrency"].sum()
                ),
                "false_accepts_outside_tolerance": int(
                    group["false_accept_outside_tolerance"].sum()
                ),
                "audit_integrity_pct": 100.0 * float(group["audit_proof_verified"].mean()),
                "energy_identity_failures": int((~group["energy_identity_ok"]).sum()),
                "settlement_balance_failures": int(
                    (~group["settlement_balance_ok"]).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _write_table(frame: pd.DataFrame, csv_path: Path, md_path: Path) -> None:
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    # Avoid making the evidence generator depend on pandas' optional tabulate
    # import; the repository's core runtime is sufficient for this renderer.
    def cell(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            rendered = f"{float(value):.6f}".rstrip("0").rstrip(".")
        else:
            rendered = str(value)
        return rendered.replace("|", "\\|").replace("\n", " ")

    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for values in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _plot_fault_summary(summary: pd.DataFrame, path: Path) -> None:
    labels = [value.replace("_", "\n") for value in summary["condition"]]
    x = np.arange(len(summary))
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.2), constrained_layout=True)
    axes[0].bar(x - 0.18, summary["eventual_completion_pct"], width=0.36, label="Eventual")
    axes[0].bar(x + 0.18, summary["deadline_completion_pct"], width=0.36, label="Within deadline")
    axes[0].set_ylabel("Completed trades (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].legend(frameon=False, ncol=2)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x, summary["p95_virtual_completion_latency_ms"], color="#c45a2d")
    axes[1].set_ylabel("Virtual p95 completion latency (ms)")
    axes[1].set_xticks(x, labels, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Deterministic IoT fault-injection and bounded recovery")
    fig.savefig(path, dpi=220, bbox_inches="tight", metadata={"Software": "objective3"})
    plt.close(fig)


def _plot_meter_summary(summary: pd.DataFrame, path: Path) -> None:
    labels = [value.replace("_", "\n") for value in summary["condition"]]
    x = np.arange(len(summary))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    axes[0].bar(x, summary["settlement_acceptance_pct"], color="#2878b5")
    axes[0].set_ylabel("Settlement accepted (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_xticks(x, labels, rotation=20, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(
        x - 0.18,
        summary["unprotected_absolute_error_microcurrency"],
        width=0.36,
        label="Unprotected",
    )
    axes[1].bar(
        x + 0.18,
        summary["absolute_error_avoided_by_fail_closed_microcurrency"],
        width=0.36,
        label="Avoided by fail-closed",
    )
    axes[1].set_ylabel("Absolute payment error (microcurrency)")
    axes[1].set_xticks(x, labels, rotation=20, ha="right", fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Imperfect-meter tolerance and fail-closed settlement")
    fig.savefig(path, dpi=220, bbox_inches="tight", metadata={"Software": "objective3"})
    plt.close(fig)


def _manifest(output_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.sha256.csv":
            rows.append(
                {
                    "relative_path": path.relative_to(output_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(output_dir / "MANIFEST.sha256.csv", index=False, lineterminator="\n")
    return manifest


def run_revision(
    *,
    config_path: Path,
    output_dir: Path,
    root: Path | None = None,
) -> dict[str, Any]:
    """Execute all reviewer-requested IoT and imperfect-meter experiments."""

    root = (root or repository_root()).resolve()
    config_path = config_path.resolve()
    config = load_config(config_path)
    source_path = (root / str(config["source_settlement_csv"])).resolve()
    source = load_source_trades(source_path, str(config["source_case"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = int(config["trials_per_condition"])
    sample_size = int(config["trades_per_trial"])
    seed = int(config["seed"])

    fault_trial_rows: list[dict[str, Any]] = []
    fault_event_rows: list[dict[str, Any]] = []
    fault_transaction_rows: list[dict[str, Any]] = []
    fault_audit_rows: list[dict[str, Any]] = []
    meter_rows: list[dict[str, Any]] = []
    meter_audit_rows: list[dict[str, Any]] = []
    for trial in range(trials):
        sample = _sample_trades(source, sample_size, _derived_seed(seed, "sample", trial))
        for condition in FAULT_CONDITIONS:
            metrics, events, transactions, audit = simulate_fault_trial(
                sample,
                condition=condition,
                trial=trial,
                config=config,
                seed=_derived_seed(seed, "iot", condition, trial),
            )
            fault_trial_rows.append(metrics)
            fault_event_rows.extend(events)
            fault_transaction_rows.extend(transactions)
            fault_audit_rows.append(audit)
        for condition in METER_CONDITIONS:
            raw, audit = simulate_meter_trial(
                sample,
                condition=condition,
                trial=trial,
                config=config,
                seed=_derived_seed(seed, "meter", condition, trial),
            )
            meter_rows.extend(raw)
            meter_audit_rows.append(audit)

    fault_trials = pd.DataFrame(fault_trial_rows)
    fault_events = pd.DataFrame(fault_event_rows)
    fault_transactions = pd.DataFrame(fault_transaction_rows)
    fault_audit = pd.DataFrame(fault_audit_rows)
    meter_raw = pd.DataFrame(meter_rows)
    meter_audit = pd.DataFrame(meter_audit_rows)
    fault_summary = _fault_summary(fault_trials, fault_transactions, FAULT_CONDITIONS)
    meter_summary = _meter_summary(meter_raw, METER_CONDITIONS)

    fault_trials.to_csv(output_dir / "iot_fault_trials.csv", index=False, lineterminator="\n")
    fault_events.to_csv(output_dir / "iot_fault_events.csv", index=False, lineterminator="\n")
    fault_transactions.to_csv(
        output_dir / "iot_fault_transactions.csv", index=False, lineterminator="\n"
    )
    fault_audit.to_csv(output_dir / "iot_fault_audit_roots.csv", index=False, lineterminator="\n")
    meter_raw.to_csv(output_dir / "meter_trials.csv", index=False, lineterminator="\n")
    meter_audit.to_csv(output_dir / "meter_audit_roots.csv", index=False, lineterminator="\n")
    _write_table(
        fault_summary,
        output_dir / "iot_fault_summary.csv",
        output_dir / "Table_R1_IoT_Robustness.md",
    )
    _write_table(
        meter_summary,
        output_dir / "meter_summary.csv",
        output_dir / "Table_R2_Meter_Integrity.md",
    )
    fault_summary.to_csv(
        output_dir / "Table_R1_IoT_Robustness.csv", index=False, lineterminator="\n"
    )
    meter_summary.to_csv(
        output_dir / "Table_R2_Meter_Integrity.csv", index=False, lineterminator="\n"
    )
    _plot_fault_summary(fault_summary, output_dir / "Figure_R1_IoT_Robustness.png")
    _plot_meter_summary(meter_summary, output_dir / "Figure_R2_Meter_Integrity.png")

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "evidence_classification": "deterministic_software_fault_injection_over_authoritative_C10_records",
        "latency_classification": "deterministic_virtual_clock_not_measured_MQTT_or_HIL_latency",
        "meter_classification": "simulated_perturbations_of_authoritative_C10_integer_meter_quantities",
        "source_case": str(config["source_case"]),
        "source_path": source_path.relative_to(root).as_posix(),
        "source_sha256": _sha256_file(source_path),
        "source_eligible_rows": len(source),
        "config_path": config_path.relative_to(root).as_posix(),
        "config_sha256": _sha256_file(config_path),
        "implementation_path": Path(__file__).resolve().relative_to(root).as_posix(),
        "implementation_sha256": _sha256_file(Path(__file__).resolve()),
        "seed": seed,
        "trials_per_condition": trials,
        "trades_per_trial": sample_size,
        "iot_fault_conditions": list(FAULT_CONDITIONS),
        "meter_conditions": list(METER_CONDITIONS),
        "limitations": [
            "fault transport is deterministic software injection rather than measured broker or hardware impairment",
            "meter errors are simulated perturbations rather than calibrated physical-meter measurements",
            "successful eventual recovery assumes retry and endpoint recovery within the configured bound",
        ],
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    manifest = _manifest(output_dir)
    return {
        "fault_summary": fault_summary,
        "meter_summary": meter_summary,
        "metadata": metadata,
        "manifest": manifest,
    }


__all__ = [
    "FAULT_CONDITIONS",
    "METER_CONDITIONS",
    "load_config",
    "load_source_trades",
    "run_revision",
    "simulate_fault_trial",
    "simulate_meter_trial",
]
