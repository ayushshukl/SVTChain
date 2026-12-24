"""Gateway-backed current-state boundary for the C7 digital testbed.

The simulator may know which dataset rows become visible at the current logical
time so it can emulate devices.  The scheduler receives only the messages that
have traversed the configured transport and were accepted by :class:`IoTGateway`.
No future session object or future PV row crosses this boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from objective3.blockchain.besu import PlanAnchor, BesuSubmissionResult
from objective3.blockchain.canonical import canonical_hash
from objective3.scheduling.state import (
    EVSession,
    decode_gateway_state_subunits,
    encode_gateway_state_subunits,
)

from .evcs_emulator import EVCSEmulator
from .gateway import IoTGateway
from .mqtt_broker_config import MessageTransport
from .pv_emulator import PVEmulator


@dataclass(frozen=True, slots=True)
class StateBoundaryMetrics:
    intervals: int
    published_messages: int
    transport: str
    is_real_mqtt: bool
    boundary_runtime_ms: float
    plan_commitments_created: int
    successful_plan_receipts: int
    deliveries_started_after_commitment: int
    deliveries_completed: int


class GatewayStateBoundary:
    """Publish current PV/EVCS state and reconstruct scheduler inputs from MQTT.

    ``read_current_state`` deliberately accepts only currently connected EVs.
    This makes accidental future-session disclosure impossible at the method
    boundary. Missing, stale, duplicated, or malformed current messages cause a
    hard failure instead of falling back to the simulator's in-memory state.
    """

    def __init__(
        self,
        transport: MessageTransport,
        gateway: IoTGateway,
        *,
        plan_submitter: Callable[[PlanAnchor], BesuSubmissionResult] | None = None,
        require_successful_plan_commitment: bool = False,
    ) -> None:
        if require_successful_plan_commitment and plan_submitter is None:
            raise ValueError("a required pre-delivery commitment needs a configured submitter")
        self.transport = transport
        self.gateway = gateway
        self.plan_submitter = plan_submitter
        self.require_successful_plan_commitment = require_successful_plan_commitment
        self._pv = {microgrid: PVEmulator(microgrid) for microgrid in ("MG1", "MG2", "MG3", "MG4", "MG5")}
        self._evcs: dict[str, EVCSEmulator] = {}
        self._published_messages = 0
        self._intervals = 0
        self._runtime_ns = 0
        self._current_records: dict[int, tuple[dict[str, object], ...]] = {}
        self._plan_records: list[dict[str, object]] = []
        self._plan_index_by_timestamp: dict[int, int] = {}
        self._control_events: list[dict[str, object]] = []
        self.transport.subscribe("#", self.gateway.ingest)

    @property
    def metrics(self) -> StateBoundaryMetrics:
        return StateBoundaryMetrics(
            intervals=self._intervals,
            published_messages=self._published_messages,
            transport=self.transport.transport_name,
            is_real_mqtt=self.transport.is_real_mqtt,
            boundary_runtime_ms=self._runtime_ns / 1_000_000.0,
            plan_commitments_created=len(self._plan_records),
            successful_plan_receipts=sum(
                record.get("submission_status") == "success"
                for record in self._plan_records
            ),
            deliveries_started_after_commitment=sum(
                bool(record.get("delivery_started_after_commitment"))
                for record in self._plan_records
            ),
            deliveries_completed=sum(
                bool(record.get("delivery_completed"))
                for record in self._plan_records
            ),
        )

    @property
    def plan_records(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(record) for record in self._plan_records)

    @property
    def control_events(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(event) for event in self._control_events)

    def _record_event(
        self,
        event: str,
        timestamp: pd.Timestamp,
        *,
        interval_id: str | None = None,
    ) -> None:
        logical_time = pd.Timestamp(timestamp).tz_convert("UTC")
        self._control_events.append(
            {
                "sequence": len(self._control_events) + 1,
                "event": event,
                "timestamp": logical_time.isoformat(),
                "interval_id": interval_id,
                "monotonic_ns": perf_counter_ns(),
            }
        )

    def read_current_state(
        self,
        timestamp: pd.Timestamp,
        connected_sessions: Sequence[EVSession],
        current_pv_kw: Mapping[str, float],
        microgrids: Sequence[str],
    ) -> tuple[list[EVSession], dict[str, float]]:
        started = perf_counter_ns()
        logical_time = pd.Timestamp(timestamp)
        if logical_time.tzinfo is None:
            raise ValueError("gateway logical timestamp must be timezone-aware")
        expected_microgrids = tuple(str(value) for value in microgrids)
        if set(current_pv_kw) != set(expected_microgrids):
            raise ValueError("current PV state must contain exactly the configured microgrids")
        session_ids = [session.session_id for session in connected_sessions]
        if len(session_ids) != len(set(session_ids)):
            raise ValueError("connected session identifiers must be unique")
        if any(not session.is_connected(logical_time) for session in connected_sessions):
            raise ValueError("state publisher received a session not connected at the current time")

        for microgrid in expected_microgrids:
            emulator = self._pv.setdefault(microgrid, PVEmulator(microgrid))
            self.transport.publish(
                emulator.topic,
                emulator.observe(
                    logical_time.to_pydatetime(),
                    encode_gateway_state_subunits(float(current_pv_kw[microgrid])),
                ),
            )
            self._published_messages += 1
        for session in connected_sessions:
            emulator = self._evcs.setdefault(
                session.session_id,
                EVCSEmulator(session.microgrid_id, session.session_id),
            )
            self.transport.publish(
                emulator.topic,
                emulator.observe(
                    logical_time.to_pydatetime(),
                    0,
                    connected=True,
                    remaining_energy_mwh=encode_gateway_state_subunits(
                        float(session.remaining_energy_kwh)
                    ),
                    departure_timestamp=session.departure.isoformat(),
                    session_id=session.session_id,
                    arrival_timestamp=session.arrival.isoformat(),
                    requested_energy_mwh=encode_gateway_state_subunits(
                        session.requested_energy_kwh
                    ),
                    max_charging_power_mw=encode_gateway_state_subunits(
                        session.max_charging_kw
                    ),
                ),
            )
            self._published_messages += 1
        wait = getattr(self.transport, "wait_for_delivery", None)
        if callable(wait) and not wait():
            raise RuntimeError("transport did not deliver current-state messages to the gateway")

        canonical_time = logical_time.tz_convert("UTC").isoformat().replace("+00:00", "Z")
        records = [
            record
            for record in self.gateway.snapshot(at_or_before=canonical_time).messages
            if record["timestamp"] == canonical_time
        ]
        self._current_records[int(logical_time.tz_convert("UTC").value)] = tuple(records)
        pv_state: dict[str, float] = {}
        observed_sessions: list[EVSession] = []
        for record in records:
            measurement_type = record["measurement_type"]
            values = record["values"]
            if measurement_type == "pv_power":
                device = str(record["device_id"])
                if not device.endswith("-pv-meter"):
                    raise ValueError("PV gateway device identifier is malformed")
                microgrid = device.removesuffix("-pv-meter")
                if microgrid in pv_state:
                    raise ValueError(f"duplicate current PV message for {microgrid}")
                pv_state[microgrid] = decode_gateway_state_subunits(
                    values["power_mw"]
                )
            elif measurement_type == "evcs_state" and bool(values.get("connected")):
                required = {
                    "session_id",
                    "arrival_timestamp",
                    "departure_timestamp",
                    "requested_energy_mwh",
                    "remaining_energy_mwh",
                    "max_charging_power_mw",
                }
                if not required.issubset(values):
                    raise ValueError("EVCS gateway state is missing scheduler fields")
                session_id = str(values["session_id"])
                device = str(record["device_id"])
                suffix = f"-{session_id}"
                if not device.endswith(suffix):
                    raise ValueError("EVCS gateway device/session identity mismatch")
                microgrid = device[: -len(suffix)]
                remaining = decode_gateway_state_subunits(
                    values["remaining_energy_mwh"]
                )
                requested = decode_gateway_state_subunits(
                    values["requested_energy_mwh"]
                )
                observed_sessions.append(
                    EVSession(
                        session_id=session_id,
                        microgrid_id=microgrid,
                        arrival=pd.Timestamp(str(values["arrival_timestamp"])),
                        departure=pd.Timestamp(str(values["departure_timestamp"])),
                        requested_energy_kwh=requested,
                        observed_delivered_energy_kwh=requested,
                        max_charging_kw=decode_gateway_state_subunits(
                            values["max_charging_power_mw"]
                        ),
                        timezone="gateway_message",
                        source_file="gateway_message",
                        remaining_energy_kwh=remaining,
                        served_energy_kwh=max(0.0, requested - remaining),
                    )
                )

        if set(pv_state) != set(expected_microgrids):
            raise RuntimeError("gateway snapshot lacks a complete current PV state")
        expected_sessions = set(session_ids)
        observed_ids = {session.session_id for session in observed_sessions}
        if observed_ids != expected_sessions or len(observed_sessions) != len(expected_sessions):
            raise RuntimeError(
                "gateway snapshot connected-EV state differs from currently revealed devices"
            )
        self._intervals += 1
        self._runtime_ns += perf_counter_ns() - started
        self._record_event("gateway_state_accepted", logical_time)
        return sorted(observed_sessions, key=lambda item: item.session_id), pv_state

    def commit_plan(
        self,
        timestamp: pd.Timestamp,
        connected_sessions: Sequence[EVSession],
        current_pv_kw: Mapping[str, float],
        pv_safe_kw: np.ndarray,
        future_ev_kw: np.ndarray,
        actions_kwh: Mapping[str, float],
        forecast_label: str,
        market_network_decision: Mapping[str, object],
    ) -> PlanAnchor:
        """Create, and optionally submit, a plan commitment before delivery.

        Every committed payload uses explicit integer physical units.  The
        state records are exactly the messages accepted at this logical time;
        actual delivery/meter/settlement values are deliberately unavailable.
        """

        logical_time = pd.Timestamp(timestamp)
        if logical_time.tzinfo is None:
            raise ValueError("plan commitment timestamp must be timezone-aware")
        utc_time = logical_time.tz_convert("UTC")
        key = int(utc_time.value)
        state_records = self._current_records.get(key)
        if state_records is None:
            raise RuntimeError("current gateway state must be accepted before plan commitment")
        pv_matrix = np.asarray(pv_safe_kw, dtype=float)
        ev_matrix = np.asarray(future_ev_kw, dtype=float)
        if pv_matrix.shape != ev_matrix.shape or pv_matrix.ndim != 2:
            raise ValueError("plan forecast matrices must be two-dimensional and aligned")
        if not np.isfinite(pv_matrix).all() or not np.isfinite(ev_matrix).all():
            raise ValueError("plan forecast matrices must be finite")
        if (pv_matrix < -1e-12).any() or (ev_matrix < -1e-12).any():
            raise ValueError("plan forecast matrices must be non-negative")
        if not isinstance(market_network_decision, Mapping):
            raise ValueError("plan requires a market/network decision mapping")
        decision_payload = dict(market_network_decision)
        required_decision_fields = {
            "schema_version",
            "timestamp_utc",
            "case",
            "microgrid_decisions",
            "trades",
            "network_state",
        }
        if required_decision_fields.difference(decision_payload):
            raise ValueError("market/network decision is missing commitment fields")
        if decision_payload["schema_version"] != "objective3-market-network-decision/1.0":
            raise ValueError("unsupported market/network decision schema")
        supported_cases = {
            "C7_FULL_DIGITAL_TESTBED",
            "C12_RISK_DIGITAL_TESTBED",
        }
        decision_case = str(decision_payload["case"])
        if decision_case not in supported_cases:
            raise ValueError(
                "pre-delivery market/network decision must describe C7 or C12"
            )
        if pd.Timestamp(str(decision_payload["timestamp_utc"])).tz_convert("UTC") != utc_time:
            raise ValueError("market/network decision timestamp differs from the plan origin")

        state_payload = {
            "schema_version": "objective3-current-state-commitment/1.0",
            "timestamp_utc": utc_time.isoformat(),
            "accepted_messages": list(state_records),
        }
        pv_payload = {
            "schema_version": "objective3-pv-safe-forecast-commitment/1.0",
            "power_mw": [
                [encode_gateway_state_subunits(value) for value in row]
                for row in pv_matrix
            ],
        }
        ev_payload = {
            "schema_version": "objective3-future-ev-commitment/1.0",
            "power_mw": [
                [encode_gateway_state_subunits(value) for value in row]
                for row in ev_matrix
            ],
        }
        uncertainty_payload = {
            "schema_version": "objective3-uncertainty-policy-commitment/1.0",
            "forecast_label": str(forecast_label),
            "safe_inputs_committed": True,
        }
        market_network_decision_commitment = canonical_hash(
            decision_payload, require_schema_version=True
        )
        schedule_payload = {
            "schema_version": "objective3-charge-trade-network-schedule-commitment/2.0",
            "charge_energy_mwh": {
                str(session_id): encode_gateway_state_subunits(float(value))
                for session_id, value in sorted(actions_kwh.items())
            },
            "connected_session_ids": sorted(
                str(session.session_id) for session in connected_sessions
            ),
            "current_pv_power_mw": {
                str(microgrid): encode_gateway_state_subunits(float(value))
                for microgrid, value in sorted(current_pv_kw.items())
            },
            "market_network_decision_commitment": market_network_decision_commitment,
            "market_network_decision": decision_payload,
        }
        state_commitment = canonical_hash(state_payload, require_schema_version=True)
        pv_commitment = canonical_hash(pv_payload, require_schema_version=True)
        ev_commitment = canonical_hash(ev_payload, require_schema_version=True)
        uncertainty_commitment = canonical_hash(
            uncertainty_payload, require_schema_version=True
        )
        schedule_commitment = canonical_hash(
            schedule_payload, require_schema_version=True
        )
        interval_id = canonical_hash(
            {
                "schema_version": "objective3-plan-interval-id/1.0",
                "timestamp_utc": utc_time.isoformat(),
                "state_commitment": state_commitment,
            },
            require_schema_version=True,
        )
        anchor = PlanAnchor(
            interval_id=interval_id,
            state_commitment=state_commitment,
            pv_forecast_commitment=pv_commitment,
            ev_forecast_commitment=ev_commitment,
            uncertainty_commitment=uncertainty_commitment,
            schedule_commitment=schedule_commitment,
            logical_timestamp=int(utc_time.timestamp()),
        )
        commitment_started_ns = perf_counter_ns()
        submission = self.plan_submitter(anchor) if self.plan_submitter else None
        commitment_completed_ns = perf_counter_ns()
        record: dict[str, object] = {
            "schema_version": "objective3-plan-commitment-record/1.0",
            "timestamp": utc_time.isoformat(),
            "logical_timestamp": anchor.logical_timestamp,
            "interval_id": interval_id,
            "state_commitment": state_commitment,
            "pv_forecast_commitment": pv_commitment,
            "ev_forecast_commitment": ev_commitment,
            "uncertainty_commitment": uncertainty_commitment,
            "schedule_commitment": schedule_commitment,
            "market_network_decision_commitment": market_network_decision_commitment,
            "state_payload": state_payload,
            "pv_forecast_payload": pv_payload,
            "ev_forecast_payload": ev_payload,
            "uncertainty_payload": uncertainty_payload,
            "schedule_payload": schedule_payload,
            "commitment_timing": "before_physical_session_delivery",
            "causal_execution_order": (
                "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
            ),
            "commitment_started_monotonic_ns": commitment_started_ns,
            "commitment_completed_monotonic_ns": commitment_completed_ns,
            "delivery_started_after_commitment": False,
            "delivery_started_monotonic_ns": None,
            "delivery_completed": False,
            "delivery_completed_monotonic_ns": None,
            "submission_status": submission.status if submission else "not_configured",
            "receipt_status": 1 if submission and submission.successful else None,
            "transaction_hash": submission.transaction_hash if submission else None,
            "gas_used": submission.gas_used if submission else None,
            "latency_ms": submission.latency_ms if submission else None,
            "latency_microseconds": (
                int(round(submission.latency_ms * 1_000))
                if submission and submission.latency_ms is not None
                else None
            ),
            "block_number": submission.block_number if submission else None,
            "error": submission.error if submission else None,
        }
        self._plan_records.append(record)
        self._plan_index_by_timestamp[key] = len(self._plan_records) - 1
        self._record_event("plan_commitment_completed", logical_time, interval_id=interval_id)
        if self.require_successful_plan_commitment and (
            submission is None or not submission.successful
        ):
            raise RuntimeError(
                "required pre-delivery Besu plan commitment did not receive a status-1 receipt"
            )
        return anchor

    def mark_delivery_started(self, timestamp: pd.Timestamp, interval_id: str) -> None:
        logical_time = pd.Timestamp(timestamp)
        if logical_time.tzinfo is None:
            raise ValueError("delivery timestamp must be timezone-aware")
        key = int(logical_time.tz_convert("UTC").value)
        index = self._plan_index_by_timestamp.get(key)
        if index is None:
            raise RuntimeError("physical delivery cannot start before plan commitment")
        record = self._plan_records[index]
        if record["interval_id"] != interval_id:
            raise RuntimeError("physical delivery references a different PlanAnchor")
        if record.get("delivery_started_after_commitment"):
            raise RuntimeError("physical delivery already started for this interval")
        started_ns = perf_counter_ns()
        if started_ns < int(record["commitment_completed_monotonic_ns"]):
            raise RuntimeError("physical delivery timing precedes plan commitment")
        record["delivery_started_after_commitment"] = True
        record["delivery_started_monotonic_ns"] = started_ns
        self._record_event("physical_delivery_started", logical_time, interval_id=interval_id)

    def mark_delivery_completed(self, timestamp: pd.Timestamp, interval_id: str) -> None:
        logical_time = pd.Timestamp(timestamp)
        if logical_time.tzinfo is None:
            raise ValueError("delivery timestamp must be timezone-aware")
        key = int(logical_time.tz_convert("UTC").value)
        index = self._plan_index_by_timestamp.get(key)
        if index is None:
            raise RuntimeError("physical delivery has no committed plan")
        record = self._plan_records[index]
        if record["interval_id"] != interval_id:
            raise RuntimeError("completed delivery references a different PlanAnchor")
        if not record.get("delivery_started_after_commitment"):
            raise RuntimeError("physical delivery completion precedes delivery start")
        if record.get("delivery_completed"):
            raise RuntimeError("physical delivery already completed for this interval")
        completed_ns = perf_counter_ns()
        if completed_ns < int(record["delivery_started_monotonic_ns"]):
            raise RuntimeError("physical delivery completion timing is invalid")
        record["delivery_completed"] = True
        record["delivery_completed_monotonic_ns"] = completed_ns
        self._record_event("physical_delivery_completed", logical_time, interval_id=interval_id)


__all__ = ["GatewayStateBoundary", "StateBoundaryMetrics"]
