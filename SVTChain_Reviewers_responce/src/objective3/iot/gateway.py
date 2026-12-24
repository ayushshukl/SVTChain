"""Validated current-state gateway used by the production scheduler boundary."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import time
from typing import Callable

from .schemas import IoTMessage, SchemaValidationError, validate_topic


@dataclass(frozen=True, slots=True)
class GatewayReceipt:
    accepted: bool
    reason: str
    device_id: str | None
    sequence: int | None
    receive_latency_ms: float | None


@dataclass(frozen=True, slots=True)
class GatewaySnapshot:
    logical_timestamp: str | None
    messages: tuple[dict[str, object], ...]
    accepted_count: int
    rejected_count: int
    state_sha256: str


class IoTGateway:
    """Rejects malformed, duplicate, and out-of-order sensor messages."""

    def __init__(self, *, strict_sequence: bool = True) -> None:
        self.strict_sequence = strict_sequence
        self._last_sequence: dict[str, int] = {}
        self._latest: dict[tuple[str, str], IoTMessage] = {}
        self._history: list[IoTMessage] = []
        self._listeners: list[Callable[[IoTMessage], object]] = []
        self.accepted_count = 0
        self.rejected_count = 0
        self.duplicate_count = 0
        self.out_of_order_count = 0
        self.receive_latencies_ms: list[float] = []

    def add_listener(self, listener: Callable[[IoTMessage], object]) -> None:
        self._listeners.append(listener)

    def ingest(
        self, topic: str, payload: bytes | str | IoTMessage, published_ns: int | None = None
    ) -> GatewayReceipt:
        received_ns = time.perf_counter_ns()
        try:
            message = payload if isinstance(payload, IoTMessage) else IoTMessage.from_json(payload)
            validate_topic(topic, message)
        except SchemaValidationError as exc:
            self.rejected_count += 1
            return GatewayReceipt(False, f"schema/topic rejection: {exc}", None, None, None)

        previous = self._last_sequence.get(message.device_id)
        if previous is not None and message.sequence <= previous:
            self.rejected_count += 1
            if message.sequence == previous:
                self.duplicate_count += 1
                reason = "duplicate sequence"
            else:
                self.out_of_order_count += 1
                reason = "out-of-order sequence"
            if self.strict_sequence:
                return GatewayReceipt(False, reason, message.device_id, message.sequence, None)
        self._last_sequence[message.device_id] = max(message.sequence, previous or 0)
        self._latest[(message.device_id, message.measurement_type)] = message
        self._history.append(message)
        self.accepted_count += 1
        latency = None
        if published_ns is not None:
            latency = max(0.0, (received_ns - published_ns) / 1_000_000)
            self.receive_latencies_ms.append(latency)
        for listener in tuple(self._listeners):
            listener(message)
        return GatewayReceipt(True, "accepted", message.device_id, message.sequence, latency)

    @property
    def history(self) -> tuple[IoTMessage, ...]:
        return tuple(self._history)

    def latest(self, device_id: str, measurement_type: str) -> IoTMessage | None:
        return self._latest.get((device_id, measurement_type))

    def snapshot(self, at_or_before: str | None = None) -> GatewaySnapshot:
        cutoff: datetime | None = None
        if at_or_before is not None:
            normalized = IoTMessage.create(
                device_id="snapshot-clock",
                timestamp=at_or_before,
                sequence=0,
                measurement_type="scheduler_command",
                values={"probe": 0},
                unit="unitless",
            ).timestamp
            cutoff = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        candidates: dict[tuple[str, str], IoTMessage] = {}
        for message in self._history:
            when = datetime.fromisoformat(message.timestamp.replace("Z", "+00:00"))
            if cutoff is None or when <= cutoff:
                candidates[(message.device_id, message.measurement_type)] = message
        records = tuple(
            candidates[key].to_dict()
            for key in sorted(candidates, key=lambda item: (item[0], item[1]))
        )
        encoded = json.dumps(
            records, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        logical = max((record["timestamp"] for record in records), default=None)
        return GatewaySnapshot(
            logical_timestamp=logical,
            messages=records,
            accepted_count=self.accepted_count,
            rejected_count=self.rejected_count,
            state_sha256=hashlib.sha256(encoded).hexdigest(),
        )

    def metrics(self, *, transport: str, is_real_mqtt: bool) -> dict[str, object]:
        ordered = sorted(self.receive_latencies_ms)

        def percentile(fraction: float) -> float | None:
            if not ordered:
                return None
            index = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
            return ordered[index]

        return {
            "transport": transport,
            "is_real_mqtt": is_real_mqtt,
            "latency_scope": (
                "broker_publish_to_gateway_receive"
                if is_real_mqtt
                else "in_process_callback_only_not_mqtt"
            ),
            "accepted_messages": self.accepted_count,
            "rejected_messages": self.rejected_count,
            "duplicate_messages": self.duplicate_count,
            "out_of_order_messages": self.out_of_order_count,
            "latency_samples": len(ordered),
            "mean_latency_ms": sum(ordered) / len(ordered) if ordered else None,
            "p50_latency_ms": percentile(0.50),
            "p95_latency_ms": percentile(0.95),
            "max_latency_ms": ordered[-1] if ordered else None,
        }

