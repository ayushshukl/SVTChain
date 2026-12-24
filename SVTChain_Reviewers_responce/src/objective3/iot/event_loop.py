"""Deterministic dataset-to-publisher-to-gateway replay loop."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Callable, Iterable, Mapping, Sequence

from .gateway import IoTGateway
from .mqtt_broker_config import MessageTransport
from .schemas import IoTMessage

RowMapper = Callable[[Mapping[str, object], int], Sequence[tuple[str, IoTMessage]]]


@dataclass(frozen=True, slots=True)
class ReplayReport:
    input_rows: int
    published_messages: int
    accepted_messages: int
    rejected_messages: int
    transport: str
    is_real_mqtt: bool
    logical_start: str | None
    logical_end: str | None
    replay_sha256: str
    wall_runtime_ms: float
    latency_metrics: Mapping[str, object]


class DatasetPublisher:
    """Maps already-revealed dataset rows to versioned messages."""

    def __init__(self, transport: MessageTransport, row_mapper: RowMapper) -> None:
        self.transport = transport
        self.row_mapper = row_mapper

    def publish_row(
        self, row: Mapping[str, object], row_index: int
    ) -> tuple[IoTMessage, ...]:
        messages: list[IoTMessage] = []
        for topic, message in self.row_mapper(row, row_index):
            self.transport.publish(topic, message)
            messages.append(message)
        return tuple(messages)


class DeterministicReplay:
    """Replay logical rows without exposing future rows to gateway consumers."""

    def __init__(
        self,
        transport: MessageTransport,
        gateway: IoTGateway,
        row_mapper: RowMapper,
        *,
        acceleration: float = 0.0,
    ) -> None:
        if acceleration < 0:
            raise ValueError("acceleration cannot be negative")
        self.transport = transport
        self.gateway = gateway
        self.publisher = DatasetPublisher(transport, row_mapper)
        self.acceleration = acceleration
        self.transport.subscribe("#", gateway.ingest)

    def run(self, rows: Iterable[Mapping[str, object]]) -> ReplayReport:
        materialized = list(rows)
        previous_timestamp: str | None = None
        logical_timestamps: list[str] = []
        published = 0
        digest = hashlib.sha256()
        started_ns = time.perf_counter_ns()
        for row_index, row in enumerate(materialized):
            row_messages = self.publisher.publish_row(row, row_index)
            for message in row_messages:
                if previous_timestamp is not None and message.timestamp < previous_timestamp:
                    raise ValueError("dataset replay timestamps must be monotone non-decreasing")
                previous_timestamp = message.timestamp
                logical_timestamps.append(message.timestamp)
                digest.update(message.to_json_bytes())
                published += 1
            if self.acceleration > 0 and row_index + 1 < len(materialized):
                time.sleep(1.0 / self.acceleration)
        wait_for_delivery = getattr(self.transport, "wait_for_delivery", None)
        if callable(wait_for_delivery) and not wait_for_delivery():
            raise RuntimeError("transport timed out before all replay messages reached the gateway")
        runtime_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        return ReplayReport(
            input_rows=len(materialized),
            published_messages=published,
            accepted_messages=self.gateway.accepted_count,
            rejected_messages=self.gateway.rejected_count,
            transport=self.transport.transport_name,
            is_real_mqtt=self.transport.is_real_mqtt,
            logical_start=min(logical_timestamps, default=None),
            logical_end=max(logical_timestamps, default=None),
            replay_sha256=digest.hexdigest(),
            wall_runtime_ms=runtime_ms,
            latency_metrics=self.gateway.metrics(
                transport=self.transport.transport_name,
                is_real_mqtt=self.transport.is_real_mqtt,
            ),
        )


def replay_report_to_json(report: ReplayReport) -> str:
    payload = {
        "input_rows": report.input_rows,
        "published_messages": report.published_messages,
        "accepted_messages": report.accepted_messages,
        "rejected_messages": report.rejected_messages,
        "transport": report.transport,
        "is_real_mqtt": report.is_real_mqtt,
        "logical_start": report.logical_start,
        "logical_end": report.logical_end,
        "replay_sha256": report.replay_sha256,
        "wall_runtime_ms": report.wall_runtime_ms,
        "latency_metrics": dict(report.latency_metrics),
    }
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)
