"""Hash-chain and Merkle verification for audit replay."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .canonical import canonical_bytes, canonical_hash
from .merkle import MerkleTree

AUDIT_SCHEMA_VERSION = "objective3-audit-event/1.0"
STAGE_ORDER = {
    "forecast": 0,
    "schedule": 1,
    "network": 2,
    "delivery": 3,
    "settlement": 4,
}


def _utc(value: str | datetime) -> str:
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    else:
        parsed = value
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("audit timestamp must include a timezone")
    rendered = parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")
    return (
        rendered.replace(".000000+00:00", "Z")
        if rendered.endswith(".000000+00:00")
        else rendered.replace("+00:00", "Z")
    )


@dataclass(frozen=True, slots=True)
class AuditEvent:
    schema_version: str
    sequence: int
    stage: str
    timestamp: str
    previous_sha256: str | None
    payload: Mapping[str, Any]
    commitment_sha256: str

    @classmethod
    def create(
        cls,
        *,
        sequence: int,
        stage: str,
        timestamp: str | datetime,
        payload: Mapping[str, Any],
        previous_sha256: str | None,
    ) -> "AuditEvent":
        body = {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "sequence": sequence,
            "stage": stage,
            "timestamp": _utc(timestamp),
            "previous_sha256": previous_sha256,
            "payload": dict(payload),
        }
        return cls(**body, commitment_sha256=canonical_hash(body, require_schema_version=True))

    def body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sequence": self.sequence,
            "stage": self.stage,
            "timestamp": self.timestamp,
            "previous_sha256": self.previous_sha256,
            "payload": dict(self.payload),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.body(), "commitment_sha256": self.commitment_sha256}

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "AuditEvent":
        required = {
            "schema_version",
            "sequence",
            "stage",
            "timestamp",
            "previous_sha256",
            "payload",
            "commitment_sha256",
        }
        if set(raw) != required:
            raise ValueError("audit event has missing or unknown fields")
        return cls(**{key: raw[key] for key in required})


@dataclass(frozen=True, slots=True)
class ReplayVerification:
    valid: bool
    event_count: int
    final_commitment_sha256: str | None
    merkle_root: str | None
    errors: tuple[str, ...]


class AuditTrail:
    def __init__(self) -> None:
        self._events: list[AuditEvent] = []

    @property
    def events(self) -> tuple[AuditEvent, ...]:
        return tuple(self._events)

    def append(
        self, stage: str, timestamp: str | datetime, payload: Mapping[str, Any]
    ) -> AuditEvent:
        if stage not in STAGE_ORDER:
            raise ValueError(f"unknown audit stage {stage!r}")
        if self._events and STAGE_ORDER[stage] < STAGE_ORDER[self._events[-1].stage]:
            raise ValueError("audit stages cannot move backwards")
        event = AuditEvent.create(
            sequence=len(self._events),
            stage=stage,
            timestamp=timestamp,
            payload=payload,
            previous_sha256=(self._events[-1].commitment_sha256 if self._events else None),
        )
        self._events.append(event)
        return event

    def verify(self, expected_merkle_root: str | None = None) -> ReplayVerification:
        return verify_audit_trail(self._events, expected_merkle_root=expected_merkle_root)

    def merkle_tree(self) -> MerkleTree:
        return MerkleTree.from_records([event.to_dict() for event in self._events])

    def write_jsonl(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            for event in self._events:
                handle.write(canonical_bytes(event.to_dict()).decode("utf-8") + "\n")

    @classmethod
    def read_jsonl(cls, path: str | Path) -> "AuditTrail":
        trail = cls()
        with Path(path).open(encoding="utf-8") as handle:
            trail._events = [AuditEvent.from_mapping(json.loads(line)) for line in handle if line.strip()]
        return trail


def verify_audit_trail(
    events: Iterable[AuditEvent | Mapping[str, Any]],
    *,
    expected_merkle_root: str | None = None,
) -> ReplayVerification:
    materialized = [
        event if isinstance(event, AuditEvent) else AuditEvent.from_mapping(event)
        for event in events
    ]
    errors: list[str] = []
    previous: str | None = None
    previous_stage = -1
    for index, event in enumerate(materialized):
        if event.schema_version != AUDIT_SCHEMA_VERSION:
            errors.append(f"event {index}: unsupported schema_version")
        if event.sequence != index:
            errors.append(f"event {index}: non-contiguous sequence {event.sequence}")
        if event.previous_sha256 != previous:
            errors.append(f"event {index}: previous commitment mismatch")
        expected = canonical_hash(event.body(), require_schema_version=True)
        if event.commitment_sha256 != expected:
            errors.append(f"event {index}: commitment mismatch")
        stage_number = STAGE_ORDER.get(event.stage)
        if stage_number is None:
            errors.append(f"event {index}: unknown stage")
        elif stage_number < previous_stage:
            errors.append(f"event {index}: stage order moved backwards")
        else:
            previous_stage = stage_number
        previous = event.commitment_sha256
    root = MerkleTree.from_records([event.to_dict() for event in materialized]).root_hex if materialized else None
    if expected_merkle_root is not None and root != expected_merkle_root:
        errors.append("Merkle root mismatch")
    return ReplayVerification(
        valid=not errors,
        event_count=len(materialized),
        final_commitment_sha256=previous,
        merkle_root=root,
        errors=tuple(errors),
    )


AuditReplay = AuditTrail

