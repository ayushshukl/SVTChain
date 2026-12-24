"""Forecast-to-settlement evidence envelopes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any, Mapping, Sequence

from .canonical import canonical_bytes, canonical_hash

EVIDENCE_SCHEMA_VERSION = "objective3-evidence/1.0"
REQUIRED_SECTIONS = (
    "forecast_origin",
    "pv_forecast_mw",
    "ev_forecast_mw",
    "uncertainty_bounds",
    "active_ev_state_summary",
    "scheduler_output",
    "proposed_trades",
    "network_validation",
    "meter_observations",
    "loss_mwh",
    "settlement",
    "model_versions",
    "scheduler_version",
    "config_sha256",
)


def _utc_timestamp(value: str | datetime) -> str:
    if isinstance(value, str):
        candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError as exc:
            raise ValueError("evidence timestamp must be ISO 8601") from exc
    else:
        parsed = value
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("evidence timestamp must include a timezone")
    rendered = parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")
    if rendered.endswith(".000000+00:00"):
        return rendered.replace(".000000+00:00", "Z")
    return rendered.replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class EvidenceEnvelope:
    record: Mapping[str, Any]
    commitment_sha256: str

    @classmethod
    def create(cls, record: Mapping[str, Any]) -> "EvidenceEnvelope":
        materialized = dict(record)
        digest = canonical_hash(materialized, require_schema_version=True)
        return cls(record=materialized, commitment_sha256=digest)

    def verify(self) -> bool:
        return self.commitment_sha256 == canonical_hash(
            self.record, require_schema_version=True
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": dict(self.record),
            "commitment_sha256": self.commitment_sha256,
        }

    def to_json_line(self) -> str:
        return canonical_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_json_line(cls, line: str | bytes) -> "EvidenceEnvelope":
        raw = json.loads(line)
        if set(raw) != {"record", "commitment_sha256"}:
            raise ValueError("invalid evidence envelope fields")
        envelope = cls(raw["record"], raw["commitment_sha256"])
        if not envelope.verify():
            raise ValueError("evidence commitment mismatch")
        return envelope


def build_interval_evidence(
    *,
    interval_id: str,
    created_at: str | datetime,
    forecast_origin: str | datetime,
    pv_forecast_mw: Sequence[int],
    ev_forecast_mw: Sequence[int],
    uncertainty_bounds: Mapping[str, Any],
    active_ev_state_summary: Mapping[str, Any],
    scheduler_output: Mapping[str, Any],
    proposed_trades: Sequence[Mapping[str, Any]],
    network_validation: Mapping[str, Any],
    meter_observations: Sequence[Mapping[str, Any]],
    loss_mwh: int,
    settlement: Mapping[str, Any],
    model_versions: Mapping[str, str],
    scheduler_version: str,
    config_sha256: str,
) -> EvidenceEnvelope:
    """Build a complete, integer-unit evidence record.

    Canonical serialization performs the final rejection of any binary float,
    NaN, Infinity, or timezone-naive datetime.
    """

    record = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "interval_id": interval_id,
        "created_at": _utc_timestamp(created_at),
        "forecast_origin": _utc_timestamp(forecast_origin),
        "pv_forecast_mw": list(pv_forecast_mw),
        "ev_forecast_mw": list(ev_forecast_mw),
        "uncertainty_bounds": dict(uncertainty_bounds),
        "active_ev_state_summary": dict(active_ev_state_summary),
        "scheduler_output": dict(scheduler_output),
        "proposed_trades": [dict(trade) for trade in proposed_trades],
        "network_validation": dict(network_validation),
        "meter_observations": [dict(observation) for observation in meter_observations],
        "loss_mwh": loss_mwh,
        "settlement": dict(settlement),
        "model_versions": dict(model_versions),
        "scheduler_version": scheduler_version,
        "config_sha256": config_sha256,
    }
    return EvidenceEnvelope.create(record)


def validate_complete_evidence(record: Mapping[str, Any]) -> None:
    missing = [section for section in REQUIRED_SECTIONS if section not in record]
    if missing:
        raise ValueError(f"evidence is missing required sections: {missing}")
    canonical_bytes(record, require_schema_version=True)

