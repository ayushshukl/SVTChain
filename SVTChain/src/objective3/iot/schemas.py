"""Strict, versioned schemas for Objective 3 IoT messages."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import math
import re
from typing import Any, Mapping

SCHEMA_VERSION = "1.0"
MESSAGE_FIELDS = frozenset(
    {
        "schema_version",
        "device_id",
        "timestamp",
        "sequence",
        "measurement_type",
        "values",
        "unit",
        "quality_flag",
    }
)
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
_UNIT = re.compile(r"^[A-Za-z0-9%][A-Za-z0-9%_.*/^() -]{0,31}$")


class SchemaValidationError(ValueError):
    """Raised when a message does not satisfy the wire schema."""


class MeasurementType(str, Enum):
    PV_POWER = "pv_power"
    EVCS_STATE = "evcs_state"
    METER_ENERGY = "meter_energy"
    FEEDER_TELEMETRY = "feeder_telemetry"
    SCHEDULER_COMMAND = "scheduler_command"
    TRADE_PROPOSED = "trade_proposed"
    TRADE_EXECUTED = "trade_executed"


class QualityFlag(str, Enum):
    GOOD = "good"
    ESTIMATED = "estimated"
    INTERPOLATED = "interpolated"
    MISSING = "missing"
    BAD = "bad"


def normalize_timestamp(value: str | datetime) -> str:
    """Return a timezone-aware timestamp in canonical UTC RFC 3339 form."""

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value:
        candidate = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError as exc:
            raise SchemaValidationError("timestamp must be valid ISO 8601") from exc
    else:
        raise SchemaValidationError("timestamp must be a non-empty ISO 8601 string")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SchemaValidationError("timestamp must include an explicit timezone")
    utc = parsed.astimezone(timezone.utc)
    rendered = utc.isoformat(timespec="microseconds")
    if rendered.endswith(".000000+00:00"):
        rendered = rendered.replace(".000000+00:00", "Z")
    else:
        rendered = rendered.replace("+00:00", "Z")
    return rendered


def _validate_scalar(name: str, value: Any) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SchemaValidationError(f"values.{name} must not be NaN or Infinity")
        return
    raise SchemaValidationError(
        f"values.{name} must be a JSON scalar; nested/untyped values are not allowed"
    )


@dataclass(frozen=True, slots=True)
class IoTMessage:
    """Validated wire message shared by every emulated sensing endpoint."""

    schema_version: str
    device_id: str
    timestamp: str
    sequence: int
    measurement_type: str
    values: Mapping[str, Any]
    unit: str
    quality_flag: str

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaValidationError(
                f"unsupported schema_version {self.schema_version!r}; expected {SCHEMA_VERSION!r}"
            )
        if not isinstance(self.device_id, str) or not _IDENTIFIER.fullmatch(self.device_id):
            raise SchemaValidationError("device_id has an invalid format")
        object.__setattr__(self, "timestamp", normalize_timestamp(self.timestamp))
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise SchemaValidationError("sequence must be a non-negative integer")
        allowed_types = {member.value for member in MeasurementType}
        if self.measurement_type not in allowed_types:
            raise SchemaValidationError(
                f"measurement_type must be one of {sorted(allowed_types)}"
            )
        if not isinstance(self.values, Mapping) or not self.values:
            raise SchemaValidationError("values must be a non-empty object")
        copied: dict[str, Any] = {}
        for key, value in self.values.items():
            if not isinstance(key, str) or not _IDENTIFIER.fullmatch(key):
                raise SchemaValidationError("every values key must be a valid identifier")
            _validate_scalar(key, value)
            copied[key] = value
        object.__setattr__(self, "values", copied)
        if not isinstance(self.unit, str) or not _UNIT.fullmatch(self.unit):
            raise SchemaValidationError("unit must be a short explicit unit string")
        allowed_quality = {member.value for member in QualityFlag}
        if self.quality_flag not in allowed_quality:
            raise SchemaValidationError(
                f"quality_flag must be one of {sorted(allowed_quality)}"
            )

    @classmethod
    def create(
        cls,
        *,
        device_id: str,
        timestamp: str | datetime,
        sequence: int,
        measurement_type: MeasurementType | str,
        values: Mapping[str, Any],
        unit: str,
        quality_flag: QualityFlag | str = QualityFlag.GOOD,
        schema_version: str = SCHEMA_VERSION,
    ) -> "IoTMessage":
        return cls(
            schema_version=schema_version,
            device_id=device_id,
            timestamp=normalize_timestamp(timestamp),
            sequence=sequence,
            measurement_type=(
                measurement_type.value
                if isinstance(measurement_type, MeasurementType)
                else measurement_type
            ),
            values=dict(values),
            unit=unit,
            quality_flag=(
                quality_flag.value if isinstance(quality_flag, QualityFlag) else quality_flag
            ),
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "IoTMessage":
        if not isinstance(raw, Mapping):
            raise SchemaValidationError("message must be a JSON object")
        fields = set(raw)
        missing = MESSAGE_FIELDS - fields
        unknown = fields - MESSAGE_FIELDS
        if missing or unknown:
            details = []
            if missing:
                details.append(f"missing fields: {sorted(missing)}")
            if unknown:
                details.append(f"unknown fields: {sorted(unknown)}")
            raise SchemaValidationError("; ".join(details))
        return cls(**{field: raw[field] for field in MESSAGE_FIELDS})

    @classmethod
    def from_json(cls, payload: str | bytes | bytearray) -> "IoTMessage":
        try:
            raw = json.loads(
                payload,
                parse_constant=lambda token: (_ for _ in ()).throw(
                    SchemaValidationError(f"non-finite JSON number {token!r} is forbidden")
                ),
            )
        except SchemaValidationError:
            raise
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
            raise SchemaValidationError("payload is not valid JSON") from exc
        return cls.from_mapping(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "device_id": self.device_id,
            "timestamp": self.timestamp,
            "sequence": self.sequence,
            "measurement_type": self.measurement_type,
            "values": dict(self.values),
            "unit": self.unit,
            "quality_flag": self.quality_flag,
        }

    def to_json_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")


def validate_message(raw: Mapping[str, Any] | str | bytes) -> IoTMessage:
    """Validate an object or JSON payload and return an immutable message."""

    if isinstance(raw, Mapping):
        return IoTMessage.from_mapping(raw)
    return IoTMessage.from_json(raw)


def validate_topic(topic: str, message: IoTMessage) -> None:
    """Validate that a supported topic agrees with its measurement type."""

    parts = topic.split("/")
    expected: str | None = None
    if len(parts) == 3 and parts[0] == "mg" and parts[2] == "pv":
        expected = MeasurementType.PV_POWER.value
    elif len(parts) == 4 and parts[0] == "mg" and parts[2] == "evcs":
        expected = MeasurementType.EVCS_STATE.value
    elif len(parts) == 3 and parts[0] == "mg" and parts[2] == "meter":
        expected = MeasurementType.METER_ENERGY.value
    elif topic == "network/feeder":
        expected = MeasurementType.FEEDER_TELEMETRY.value
    elif topic == "scheduler/command":
        expected = MeasurementType.SCHEDULER_COMMAND.value
    elif topic == "trade/proposed":
        expected = MeasurementType.TRADE_PROPOSED.value
    elif topic == "trade/executed":
        expected = MeasurementType.TRADE_EXECUTED.value
    else:
        raise SchemaValidationError(f"unsupported topic {topic!r}")
    if message.measurement_type != expected:
        raise SchemaValidationError(
            f"topic {topic!r} requires measurement_type {expected!r}, "
            f"got {message.measurement_type!r}"
        )

