"""Canonical integer-unit serialization and SHA-256 commitments."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from enum import Enum
import hashlib
import json
import math
import unicodedata
from typing import Any, Mapping


class CanonicalizationError(ValueError):
    """Raised when a value has no unambiguous canonical representation."""


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise CanonicalizationError("datetime values must declare a timezone")
    normalized = value.astimezone(timezone.utc).isoformat(timespec="microseconds")
    if normalized.endswith(".000000+00:00"):
        return normalized.replace(".000000+00:00", "Z")
    return normalized.replace("+00:00", "Z")


def _normalize(value: Any, path: str = "$") -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError(f"{path}: NaN and Infinity are forbidden")
        raise CanonicalizationError(
            f"{path}: floating-point audit values are forbidden; convert to an explicit integer unit"
        )
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise CanonicalizationError(f"{path}: NaN and Infinity are forbidden")
        if value != value.to_integral_value():
            raise CanonicalizationError(
                f"{path}: non-integral Decimal requires explicit scaling before serialization"
            )
        return int(value)
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, datetime):
        return _timestamp(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Enum):
        return _normalize(value.value, path)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "0x" + bytes(value).hex()
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalizationError(f"{path}: object keys must be strings")
            canonical_key = unicodedata.normalize("NFC", key)
            if canonical_key in normalized:
                raise CanonicalizationError(f"{path}: duplicate key after Unicode normalization")
            normalized[canonical_key] = _normalize(item, f"{path}.{canonical_key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize(item, f"{path}[{index}]") for index, item in enumerate(value)]
    raise CanonicalizationError(f"{path}: unsupported type {type(value).__name__}")


def canonical_json(value: Any, *, require_schema_version: bool = False) -> str:
    """Serialize with UTF-8-compatible JSON, sorted keys, and no float values."""

    normalized = _normalize(value)
    if require_schema_version:
        if not isinstance(normalized, dict) or not isinstance(
            normalized.get("schema_version"), str
        ):
            raise CanonicalizationError("audit objects require an explicit schema_version")
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_bytes(value: Any, *, require_schema_version: bool = False) -> bytes:
    return canonical_json(value, require_schema_version=require_schema_version).encode("utf-8")


def canonical_hash(value: Any, *, require_schema_version: bool = False) -> str:
    """Return the lowercase SHA-256 hex commitment of canonical bytes."""

    return hashlib.sha256(
        canonical_bytes(value, require_schema_version=require_schema_version)
    ).hexdigest()


sha256_commitment = canonical_hash
canonical_serialize = canonical_bytes


def to_scaled_integer(
    value: int | str | Decimal,
    *,
    scale: int,
    rounding: str = ROUND_HALF_EVEN,
) -> int:
    """Convert a decimal string/Decimal to an explicit scaled integer.

    Binary floats are rejected so the caller must make its rounding intent
    explicit at the dataset boundary.
    """

    if isinstance(scale, bool) or not isinstance(scale, int) or scale <= 0:
        raise CanonicalizationError("scale must be a positive integer")
    if isinstance(value, bool) or isinstance(value, float):
        raise CanonicalizationError("use a decimal string or Decimal, not a binary float")
    try:
        decimal_value = Decimal(value)
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise CanonicalizationError("value is not a valid finite decimal") from exc
    if not decimal_value.is_finite():
        raise CanonicalizationError("NaN and Infinity are forbidden")
    scaled = (decimal_value * scale).quantize(Decimal("1"), rounding=rounding)
    return int(scaled)

