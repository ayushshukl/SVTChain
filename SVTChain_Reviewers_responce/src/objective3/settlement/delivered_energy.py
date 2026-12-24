"""Separate seller-sent and buyer-received smart-meter observations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from math import isfinite
from typing import Any, Mapping


class MeterSide(str, Enum):
    SELLER_SENT = "seller_sent"
    BUYER_RECEIVED = "buyer_received"


def kwh_to_mwh(value: float | Decimal | str) -> int:
    """Convert kWh to integer mWh with deterministic half-up rounding."""

    decimal_value = Decimal(str(value))
    if not decimal_value.is_finite() or decimal_value < 0:
        raise ValueError("energy must be finite and non-negative")
    # 1 kWh = 1,000 Wh = 1,000,000 mWh.  Keeping the true SI scale is
    # essential because these integers cross the IoT/audit boundary.
    return int(
        (decimal_value * Decimal(1_000_000)).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )


@dataclass(frozen=True)
class MeterObservation:
    schema_version: str
    meter_id: str
    trade_id: str
    participant_id: str
    side: MeterSide
    timestamp: str
    energy_mwh: int
    source_kind: str
    quality_flag: str = "good"
    unit: str = "mWh"

    def __post_init__(self) -> None:
        if not isinstance(self.side, MeterSide):
            object.__setattr__(self, "side", MeterSide(self.side))
        if not all((self.schema_version, self.meter_id, self.trade_id, self.participant_id, self.timestamp)):
            raise ValueError("meter identifiers/timestamp cannot be empty")
        if isinstance(self.energy_mwh, bool) or not isinstance(self.energy_mwh, int) or self.energy_mwh < 0:
            raise ValueError("meter energy must be a non-negative integer mWh value")
        if self.unit != "mWh":
            raise ValueError("canonical meter observation unit is mWh")
        if self.source_kind not in {"measured", "simulated", "derived"}:
            raise ValueError("source_kind must be measured, simulated, or derived")
        try:
            parsed_timestamp = datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("meter timestamp must be ISO-8601") from exc
        if parsed_timestamp.tzinfo is None:
            raise ValueError("meter timestamp must include a timezone offset")

    @classmethod
    def from_iot_message(
        cls,
        message: Any,
        *,
        participant_id: str,
        source_kind: str,
    ) -> "MeterObservation":
        """Adapt a validated smart-meter IoT message without importing IoT code."""

        def attribute(name: str) -> Any:
            if isinstance(message, Mapping):
                return message[name]
            return getattr(message, name)

        values = attribute("values")
        if not isinstance(values, Mapping):
            raise ValueError("IoT meter values must be a mapping")
        if attribute("measurement_type") != "meter_energy":
            raise ValueError("IoT observation is not a meter_energy message")
        if attribute("unit") != "mWh":
            raise ValueError("IoT smart-meter energy must use integer mWh")
        direction = values.get("direction")
        side = {
            "sent": MeterSide.SELLER_SENT,
            "received": MeterSide.BUYER_RECEIVED,
        }.get(direction)
        if side is None:
            raise ValueError("IoT meter direction must be sent or received")
        return cls(
            schema_version="objective3.meter.v1",
            meter_id=str(attribute("device_id")),
            trade_id=str(values["trade_id"]),
            participant_id=participant_id,
            side=side,
            timestamp=str(attribute("timestamp")),
            energy_mwh=values["interval_energy_mwh"],
            source_kind=source_kind,
            quality_flag=str(attribute("quality_flag")),
        )

    @property
    def energy_kwh(self) -> float:
        return self.energy_mwh / 1_000_000.0


@dataclass(frozen=True)
class DeliveredEnergyRecord:
    schema_version: str
    trade_id: str
    seller_id: str
    buyer_id: str
    proposed_mwh: int
    network_approved_mwh: int
    sent_mwh: int
    received_mwh: int
    loss_mwh: int
    network_predicted_loss_mwh: int | None
    sent_meter_id: str
    received_meter_id: str
    sent_timestamp: str
    received_timestamp: str
    source_kind: str

    def __post_init__(self) -> None:
        if not all((self.schema_version, self.trade_id, self.seller_id, self.buyer_id)):
            raise ValueError("delivery identifiers cannot be empty")
        integer_values = (
            self.proposed_mwh,
            self.network_approved_mwh,
            self.sent_mwh,
            self.received_mwh,
            self.loss_mwh,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in integer_values):
            raise ValueError("canonical delivery energy must be non-negative integer mWh")
        if self.network_predicted_loss_mwh is not None and (
            isinstance(self.network_predicted_loss_mwh, bool)
            or not isinstance(self.network_predicted_loss_mwh, int)
            or self.network_predicted_loss_mwh < 0
        ):
            raise ValueError("network predicted loss must be non-negative integer mWh")
        if self.network_approved_mwh > self.proposed_mwh + 1:
            raise ValueError("network-approved energy exceeds the proposal")
        if self.sent_mwh > self.network_approved_mwh + 1:
            raise ValueError("sent meter exceeds network-approved energy")
        if self.sent_mwh != self.received_mwh + self.loss_mwh:
            raise ValueError("delivery violates sent = received + loss")
        if self.source_kind not in {"measured", "simulated", "derived"}:
            raise ValueError("delivery source_kind is invalid")
        _timestamp_text(self.sent_timestamp)
        _timestamp_text(self.received_timestamp)

    @property
    def proposed_kwh(self) -> float:
        return self.proposed_mwh / 1_000_000.0

    @property
    def scheduled_kwh(self) -> float:
        return self.proposed_kwh

    @property
    def network_approved_kwh(self) -> float:
        return self.network_approved_mwh / 1_000_000.0

    @property
    def approved_sent_kwh(self) -> float:
        return self.network_approved_kwh

    @property
    def sent_kwh(self) -> float:
        return self.sent_mwh / 1_000_000.0

    @property
    def received_kwh(self) -> float:
        return self.received_mwh / 1_000_000.0

    @property
    def delivered_kwh(self) -> float:
        return self.received_kwh

    @property
    def loss_kwh(self) -> float:
        return self.loss_mwh / 1_000_000.0

    @property
    def loss_pct(self) -> float:
        return 0.0 if self.sent_mwh == 0 else 100.0 * self.loss_mwh / self.sent_mwh

    @property
    def loss_identity_residual_mwh(self) -> int:
        return self.sent_mwh - self.received_mwh - self.loss_mwh

    @property
    def delivery_shortfall_mwh(self) -> int:
        return self.network_approved_mwh - self.received_mwh


def _timestamp_text(value: datetime | str) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("meter timestamp must be timezone-aware")
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if not str(value):
        raise ValueError("meter timestamp cannot be empty")
    return str(value)


def reconcile_meter_observations(
    sent_observation: MeterObservation,
    received_observation: MeterObservation,
    *,
    seller_id: str,
    buyer_id: str,
    proposed_kwh: float,
    network_approved_kwh: float,
    network_predicted_loss_kwh: float | None = None,
    approved_tolerance_mwh: int = 1,
) -> DeliveredEnergyRecord:
    """Reconcile two physical observations without replacing them by schedule data."""

    if sent_observation.side != MeterSide.SELLER_SENT:
        raise ValueError("first observation must be seller_sent")
    if received_observation.side != MeterSide.BUYER_RECEIVED:
        raise ValueError("second observation must be buyer_received")
    if sent_observation.trade_id != received_observation.trade_id:
        raise ValueError("meter observations reference different trades")
    if sent_observation.participant_id != seller_id or received_observation.participant_id != buyer_id:
        raise ValueError("meter participant does not match seller/buyer")
    if received_observation.energy_mwh > sent_observation.energy_mwh:
        raise ValueError("received meter energy cannot exceed sent meter energy")
    proposed_mwh = kwh_to_mwh(proposed_kwh)
    approved_mwh = kwh_to_mwh(network_approved_kwh)
    if approved_mwh > proposed_mwh + approved_tolerance_mwh:
        raise ValueError("network approval exceeds proposed energy")
    if sent_observation.energy_mwh > approved_mwh + approved_tolerance_mwh:
        raise ValueError("sent meter exceeds network-approved energy")
    predicted_loss = (
        None if network_predicted_loss_kwh is None else kwh_to_mwh(network_predicted_loss_kwh)
    )
    loss_mwh = sent_observation.energy_mwh - received_observation.energy_mwh
    source_kind = (
        sent_observation.source_kind
        if sent_observation.source_kind == received_observation.source_kind
        else "derived"
    )
    record = DeliveredEnergyRecord(
        schema_version="objective3.delivered-energy.v1",
        trade_id=sent_observation.trade_id,
        seller_id=seller_id,
        buyer_id=buyer_id,
        proposed_mwh=proposed_mwh,
        network_approved_mwh=approved_mwh,
        sent_mwh=sent_observation.energy_mwh,
        received_mwh=received_observation.energy_mwh,
        loss_mwh=loss_mwh,
        network_predicted_loss_mwh=predicted_loss,
        sent_meter_id=sent_observation.meter_id,
        received_meter_id=received_observation.meter_id,
        sent_timestamp=sent_observation.timestamp,
        received_timestamp=received_observation.timestamp,
        source_kind=source_kind,
    )
    if record.loss_identity_residual_mwh != 0:
        raise RuntimeError("integer sent/received/loss identity failed")
    return record


def _field(value: Any, *names: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        for name in names:
            if name in value:
                return value[name]
    else:
        for name in names:
            if hasattr(value, name):
                return getattr(value, name)
    return default


def meter_approved_trade(
    approved_trade: Any,
    timestamp: datetime | str,
    *,
    source_kind: str = "derived",
) -> tuple[MeterObservation, MeterObservation, DeliveredEnergyRecord]:
    """Create separate deterministic observations from a network-derived trade.

    This helper is for simulation/replay and labels its provenance explicitly.
    Physical testbed callers should construct observations from actual smart
    meter payloads and call :func:`reconcile_meter_observations` directly.
    """

    trade_id = str(_field(approved_trade, "trade_id"))
    seller_id = str(_field(approved_trade, "seller_id"))
    buyer_id = str(_field(approved_trade, "buyer_id"))
    proposed = float(_field(approved_trade, "proposed_kwh", "scheduled_kwh"))
    approved = float(_field(approved_trade, "approved_sent_kwh", "approved_kwh"))
    received = float(_field(approved_trade, "received_kwh", default=approved))
    loss = float(_field(approved_trade, "loss_kwh", default=max(0.0, approved - received)))
    if not all(isfinite(value) and value >= 0 for value in (proposed, approved, received, loss)):
        raise ValueError("approved trade contains invalid energy")
    timestamp_text = _timestamp_text(timestamp)
    sent = MeterObservation(
        schema_version="objective3.meter.v1",
        meter_id=f"{seller_id}:sent-meter",
        trade_id=trade_id,
        participant_id=seller_id,
        side=MeterSide.SELLER_SENT,
        timestamp=timestamp_text,
        energy_mwh=kwh_to_mwh(approved),
        source_kind=source_kind,
    )
    received_observation = MeterObservation(
        schema_version="objective3.meter.v1",
        meter_id=f"{buyer_id}:received-meter",
        trade_id=trade_id,
        participant_id=buyer_id,
        side=MeterSide.BUYER_RECEIVED,
        timestamp=timestamp_text,
        energy_mwh=kwh_to_mwh(received),
        source_kind=source_kind,
    )
    record = reconcile_meter_observations(
        sent,
        received_observation,
        seller_id=seller_id,
        buyer_id=buyer_id,
        proposed_kwh=proposed,
        network_approved_kwh=approved,
        network_predicted_loss_kwh=loss,
    )
    return sent, received_observation, record


meter_delivery = reconcile_meter_observations
