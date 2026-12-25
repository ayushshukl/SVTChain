"""Shared emulator primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from .schemas import IoTMessage, MeasurementType, QualityFlag


@dataclass(slots=True)
class DeviceEmulator:
    device_id: str
    measurement_type: MeasurementType
    unit: str
    sequence: int = field(default=0, init=False)

    def make_message(
        self,
        timestamp: str | datetime,
        values: Mapping[str, Any],
        *,
        quality_flag: QualityFlag | str = QualityFlag.GOOD,
    ) -> IoTMessage:
        message = IoTMessage.create(
            device_id=self.device_id,
            timestamp=timestamp,
            sequence=self.sequence,
            measurement_type=self.measurement_type,
            values=values,
            unit=self.unit,
            quality_flag=quality_flag,
        )
        self.sequence += 1
        return message

