"""Reference feeder telemetry emulator using integer audit units."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ._base import DeviceEmulator
from .schemas import IoTMessage, MeasurementType, QualityFlag


@dataclass(slots=True)
class FeederEmulator(DeviceEmulator):
    def __init__(self, device_id: str = "reference-feeder-meter") -> None:
        DeviceEmulator.__init__(self, device_id, MeasurementType.FEEDER_TELEMETRY, "integer_SI")

    @property
    def topic(self) -> str:
        return "network/feeder"

    def observe(
        self,
        timestamp: str | datetime,
        *,
        minimum_voltage_millipu: int,
        maximum_current_ma: int,
        loss_energy_mwh: int,
        quality_flag: QualityFlag | str = QualityFlag.GOOD,
    ) -> IoTMessage:
        values = {
            "minimum_voltage_millipu": minimum_voltage_millipu,
            "maximum_current_ma": maximum_current_ma,
            "loss_energy_mwh": loss_energy_mwh,
        }
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values.values()):
            raise ValueError("feeder telemetry values must be non-negative integers")
        return self.make_message(timestamp, values, quality_flag=quality_flag)

