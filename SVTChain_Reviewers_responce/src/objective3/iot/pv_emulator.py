"""PV meter emulator using integer milliwatt observations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ._base import DeviceEmulator
from .schemas import IoTMessage, MeasurementType, QualityFlag


@dataclass(slots=True)
class PVEmulator(DeviceEmulator):
    microgrid_id: str = "MG1"

    def __init__(self, microgrid_id: str) -> None:
        DeviceEmulator.__init__(self, f"{microgrid_id}-pv-meter", MeasurementType.PV_POWER, "mW")
        self.microgrid_id = microgrid_id

    @property
    def topic(self) -> str:
        return f"mg/{self.microgrid_id}/pv"

    def observe(
        self,
        timestamp: str | datetime,
        power_mw: int,
        *,
        quality_flag: QualityFlag | str = QualityFlag.GOOD,
    ) -> IoTMessage:
        if isinstance(power_mw, bool) or not isinstance(power_mw, int) or power_mw < 0:
            raise ValueError("PV power_mw must be a non-negative integer")
        return self.make_message(timestamp, {"power_mw": power_mw}, quality_flag=quality_flag)

