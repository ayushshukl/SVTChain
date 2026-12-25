"""Separate seller-sent and buyer-received energy observations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ._base import DeviceEmulator
from .schemas import IoTMessage, MeasurementType, QualityFlag


@dataclass(slots=True)
class SmartMeterEmulator(DeviceEmulator):
    microgrid_id: str = "MG1"

    def __init__(self, microgrid_id: str) -> None:
        DeviceEmulator.__init__(
            self, f"{microgrid_id}-smart-meter", MeasurementType.METER_ENERGY, "mWh"
        )
        self.microgrid_id = microgrid_id

    @property
    def topic(self) -> str:
        return f"mg/{self.microgrid_id}/meter"

    def observe_trade_energy(
        self,
        timestamp: str | datetime,
        *,
        trade_id: str,
        direction: str,
        interval_energy_mwh: int,
        quality_flag: QualityFlag | str = QualityFlag.GOOD,
    ) -> IoTMessage:
        if direction not in {"sent", "received"}:
            raise ValueError("direction must be 'sent' or 'received'")
        if (
            isinstance(interval_energy_mwh, bool)
            or not isinstance(interval_energy_mwh, int)
            or interval_energy_mwh < 0
        ):
            raise ValueError("interval_energy_mwh must be a non-negative integer")
        return self.make_message(
            timestamp,
            {
                "trade_id": trade_id,
                "direction": direction,
                "interval_energy_mwh": interval_energy_mwh,
            },
            quality_flag=quality_flag,
        )

