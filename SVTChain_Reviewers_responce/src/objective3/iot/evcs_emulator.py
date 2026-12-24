"""EV charging endpoint emulator."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ._base import DeviceEmulator
from .schemas import IoTMessage, MeasurementType, QualityFlag


@dataclass(slots=True)
class EVCSEmulator(DeviceEmulator):
    microgrid_id: str = "MG1"
    charger_id: str = "EVCS1"

    def __init__(self, microgrid_id: str, charger_id: str) -> None:
        DeviceEmulator.__init__(
            self, f"{microgrid_id}-{charger_id}", MeasurementType.EVCS_STATE, "mW"
        )
        self.microgrid_id = microgrid_id
        self.charger_id = charger_id

    @property
    def topic(self) -> str:
        return f"mg/{self.microgrid_id}/evcs/{self.charger_id}"

    def observe(
        self,
        timestamp: str | datetime,
        charging_power_mw: int,
        *,
        connected: bool,
        remaining_energy_mwh: int,
        departure_timestamp: str,
        session_id: str | None = None,
        arrival_timestamp: str | None = None,
        requested_energy_mwh: int | None = None,
        max_charging_power_mw: int | None = None,
        quality_flag: QualityFlag | str = QualityFlag.GOOD,
    ) -> IoTMessage:
        integer_values = {
            "charging_power_mw": charging_power_mw,
            "remaining_energy_mwh": remaining_energy_mwh,
        }
        if requested_energy_mwh is not None:
            integer_values["requested_energy_mwh"] = requested_energy_mwh
        if max_charging_power_mw is not None:
            integer_values["max_charging_power_mw"] = max_charging_power_mw
        for name, value in integer_values.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        values: dict[str, object] = {
            "charging_power_mw": charging_power_mw,
            "connected": connected,
            "remaining_energy_mwh": remaining_energy_mwh,
            "departure_timestamp": departure_timestamp,
        }
        optional = {
            "session_id": session_id,
            "arrival_timestamp": arrival_timestamp,
            "requested_energy_mwh": requested_energy_mwh,
            "max_charging_power_mw": max_charging_power_mw,
        }
        values.update({name: value for name, value in optional.items() if value is not None})
        return self.make_message(
            timestamp,
            values,
            quality_flag=quality_flag,
        )
