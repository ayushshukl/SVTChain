from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StressScenario:
    name: str
    pv_scale: float = 1.0
    ev_scale: float = 1.0
    cloud_drop: bool = False
    arrival_burst: bool = False
    early_departure_minutes: int = 0
    grid_limit_scale: float = 1.0
    exchange_limit_scale: float = 1.0
    branch_limit_scale: float = 1.0
    line_outage: bool = False
    outage_branch_id: str = "L23"
    rapid_ramp: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("stress scenario name cannot be empty")
        for field_name in (
            "pv_scale",
            "ev_scale",
            "grid_limit_scale",
            "exchange_limit_scale",
            "branch_limit_scale",
        ):
            value = float(getattr(self, field_name))
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be finite and positive")
        if self.early_departure_minutes < 0:
            raise ValueError("early_departure_minutes cannot be negative")
        if self.line_outage and not self.outage_branch_id.strip():
            raise ValueError("line-outage stress requires an explicit reference branch ID")


def standard_stress_scenarios() -> list[StressScenario]:
    return [
        StressScenario("normal"),
        StressScenario("pv_minus_10", pv_scale=0.9),
        StressScenario("pv_minus_20", pv_scale=0.8),
        StressScenario("midday_cloud_drop", cloud_drop=True),
        StressScenario("rapid_ramp", rapid_ramp=True),
        StressScenario("high_surplus", pv_scale=1.2),
        StressScenario("ev_plus_10", ev_scale=1.1),
        StressScenario("ev_plus_20", ev_scale=1.2),
        StressScenario("arrival_burst", arrival_burst=True),
        StressScenario("early_departure", early_departure_minutes=30),
        StressScenario("pcc_stress", grid_limit_scale=0.8),
        StressScenario(
            "tie_congestion",
            exchange_limit_scale=0.7,
            branch_limit_scale=0.05,
        ),
        StressScenario("high_loading", ev_scale=1.2, grid_limit_scale=0.8),
        StressScenario("line_outage", line_outage=True),
        StressScenario("low_pv_high_ev", pv_scale=0.8, ev_scale=1.2),
        StressScenario(
            "forecast_error_congestion",
            pv_scale=0.8,
            exchange_limit_scale=0.7,
            branch_limit_scale=0.05,
        ),
        StressScenario("ev_surge_low_pv", pv_scale=0.8, ev_scale=1.2, arrival_burst=True),
        StressScenario("outage_forecast_error", pv_scale=0.8, line_outage=True),
    ]


def _causal_rapid_ramp_multiplier(timestamps: pd.Series) -> np.ndarray:
    """Return a deterministic clock-only PV ramp multiplier for each row.

    The output at time ``t`` uses only ``t`` itself: PV ramps from 100% to 25%
    between 10:30 and 11:00 local time, remains at 25% until 12:30, and returns
    to 100% by 13:00. No future PV value, difference, or centered window is read.
    """

    parsed = pd.to_datetime(timestamps, errors="raise")
    minute = (
        parsed.dt.hour.to_numpy(float) * 60.0
        + parsed.dt.minute.to_numpy(float)
        + parsed.dt.second.to_numpy(float) / 60.0
    )
    ramp_down = np.clip((minute - 630.0) / 30.0, 0.0, 1.0)
    ramp_up = np.clip((minute - 750.0) / 30.0, 0.0, 1.0)
    return 1.0 - 0.75 * ramp_down + 0.75 * ramp_up


def apply_stress(
    scenario: StressScenario,
    sessions: pd.DataFrame,
    pv: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    altered_sessions = sessions.copy()
    altered_pv = pv.copy()
    mg_columns = [column for column in pv if column.startswith("MG")]
    altered_pv[mg_columns] = altered_pv[mg_columns] * scenario.pv_scale
    if scenario.cloud_drop:
        ts = pd.to_datetime(altered_pv["timestamp"])
        mask = ts.dt.hour.between(11, 13)
        altered_pv.loc[mask, mg_columns] *= 0.35
    if scenario.rapid_ramp:
        if "timestamp" not in altered_pv:
            raise ValueError("rapid-ramp stress requires a timestamp column")
        multiplier = _causal_rapid_ramp_multiplier(altered_pv["timestamp"])
        altered_pv.loc[:, mg_columns] = altered_pv[mg_columns].mul(multiplier, axis=0)
    altered_sessions["requested_energy_kwh"] *= scenario.ev_scale
    altered_sessions["observed_delivered_energy_kwh"] *= scenario.ev_scale
    if scenario.early_departure_minutes:
        altered_sessions["departure"] = pd.to_datetime(altered_sessions["departure"]) - pd.Timedelta(minutes=scenario.early_departure_minutes)
        altered_sessions = altered_sessions[altered_sessions["departure"] > pd.to_datetime(altered_sessions["arrival"])].copy()
    if scenario.arrival_burst and len(altered_sessions):
        ts = pd.to_datetime(altered_sessions["arrival"])
        burst_day = ts.dt.floor("D").mode().iloc[0]
        mask = ts.dt.floor("D") == burst_day
        altered_sessions.loc[mask, "arrival"] = burst_day + pd.Timedelta(hours=8)
    altered_sessions["stress_name"] = scenario.name
    return altered_sessions, altered_pv
