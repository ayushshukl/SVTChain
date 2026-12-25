from __future__ import annotations

import pandas as pd

from .state import EVSession


def required_energy_inside_horizon(
    session: EVSession,
    origin: pd.Timestamp,
    horizon_slots: int,
    slot_minutes: int,
    *,
    terminal_margin_kwh: float = 0.0,
) -> float:
    """Minimum energy that must be scheduled within the current horizon.

    The remaining energy after the horizon may not exceed the maximum energy
    physically deliverable before departure.  A non-negative terminal margin
    can make the constraint deliberately conservative.
    """

    if horizon_slots <= 0 or slot_minutes <= 0:
        raise ValueError("horizon_slots and slot_minutes must be positive")
    if terminal_margin_kwh < 0:
        raise ValueError("terminal_margin_kwh cannot be negative")
    horizon_end = pd.Timestamp(origin) + pd.Timedelta(
        minutes=int(horizon_slots) * int(slot_minutes)
    )
    hours_after = max(
        0.0,
        (pd.Timestamp(session.departure) - horizon_end).total_seconds() / 3600.0,
    )
    recoverable_after = float(session.max_charging_kw) * hours_after
    required = max(
        0.0,
        float(session.remaining_energy_kwh) - recoverable_after + float(terminal_margin_kwh),
    )
    return min(float(session.remaining_energy_kwh), required)


def terminal_feasibility_margin_kwh(
    session: EVSession,
    scheduled_inside_horizon_kwh: float,
    origin: pd.Timestamp,
    horizon_slots: int,
    slot_minutes: int,
) -> float:
    required = required_energy_inside_horizon(
        session,
        origin,
        horizon_slots,
        slot_minutes,
    )
    return float(scheduled_inside_horizon_kwh) - required
