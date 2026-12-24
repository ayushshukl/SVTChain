from __future__ import annotations

import pandas as pd

from .state import EVSession
from .urgency import minimum_required_now_kwh


def uncontrolled_first_action(
    sessions: list[EVSession], timestamp: pd.Timestamp, slot_minutes: int
) -> dict[str, float]:
    dt = slot_minutes / 60.0
    return {
        session.session_id: min(float(session.remaining_energy_kwh), session.max_charging_kw * dt)
        for session in sessions
        if session.is_connected(timestamp)
    }


def reactive_urgency_first_action(
    sessions: list[EVSession], timestamp: pd.Timestamp, slot_minutes: int
) -> dict[str, float]:
    dt = slot_minutes / 60.0
    result = {}
    for session in sessions:
        if not session.is_connected(timestamp):
            continue
        must = minimum_required_now_kwh(session, timestamp, slot_minutes)
        # Reactive urgency exposes only the minimum charge needed now to keep
        # the session deadline feasible. It intentionally does not use any
        # future-arrival forecast.
        result[session.session_id] = min(float(session.remaining_energy_kwh), must)
    return result


def uncontrolled_profile(
    sessions: list[EVSession],
    timeline: pd.DatetimeIndex,
    microgrids: list[str],
    slot_minutes: int,
    *,
    require_complete: bool = True,
) -> pd.DataFrame:
    """Construct deterministic earliest-charge demand for a fixed session set.

    Normal scored scenarios require every aligned session to be physically
    serviceable.  Deliberate overload/early-departure stresses may instead
    retain genuine unmet demand; callers must opt into that behavior
    explicitly so infeasibility is measured rather than fabricated away.
    """
    state = [session.copy() for session in sessions]
    dt = slot_minutes / 60.0
    rows = []
    for timestamp in timeline:
        energy = {microgrid: 0.0 for microgrid in microgrids}
        for session in state:
            if session.is_connected(timestamp):
                energy[session.microgrid_id] += session.deliver(
                    min(float(session.remaining_energy_kwh), session.max_charging_kw * dt), dt
                )
        rows.append({"timestamp": timestamp, **{mg: energy[mg] / dt for mg in microgrids}})
    remaining = sum(float(session.remaining_energy_kwh) for session in state)
    if require_complete and remaining > 1e-8:
        raise AssertionError(f"Uncontrolled profile ended with {remaining} kWh unmet")
    return pd.DataFrame(rows)
