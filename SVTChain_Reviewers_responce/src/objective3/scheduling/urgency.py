from __future__ import annotations

import math

import pandas as pd

from .state import EVSession


def remaining_slots(session: EVSession, timestamp: pd.Timestamp, slot_minutes: int) -> int:
    minutes = (session.departure - pd.Timestamp(timestamp)).total_seconds() / 60.0
    return max(0, int(math.ceil(minutes / slot_minutes)))


def minimum_required_now_kwh(session: EVSession, timestamp: pd.Timestamp, slot_minutes: int) -> float:
    slots = remaining_slots(session, timestamp, slot_minutes)
    future_capacity = max(0, slots - 1) * session.max_charging_kw * slot_minutes / 60.0
    return max(0.0, float(session.remaining_energy_kwh) - future_capacity)


def urgency_score(session: EVSession, timestamp: pd.Timestamp, slot_minutes: int) -> float:
    slots = remaining_slots(session, timestamp, slot_minutes)
    capacity = max(slots * session.max_charging_kw * slot_minutes / 60.0, 1e-9)
    utilization = min(1.0, float(session.remaining_energy_kwh) / capacity)
    deadline = 1.0 / max(slots, 1)
    must_now = minimum_required_now_kwh(session, timestamp, slot_minutes)
    must_fraction = must_now / max(session.max_charging_kw * slot_minutes / 60.0, 1e-9)
    score = 0.55 * utilization + 0.25 * deadline + 0.20 * min(1.0, must_fraction)
    return float(min(1.0, max(0.0, score)))

