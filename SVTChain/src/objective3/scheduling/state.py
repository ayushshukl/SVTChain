from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_HALF_UP
from numbers import Integral
from typing import Mapping, Sequence

import pandas as pd


ENERGY_STATE_QUANTUM_KWH = 1e-6
"""Smallest energy state carried by the integer-mWh gateway contract."""

POWER_STATE_QUANTUM_KW = 1e-6
GATEWAY_OPTIMIZER_STATE_SCHEMA_VERSION = "objective3.gateway-optimizer-state.v2"
GATEWAY_OPTIMIZER_STATE_ROUNDING = "ROUND_HALF_UP"
GATEWAY_OPTIMIZER_STATE_INPUT_QUANTUM_KILO = 1e-12
"""Decimal normalization quantum for source kWh/kW floats before wire encoding."""

GATEWAY_OPTIMIZER_SESSION_ORDER = "session_id_lexicographic"
GATEWAY_OPTIMIZER_PHYSICAL_RESIDUAL_POLICY = (
    "bounded_deadline_floor_and_defer_or_close_sub_mWh_residue_before_commitment"
)
_SUBUNITS_PER_KILO = Decimal(1_000_000)
_INPUT_QUANTUM_KILO = Decimal("0.000000000001")


def encode_gateway_state_subunits(value: float) -> int:
    """Encode kWh or kW as integer mWh or mW using the wire contract.

    Solver outputs are binary floats, so mathematically identical values can
    differ by one ULP around an exact half-mWh/mW boundary.  Normalize to the
    declared 1e-12 kWh/kW decimal input quantum first, then apply the required
    integer ``ROUND_HALF_UP`` rule.  This is a canonical serialization step,
    not a tolerance-based equality check.
    """

    decimal = Decimal(str(value))
    if not decimal.is_finite() or decimal < 0:
        raise ValueError("gateway state values must be finite and non-negative")
    normalized = decimal.quantize(
        _INPUT_QUANTUM_KILO,
        rounding=ROUND_HALF_UP,
    )
    return int(
        (normalized * _SUBUNITS_PER_KILO).quantize(
            Decimal("1"),
            rounding=ROUND_HALF_UP,
        )
    )


def decode_gateway_state_subunits(value: object) -> float:
    """Decode a non-negative integer mWh or mW wire value to kWh or kW."""

    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("gateway state requires non-negative integer SI subunits")
    return int(value) / float(_SUBUNITS_PER_KILO)


def gateway_representable_value(value: float) -> float:
    return decode_gateway_state_subunits(encode_gateway_state_subunits(value))


def optimizer_state_metadata() -> dict[str, object]:
    """Machine-readable scheduler-input precision and ordering contract."""

    return {
        "optimizer_state_schema_version": GATEWAY_OPTIMIZER_STATE_SCHEMA_VERSION,
        "optimizer_state_energy_unit": "integer_mWh",
        "optimizer_state_power_unit": "integer_mW",
        "optimizer_state_energy_quantum_kwh": ENERGY_STATE_QUANTUM_KWH,
        "optimizer_state_power_quantum_kw": POWER_STATE_QUANTUM_KW,
        "optimizer_state_rounding": GATEWAY_OPTIMIZER_STATE_ROUNDING,
        "optimizer_state_input_quantum_kwh": (
            GATEWAY_OPTIMIZER_STATE_INPUT_QUANTUM_KILO
        ),
        "optimizer_state_input_quantum_kw": (
            GATEWAY_OPTIMIZER_STATE_INPUT_QUANTUM_KILO
        ),
        "optimizer_state_input_normalization_rounding": (
            GATEWAY_OPTIMIZER_STATE_ROUNDING
        ),
        "optimizer_state_input_normalization_order": (
            "decimal_input_before_integer_subunit_encoding"
        ),
        "optimizer_state_session_order": GATEWAY_OPTIMIZER_SESSION_ORDER,
        "optimizer_state_boundary": "all_cases_before_direct_or_gateway_solve",
        "physical_state_accounting": "source_precision_separate_from_optimizer_state",
        "physical_state_residual_policy": GATEWAY_OPTIMIZER_PHYSICAL_RESIDUAL_POLICY,
    }


@dataclass
class EVSession:
    session_id: str
    microgrid_id: str
    arrival: pd.Timestamp
    departure: pd.Timestamp
    requested_energy_kwh: float
    observed_delivered_energy_kwh: float
    max_charging_kw: float
    timezone: str
    source_file: str
    remaining_energy_kwh: float | None = None
    served_energy_kwh: float = 0.0

    def __post_init__(self) -> None:
        self.arrival = pd.Timestamp(self.arrival)
        self.departure = pd.Timestamp(self.departure)
        if self.departure <= self.arrival:
            raise ValueError(f"Session {self.session_id} has non-positive duration")
        if self.requested_energy_kwh <= 0 or self.max_charging_kw <= 0:
            raise ValueError(f"Session {self.session_id} has non-positive energy or charger limit")
        if self.remaining_energy_kwh is None:
            self.remaining_energy_kwh = float(self.requested_energy_kwh)

    def copy(self) -> "EVSession":
        return replace(self)

    def is_connected(self, timestamp: pd.Timestamp) -> bool:
        time = pd.Timestamp(timestamp)
        # Derive actionability from the same canonical encoder used on the
        # gateway wire.  A session can therefore never be filtered out while
        # its normalized remaining-energy state encodes to a positive mWh.
        actionable = (
            encode_gateway_state_subunits(float(self.remaining_energy_kwh)) > 0
        )
        return self.arrival <= time < self.departure and actionable

    def deliver(self, energy_kwh: float, slot_hours: float) -> float:
        allowed = min(float(self.remaining_energy_kwh), self.max_charging_kw * slot_hours)
        delivered = max(0.0, min(float(energy_kwh), allowed))
        self.remaining_energy_kwh = max(0.0, float(self.remaining_energy_kwh) - delivered)
        self.served_energy_kwh += delivered
        return delivered


def gateway_representable_optimizer_state(
    sessions: Sequence[EVSession],
    current_pv_kw: Mapping[str, float],
    microgrids: Sequence[str],
) -> tuple[list[EVSession], dict[str, float]]:
    """Return canonical scheduler-visible copies without mutating physical state.

    Direct simulations and gateway-backed runs must solve the same numerical
    problem. Every current energy/power value therefore traverses the declared
    integer-mWh/integer-mW ROUND_HALF_UP representation, and session variables
    use one transport-independent ordering.
    """

    expected_microgrids = tuple(str(value) for value in microgrids)
    if set(current_pv_kw) != set(expected_microgrids):
        raise ValueError("optimizer PV state must contain exactly the configured microgrids")
    session_ids = [session.session_id for session in sessions]
    if len(session_ids) != len(set(session_ids)):
        raise ValueError("optimizer session identifiers must be unique")
    if any(session.microgrid_id not in expected_microgrids for session in sessions):
        raise ValueError("optimizer session references an unknown microgrid")

    canonical_sessions: list[EVSession] = []
    for session in sorted(sessions, key=lambda item: item.session_id):
        canonical = session.copy()
        canonical.requested_energy_kwh = gateway_representable_value(
            session.requested_energy_kwh
        )
        canonical.remaining_energy_kwh = gateway_representable_value(
            float(session.remaining_energy_kwh)
        )
        canonical.max_charging_kw = gateway_representable_value(
            session.max_charging_kw
        )
        canonical.served_energy_kwh = max(
            0.0,
            canonical.requested_energy_kwh
            - float(canonical.remaining_energy_kwh),
        )
        canonical_sessions.append(canonical)

    canonical_pv = {
        microgrid: gateway_representable_value(float(current_pv_kw[microgrid]))
        for microgrid in expected_microgrids
    }
    return canonical_sessions, canonical_pv


def sessions_from_frame(frame: pd.DataFrame) -> list[EVSession]:
    required = {
        "session_id",
        "microgrid_id",
        "arrival",
        "departure",
        "requested_energy_kwh",
        "observed_delivered_energy_kwh",
        "max_charging_kw",
        "timezone",
        "source_file",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Canonical session table is missing fields: {sorted(missing)}")
    return [EVSession(**{key: row[key] for key in required}) for _, row in frame.iterrows()]


def align_sessions_to_control_grid(
    frame: pd.DataFrame,
    slot_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conservatively align sessions to full controllable slots.

    An arrival is revealed at the next control boundary and a departure is
    respected at the preceding boundary. Sessions that cannot deliver their
    measured-energy proxy after this alignment are excluded from strict scored
    comparisons and returned with an explicit reason.
    """
    result = frame.copy()
    result["source_arrival"] = result["arrival"]
    result["source_departure"] = result["departure"]
    arrivals_utc = pd.to_datetime(result["arrival"], utc=True)
    departures_utc = pd.to_datetime(result["departure"], utc=True)
    result["arrival"] = arrivals_utc.dt.ceil(f"{slot_minutes}min")
    result["departure"] = departures_utc.dt.floor(f"{slot_minutes}min")
    duration_hours = (result["departure"] - result["arrival"]).dt.total_seconds() / 3600.0
    capacity = duration_hours.clip(lower=0.0) * result["max_charging_kw"].astype(float)
    feasible = (
        (result["departure"] > result["arrival"])
        & (result["requested_energy_kwh"].astype(float) <= capacity + 1e-9)
    )
    excluded = result.loc[~feasible].copy()
    excluded["exclusion_reason"] = "insufficient_full_control_slots_after_causal_grid_alignment"
    included = result.loc[feasible].copy().reset_index(drop=True)
    included["control_grid_alignment"] = "arrival_ceiling_departure_floor"
    return included, excluded.reset_index(drop=True)


def strict_window_sessions(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    arrivals = pd.to_datetime(frame["arrival"], utc=True)
    departures = pd.to_datetime(frame["departure"], utc=True)
    start_utc = pd.Timestamp(start).tz_convert("UTC") if pd.Timestamp(start).tzinfo else pd.Timestamp(start).tz_localize("UTC")
    end_utc = pd.Timestamp(end).tz_convert("UTC") if pd.Timestamp(end).tzinfo else pd.Timestamp(end).tz_localize("UTC")
    return frame.loc[(arrivals >= start_utc) & (departures <= end_utc)].copy().reset_index(drop=True)


def state_summary(sessions: list[EVSession], timestamp: pd.Timestamp) -> list[dict[str, object]]:
    return [
        {
            "session_id": session.session_id,
            "microgrid_id": session.microgrid_id,
            "remaining_energy_wh": int(round(float(session.remaining_energy_kwh) * 1000)),
            "departure": session.departure.isoformat(),
            "max_power_w": int(round(session.max_charging_kw * 1000)),
        }
        for session in sessions
        if session.is_connected(timestamp)
    ]
