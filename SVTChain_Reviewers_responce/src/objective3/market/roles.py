"""Formation of explicit buyer, seller, and balanced microgrid roles.

Roles are based only on energy available during the current control interval.
The scheduler decides the charging plan; this module converts that plan into
market offers and bids.  ACN source folders remain behaviour pools and are not
treated as electrically co-located sites.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Iterable, Mapping, Any


class MarketRole(str, Enum):
    """A microgrid's role in one market clearing interval."""

    SELLER = "seller"
    BUYER = "buyer"
    BALANCED = "balanced"


@dataclass(frozen=True)
class MicrogridPosition:
    """Measured/scheduled state used to form an interval market position.

    Power values are interval-average kW.  ``scheduled_ev_kw`` is supplied by
    the scheduler and may be forecast-aware; role formation itself never reads
    future observations.
    """

    microgrid_id: str
    pv_available_kw: float
    scheduled_ev_kw: float
    native_load_kw: float = 0.0
    export_limit_kw: float = float("inf")
    import_limit_kw: float = float("inf")
    urgency: float = 0.0
    historical_requested_kwh: float = 0.0
    historical_received_kwh: float = 0.0
    forecast_requirement_kwh: float = 0.0
    bus_id: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MicrogridPosition":
        """Accept common scheduler column aliases without changing semantics."""

        mg_id = value.get("microgrid_id", value.get("mg_id", value.get("participant_id")))
        if mg_id is None:
            raise ValueError("microgrid position requires microgrid_id or mg_id")
        return cls(
            microgrid_id=str(mg_id),
            pv_available_kw=float(value.get("pv_available_kw", value.get("pv_kw", 0.0))),
            scheduled_ev_kw=float(
                value.get("scheduled_ev_kw", value.get("ev_charge_kw", value.get("demand_kw", 0.0)))
            ),
            native_load_kw=float(value.get("native_load_kw", value.get("base_load_kw", 0.0))),
            export_limit_kw=float(value.get("export_limit_kw", float("inf"))),
            import_limit_kw=float(value.get("import_limit_kw", float("inf"))),
            urgency=float(value.get("urgency", value.get("urgency_score", 0.0))),
            historical_requested_kwh=float(value.get("historical_requested_kwh", 0.0)),
            historical_received_kwh=float(value.get("historical_received_kwh", 0.0)),
            forecast_requirement_kwh=float(value.get("forecast_requirement_kwh", 0.0)),
            bus_id=None if value.get("bus_id") is None else str(value["bus_id"]),
        )


@dataclass(frozen=True)
class RoleAssignment:
    microgrid_id: str
    role: MarketRole
    quantity_kwh: float
    net_surplus_kwh: float
    urgency: float
    historical_service_ratio: float
    forecast_requirement_kwh: float
    bus_id: str


def _validate_position(position: MicrogridPosition, interval_hours: float) -> None:
    if not position.microgrid_id:
        raise ValueError("microgrid_id cannot be empty")
    if interval_hours <= 0 or not isfinite(interval_hours):
        raise ValueError("interval_hours must be finite and positive")
    nonnegative = {
        "pv_available_kw": position.pv_available_kw,
        "scheduled_ev_kw": position.scheduled_ev_kw,
        "native_load_kw": position.native_load_kw,
        "export_limit_kw": position.export_limit_kw,
        "import_limit_kw": position.import_limit_kw,
        "historical_requested_kwh": position.historical_requested_kwh,
        "historical_received_kwh": position.historical_received_kwh,
        "forecast_requirement_kwh": position.forecast_requirement_kwh,
    }
    for name, amount in nonnegative.items():
        if amount < 0 or (not isfinite(amount) and amount != float("inf")):
            raise ValueError(f"{name} must be non-negative")
    if not 0.0 <= position.urgency <= 1.0:
        raise ValueError("urgency must lie in [0, 1]")


def form_market_roles(
    positions: Iterable[MicrogridPosition | Mapping[str, Any]],
    interval_hours: float,
    *,
    tolerance_kwh: float = 1e-9,
) -> list[RoleAssignment]:
    """Return deterministic per-microgrid roles for one interval.

    Seller energy is PV remaining after the scheduled EV and native loads,
    capped by the export limit.  Buyer energy is the corresponding deficit,
    capped by the import limit.  This guarantees that the same microgrid cannot
    buy and sell in one interval.
    """

    if tolerance_kwh < 0:
        raise ValueError("tolerance_kwh cannot be negative")
    assignments: list[RoleAssignment] = []
    seen: set[str] = set()
    for raw in positions:
        position = raw if isinstance(raw, MicrogridPosition) else MicrogridPosition.from_mapping(raw)
        _validate_position(position, interval_hours)
        if position.microgrid_id in seen:
            raise ValueError(f"duplicate microgrid_id: {position.microgrid_id}")
        seen.add(position.microgrid_id)

        uncapped_net_kw = position.pv_available_kw - position.scheduled_ev_kw - position.native_load_kw
        net_kwh = uncapped_net_kw * interval_hours
        if net_kwh > tolerance_kwh:
            quantity = min(net_kwh, position.export_limit_kw * interval_hours)
            role = MarketRole.SELLER if quantity > tolerance_kwh else MarketRole.BALANCED
        elif net_kwh < -tolerance_kwh:
            quantity = min(-net_kwh, position.import_limit_kw * interval_hours)
            role = MarketRole.BUYER if quantity > tolerance_kwh else MarketRole.BALANCED
        else:
            quantity = 0.0
            role = MarketRole.BALANCED

        requested = position.historical_requested_kwh
        service_ratio = 1.0 if requested <= tolerance_kwh else min(
            1.0, position.historical_received_kwh / requested
        )
        assignments.append(
            RoleAssignment(
                microgrid_id=position.microgrid_id,
                role=role,
                quantity_kwh=float(quantity),
                net_surplus_kwh=float(net_kwh),
                urgency=position.urgency,
                historical_service_ratio=service_ratio,
                forecast_requirement_kwh=position.forecast_requirement_kwh,
                bus_id=position.bus_id or position.microgrid_id,
            )
        )
    return sorted(assignments, key=lambda item: item.microgrid_id)
