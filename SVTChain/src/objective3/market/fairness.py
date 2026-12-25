"""Transparent buyer-priority and constrained fair-allocation functions."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable, Mapping, Protocol


class BuyerLike(Protocol):
    buyer_id: str
    quantity_kwh: float
    urgency: float
    historical_service_ratio: float
    forecast_requirement_kwh: float


@dataclass(frozen=True)
class FairnessWeights:
    """Weights for deficit, urgency, prior under-service, and forecast demand."""

    current_deficit: float = 0.30
    departure_urgency: float = 0.30
    historical_under_service: float = 0.25
    forecast_requirement: float = 0.15

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "FairnessWeights":
        """Load the names used by ``configs/market.yaml``."""

        return cls(
            current_deficit=float(value.get("current_deficit", value.get("deficit", 0.30))),
            departure_urgency=float(value.get("departure_urgency", value.get("urgency", 0.30))),
            historical_under_service=float(value.get("historical_under_service", 0.25)),
            forecast_requirement=float(value.get("forecast_requirement", 0.15)),
        )

    def normalized(self) -> "FairnessWeights":
        values = (
            self.current_deficit,
            self.departure_urgency,
            self.historical_under_service,
            self.forecast_requirement,
        )
        if any(value < 0 or not isfinite(value) for value in values):
            raise ValueError("fairness weights must be finite and non-negative")
        total = sum(values)
        if total <= 0:
            raise ValueError("at least one fairness weight must be positive")
        return FairnessWeights(*(value / total for value in values))


def _get(item: BuyerLike | Mapping[str, Any], name: str, aliases: tuple[str, ...], default: float) -> float:
    if isinstance(item, Mapping):
        for key in (name, *aliases):
            if key in item:
                return float(item[key])
        return default
    return float(getattr(item, name, default))


def _identifier(item: BuyerLike | Mapping[str, Any]) -> str:
    if isinstance(item, Mapping):
        value = item.get("buyer_id", item.get("microgrid_id", item.get("mg_id")))
    else:
        value = getattr(item, "buyer_id", getattr(item, "microgrid_id", None))
    if value is None:
        raise ValueError("buyer requires buyer_id or microgrid_id")
    return str(value)


def _normalise(values: list[float]) -> list[float]:
    high = max(values, default=0.0)
    if high <= 0:
        return [0.0 for _ in values]
    return [value / high for value in values]


def buyer_priority_scores(
    buyers: Iterable[BuyerLike | Mapping[str, Any]],
    weights: FairnessWeights = FairnessWeights(),
    *,
    floor: float = 1e-6,
) -> dict[str, float]:
    """Compute documented, scale-normalised priority scores in ``(0, 1]``.

    Historical under-service is ``1 - historical_service_ratio``.  Inputs are
    current/causal state supplied by the caller; this function does not inspect
    future actual demand.
    """

    rows = list(buyers)
    if floor <= 0:
        raise ValueError("floor must be positive")
    norm_weights = weights.normalized()
    ids = [_identifier(row) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("buyer identifiers must be unique")

    deficits = [_get(row, "quantity_kwh", ("deficit_kwh", "requested_kwh"), 0.0) for row in rows]
    urgency = [_get(row, "urgency", ("urgency_score",), 0.0) for row in rows]
    service = [_get(row, "historical_service_ratio", ("service_ratio",), 1.0) for row in rows]
    forecast = [_get(row, "forecast_requirement_kwh", ("forecasted_requirement_kwh",), 0.0) for row in rows]
    if any(value < 0 or not isfinite(value) for value in deficits + forecast):
        raise ValueError("buyer quantities must be finite and non-negative")
    if any(not 0 <= value <= 1 or not isfinite(value) for value in urgency + service):
        raise ValueError("urgency and historical service ratios must lie in [0, 1]")

    deficit_n = _normalise(deficits)
    forecast_n = _normalise(forecast)
    scores: dict[str, float] = {}
    for idx, buyer_id in enumerate(ids):
        score = (
            norm_weights.current_deficit * deficit_n[idx]
            + norm_weights.departure_urgency * urgency[idx]
            + norm_weights.historical_under_service * (1.0 - service[idx])
            + norm_weights.forecast_requirement * forecast_n[idx]
        )
        scores[buyer_id] = max(floor, min(1.0, score))
    return scores


def fair_allocate(
    available_kwh: float,
    demands_kwh: Mapping[str, float],
    priorities: Mapping[str, float] | None = None,
    *,
    tolerance_kwh: float = 1e-10,
) -> dict[str, float]:
    """Allocate constrained supply with capped weighted water filling.

    Every allocation is non-negative and no larger than its demand.  The loop
    redistributes supply left when a small demand reaches its cap.  Sorting IDs
    and assigning the final rounding remainder deterministically makes repeated
    executions stable.
    """

    if available_kwh < 0 or not isfinite(available_kwh):
        raise ValueError("available_kwh must be finite and non-negative")
    if tolerance_kwh <= 0:
        raise ValueError("tolerance_kwh must be positive")
    demand = {str(key): float(value) for key, value in demands_kwh.items()}
    if any(value < 0 or not isfinite(value) for value in demand.values()):
        raise ValueError("demands must be finite and non-negative")
    priority = {key: 1.0 for key in demand}
    if priorities is not None:
        unknown = set(priorities) - set(demand)
        if unknown:
            raise ValueError(f"priorities contain unknown buyers: {sorted(unknown)}")
        for key in demand:
            priority[key] = float(priorities.get(key, 1.0))
    if any(value <= 0 or not isfinite(value) for value in priority.values()):
        raise ValueError("priorities must be finite and positive")

    allocations = {key: 0.0 for key in sorted(demand)}
    remaining_supply = min(available_kwh, sum(demand.values()))
    active = {key for key, value in demand.items() if value > tolerance_kwh}
    while active and remaining_supply > tolerance_kwh:
        weight_sum = sum(priority[key] for key in active)
        granted = 0.0
        capped: set[str] = set()
        for key in sorted(active):
            share = remaining_supply * priority[key] / weight_sum
            room = demand[key] - allocations[key]
            amount = min(share, room)
            allocations[key] += amount
            granted += amount
            if room - amount <= tolerance_kwh:
                capped.add(key)
        remaining_supply -= granted
        active -= capped
        if granted <= tolerance_kwh:
            break

    # Resolve sub-tolerance residual without breaching a cap.
    for key in sorted(active):
        if remaining_supply <= 0:
            break
        extra = min(remaining_supply, demand[key] - allocations[key])
        allocations[key] += extra
        remaining_supply -= extra
    return allocations


def jain_index(values: Iterable[float]) -> float:
    """Jain's fairness index; returns 1 for an empty/all-zero allocation."""

    vector = [float(value) for value in values]
    if any(value < 0 or not isfinite(value) for value in vector):
        raise ValueError("fairness values must be finite and non-negative")
    squared_sum = sum(vector) ** 2
    denominator = len(vector) * sum(value * value for value in vector)
    return 1.0 if denominator == 0 else squared_sum / denominator
