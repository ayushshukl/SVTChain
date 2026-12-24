"""Generic network-model contract used by scheduling and validation.

Positive active/reactive power denotes generation injected at a bus; negative
power denotes consumption.  The reference implementation is balanced
three-phase and reports line-to-line voltage magnitudes in per unit.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping


@dataclass(frozen=True)
class NetworkLimits:
    vmin_pu: float = 0.95
    vmax_pu: float = 1.05
    imax_a: float = 300.0

    def __post_init__(self) -> None:
        if not (0 < self.vmin_pu < self.vmax_pu) or self.imax_a <= 0:
            raise ValueError("invalid network limits")
        if not all(isfinite(value) for value in (self.vmin_pu, self.vmax_pu, self.imax_a)):
            raise ValueError("network limits must be finite")


@dataclass(frozen=True)
class Branch:
    branch_id: str
    from_bus: str
    to_bus: str
    resistance_ohm: float
    reactance_ohm: float
    imax_a: float = 300.0
    length_km: float | None = None

    def __post_init__(self) -> None:
        if not self.branch_id or not self.from_bus or not self.to_bus:
            raise ValueError("branch identifiers cannot be empty")
        if self.from_bus == self.to_bus:
            raise ValueError("branch endpoints must differ")
        if self.resistance_ohm < 0 or self.imax_a <= 0:
            raise ValueError("invalid branch impedance/current rating")
        if abs(complex(self.resistance_ohm, self.reactance_ohm)) == 0:
            raise ValueError("branch impedance cannot be zero")


@dataclass(frozen=True)
class PowerFlowResult:
    converged: bool
    iterations: int
    bus_voltage_complex_pu: Mapping[str, complex]
    branch_current_a: Mapping[str, float]
    branch_loss_kw: Mapping[str, float]
    slack_power_kw: float
    slack_reactive_kvar: float
    specified_net_active_kw: Mapping[str, float]
    specified_net_reactive_kvar: Mapping[str, float]
    message: str = ""

    @property
    def bus_voltage_pu(self) -> dict[str, float]:
        return {bus: abs(voltage) for bus, voltage in self.bus_voltage_complex_pu.items()}

    @property
    def min_voltage_pu(self) -> float:
        return min(self.bus_voltage_pu.values(), default=float("nan"))

    @property
    def max_voltage_pu(self) -> float:
        return max(self.bus_voltage_pu.values(), default=float("nan"))

    @property
    def max_current_a(self) -> float:
        return max(self.branch_current_a.values(), default=0.0)

    @property
    def total_loss_kw(self) -> float:
        return sum(self.branch_loss_kw.values())

    def voltage_violations(self, limits: NetworkLimits) -> tuple[str, ...]:
        return tuple(
            bus
            for bus, voltage in self.bus_voltage_pu.items()
            if voltage < limits.vmin_pu or voltage > limits.vmax_pu
        )

    def current_violations(
        self,
        limits: NetworkLimits,
        branch_limits_a: Mapping[str, float] | None = None,
    ) -> tuple[str, ...]:
        ratings = branch_limits_a or {}
        return tuple(
            branch
            for branch, current in self.branch_current_a.items()
            if current > ratings.get(branch, limits.imax_a)
        )

    def is_feasible(
        self,
        limits: NetworkLimits,
        branch_limits_a: Mapping[str, float] | None = None,
    ) -> bool:
        return (
            self.converged
            and not self.voltage_violations(limits)
            and not self.current_violations(limits, branch_limits_a)
        )

    def active_power_balance_residual_kw(self) -> float:
        """Slack + specified injections - I2R loss (should be near zero)."""

        return self.slack_power_kw + sum(self.specified_net_active_kw.values()) - self.total_loss_kw


class NetworkModel(ABC):
    """Implementation-neutral load-flow interface."""

    network_id: str
    topology_status: str
    limits: NetworkLimits
    bus_ids: tuple[str, ...]
    slack_bus: str
    microgrid_bus_map: Mapping[str, str]
    branch_limits_a: Mapping[str, float]

    @abstractmethod
    def evaluate(
        self,
        net_active_kw: Mapping[str, float],
        net_reactive_kvar: Mapping[str, float] | None = None,
    ) -> PowerFlowResult:
        """Run a load flow for bus net injections."""

    def bus_for_microgrid(self, microgrid_id: str) -> str:
        bus = self.microgrid_bus_map.get(microgrid_id, microgrid_id)
        if bus not in self.bus_ids:
            raise KeyError(f"microgrid {microgrid_id!r} is not mapped to a network bus")
        return bus

    def is_feasible(self, result: PowerFlowResult) -> bool:
        return result.is_feasible(self.limits, self.branch_limits_a)


def count_limit_violations(
    result: PowerFlowResult,
    limits: NetworkLimits,
    branch_limits_a: Mapping[str, float] | None = None,
) -> tuple[int, int]:
    """Return voltage and current violation counts separately."""

    return (
        len(result.voltage_violations(limits)),
        len(result.current_violations(limits, branch_limits_a)),
    )
