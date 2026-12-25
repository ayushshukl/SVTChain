"""Balanced three-phase Gauss-Seidel solver for the reference radial feeder."""

from __future__ import annotations

from copy import deepcopy
import json
from math import isfinite, sqrt
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .interface import Branch, NetworkLimits, NetworkModel, PowerFlowResult


def load_network_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load JSON-compatible YAML without requiring a YAML package.

    The checked-in ``network.yaml`` intentionally uses JSON syntax (valid YAML)
    so a clean standard-library environment can reproduce the network tests.
    Conventional YAML is also accepted when PyYAML is installed.
    """

    config_path = Path(path) if path is not None else Path(__file__).parents[3] / "configs" / "network.yaml"
    text = config_path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - exercised only for external YAML
            raise ValueError(
                f"{config_path} is not JSON-compatible YAML and PyYAML is unavailable"
            ) from exc
        parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise ValueError("network configuration must be a mapping")
    return parsed


class ReferenceRadialNetwork(NetworkModel):
    """Explicitly synthetic five-microgrid reference/interface network.

    This model is useful for validating the integration contract and physical
    invariants.  It must never be described as the unavailable Objective 1
    feeder.  Positive bus power is generation; negative power is load.
    """

    def __init__(
        self,
        config: Mapping[str, Any] | str | Path | None = None,
        *,
        branch_limit_scale: float = 1.0,
        outaged_branch_ids: Iterable[str] = (),
    ) -> None:
        loaded = (
            load_network_config(config)
            if isinstance(config, (str, Path)) or config is None
            else config
        )
        raw = deepcopy(dict(loaded))
        self.branch_limit_scale = float(branch_limit_scale)
        if not isfinite(self.branch_limit_scale) or self.branch_limit_scale <= 0:
            raise ValueError("branch_limit_scale must be finite and positive")
        if isinstance(outaged_branch_ids, str):
            normalized_outages = (outaged_branch_ids.strip(),)
        else:
            normalized_outages = tuple(str(item).strip() for item in outaged_branch_ids)
        if any(not branch_id for branch_id in normalized_outages):
            raise ValueError("outaged branch IDs cannot be empty")
        if len(set(normalized_outages)) != len(normalized_outages):
            raise ValueError("outaged branch IDs must be unique")
        self.outaged_branch_ids = normalized_outages
        self.config = raw
        self.network_id = str(raw.get("network_id", "SYNTHETIC_REFERENCE_RADIAL_FEEDER"))
        self.topology_status = str(raw.get("topology_status", "synthetic_interface_and_test_network"))
        if "synthetic" not in self.topology_status.lower():
            raise ValueError("ReferenceRadialNetwork configuration must explicitly identify synthetic topology")

        self.base_voltage_line_line_v = float(raw["base_voltage_line_line_v"])
        self.base_power_kva = float(raw["base_power_kva"])
        if self.base_voltage_line_line_v <= 0 or self.base_power_kva <= 0:
            raise ValueError("base voltage and power must be positive")
        self.base_power_va = self.base_power_kva * 1000.0
        self.base_impedance_ohm = self.base_voltage_line_line_v**2 / self.base_power_va
        self.base_current_a = self.base_power_va / (sqrt(3.0) * self.base_voltage_line_line_v)

        limits = raw.get("limits", {})
        self.limits = NetworkLimits(
            vmin_pu=float(limits.get("vmin_pu", 0.95)),
            vmax_pu=float(limits.get("vmax_pu", 1.05)),
            imax_a=float(limits.get("imax_a", 300.0)) * self.branch_limit_scale,
        )
        solver = raw.get("solver", {})
        self.acceleration = float(solver.get("acceleration", 1.1))
        self.tolerance = float(solver.get("tolerance", 1e-8))
        self.maximum_iterations = int(solver.get("maximum_iterations", 500))
        if not 0 < self.acceleration < 2:
            raise ValueError("Gauss-Seidel acceleration must lie in (0, 2)")
        if self.tolerance <= 0 or self.maximum_iterations <= 0:
            raise ValueError("invalid solver stopping criteria")

        buses = tuple(str(bus) for bus in raw["buses"])
        if not buses or len(set(buses)) != len(buses):
            raise ValueError("buses must be a non-empty unique list")
        self.bus_ids = buses
        self.slack_bus = str(raw["slack_bus"])
        if self.slack_bus not in self.bus_ids:
            raise ValueError("slack bus is not present in buses")
        self.microgrid_bus_map = {
            str(key): str(value) for key, value in raw.get("microgrid_bus_map", {}).items()
        }
        for bus in self.microgrid_bus_map.values():
            if bus not in self.bus_ids:
                raise ValueError(f"microgrid mapping references unknown bus {bus}")

        branches: list[Branch] = []
        for item in raw["branches"]:
            length = float(item.get("length_km", 1.0))
            resistance = float(item.get("resistance_ohm", item.get("r_ohm_per_km", 0.0) * length))
            reactance = float(item.get("reactance_ohm", item.get("x_ohm_per_km", 0.0) * length))
            branches.append(
                Branch(
                    branch_id=str(item["branch_id"]),
                    from_bus=str(item["from_bus"]),
                    to_bus=str(item["to_bus"]),
                    resistance_ohm=resistance,
                    reactance_ohm=reactance,
                    imax_a=(
                        float(item.get("imax_a", float(limits.get("imax_a", 300.0))))
                        * self.branch_limit_scale
                    ),
                    length_km=length,
                )
            )
        self.branches = tuple(branches)
        self.branch_limits_a = {branch.branch_id: branch.imax_a for branch in self.branches}
        self._validate_radial_topology()
        unknown_outages = set(self.outaged_branch_ids) - set(self.branch_limits_a)
        if unknown_outages:
            raise ValueError(f"outaged branches are not present in the reference feeder: {sorted(unknown_outages)}")
        raw["stress_overrides"] = {
            "branch_limit_scale": self.branch_limit_scale,
            "outaged_branch_ids": list(self.outaged_branch_ids),
        }
        if self.outaged_branch_ids:
            outage_label = ",".join(self.outaged_branch_ids)
            self.network_id = f"{self.network_id}__OUTAGE_{outage_label}"
            self.topology_status = (
                f"{self.topology_status};simulated_line_outage={outage_label};"
                "radial_islanding=true"
            )
        self._bus_index = {bus: idx for idx, bus in enumerate(self.bus_ids)}
        self._ybus = self._build_ybus()

    def _validate_radial_topology(self) -> None:
        if len(self.branches) != len(self.bus_ids) - 1:
            raise ValueError("reference topology must be radial (branches = buses - 1)")
        branch_ids = [branch.branch_id for branch in self.branches]
        if len(set(branch_ids)) != len(branch_ids):
            raise ValueError("branch IDs must be unique")
        adjacency = {bus: set() for bus in self.bus_ids}
        for branch in self.branches:
            if branch.from_bus not in adjacency or branch.to_bus not in adjacency:
                raise ValueError("branch references unknown bus")
            adjacency[branch.from_bus].add(branch.to_bus)
            adjacency[branch.to_bus].add(branch.from_bus)
        visited: set[str] = set()
        pending = [self.slack_bus]
        while pending:
            bus = pending.pop()
            if bus in visited:
                continue
            visited.add(bus)
            pending.extend(adjacency[bus] - visited)
        if visited != set(self.bus_ids):
            raise ValueError("network topology is disconnected")

    def _build_ybus(self) -> np.ndarray:
        size = len(self.bus_ids)
        ybus = np.zeros((size, size), dtype=np.complex128)
        for branch in self.branches:
            i = self._bus_index[branch.from_bus]
            j = self._bus_index[branch.to_bus]
            impedance_pu = complex(branch.resistance_ohm, branch.reactance_ohm) / self.base_impedance_ohm
            admittance_pu = 1.0 / impedance_pu
            ybus[i, i] += admittance_pu
            ybus[j, j] += admittance_pu
            ybus[i, j] -= admittance_pu
            ybus[j, i] -= admittance_pu
        return ybus

    def _slack_connected_buses_after_outage(self) -> set[str]:
        adjacency = {bus: set() for bus in self.bus_ids}
        outaged = set(self.outaged_branch_ids)
        for branch in self.branches:
            if branch.branch_id in outaged:
                continue
            adjacency[branch.from_bus].add(branch.to_bus)
            adjacency[branch.to_bus].add(branch.from_bus)
        visited: set[str] = set()
        pending = [self.slack_bus]
        while pending:
            bus = pending.pop()
            if bus in visited:
                continue
            visited.add(bus)
            pending.extend(adjacency[bus] - visited)
        return visited

    def _outage_result(
        self,
        active: Mapping[str, float],
        reactive: Mapping[str, float],
    ) -> PowerFlowResult:
        connected = self._slack_connected_buses_after_outage()
        disconnected = tuple(bus for bus in self.bus_ids if bus not in connected)
        outaged = set(self.outaged_branch_ids)
        message = (
            "load flow not attempted: simulated outage of radial branch(es) "
            f"{','.join(self.outaged_branch_ids)} islands buses {','.join(disconnected)}"
        )
        return PowerFlowResult(
            converged=False,
            iterations=0,
            bus_voltage_complex_pu={
                bus: (1.0 + 0.0j if bus in connected else 0.0 + 0.0j)
                for bus in self.bus_ids
            },
            branch_current_a={
                branch.branch_id: (
                    0.0 if branch.branch_id in outaged else float("nan")
                )
                for branch in self.branches
            },
            branch_loss_kw={
                branch.branch_id: (
                    0.0 if branch.branch_id in outaged else float("nan")
                )
                for branch in self.branches
            },
            slack_power_kw=float("nan"),
            slack_reactive_kvar=float("nan"),
            specified_net_active_kw=dict(active),
            specified_net_reactive_kvar=dict(reactive),
            message=message,
        )

    def evaluate(
        self,
        net_active_kw: Mapping[str, float],
        net_reactive_kvar: Mapping[str, float] | None = None,
    ) -> PowerFlowResult:
        unknown = set(net_active_kw) - set(self.bus_ids)
        unknown_q = set(net_reactive_kvar or {}) - set(self.bus_ids)
        if unknown or unknown_q:
            raise KeyError(f"unknown network buses: {sorted(unknown | unknown_q)}")
        active = {bus: float(net_active_kw.get(bus, 0.0)) for bus in self.bus_ids}
        reactive = {bus: float((net_reactive_kvar or {}).get(bus, 0.0)) for bus in self.bus_ids}
        if any(not isfinite(value) for value in (*active.values(), *reactive.values())):
            raise ValueError("bus injections must be finite")
        if abs(active[self.slack_bus]) > 1e-12 or abs(reactive[self.slack_bus]) > 1e-12:
            raise ValueError("slack-bus injection is solved, not specified")
        if self.outaged_branch_ids:
            # Removing any branch from this explicitly radial feeder islands a
            # downstream component. Preserve that physical fact as a failed,
            # non-converged result instead of regularizing the disconnected
            # admittance matrix or reporting a fabricated solved state.
            return self._outage_result(active, reactive)

        # Convert kW/kvar to three-phase per-unit complex power injection.
        power_pu = np.array(
            [complex(active[bus], reactive[bus]) * 1000.0 / self.base_power_va for bus in self.bus_ids],
            dtype=np.complex128,
        )
        slack_idx = self._bus_index[self.slack_bus]
        voltage = np.ones(len(self.bus_ids), dtype=np.complex128)
        converged = False
        iterations = 0
        message = "maximum iterations reached"
        for iteration in range(1, self.maximum_iterations + 1):
            previous = voltage.copy()
            for idx, _bus in enumerate(self.bus_ids):
                if idx == slack_idx:
                    continue
                off_diagonal = self._ybus[idx, :] @ voltage - self._ybus[idx, idx] * voltage[idx]
                if abs(voltage[idx]) < 1e-12:
                    message = "zero-voltage iterate"
                    break
                raw = (np.conj(power_pu[idx] / voltage[idx]) - off_diagonal) / self._ybus[idx, idx]
                voltage[idx] = voltage[idx] + self.acceleration * (raw - voltage[idx])
            iterations = iteration
            if not np.all(np.isfinite(voltage)) or np.max(np.abs(voltage)) > 10:
                message = "load flow diverged"
                break
            error = float(np.max(np.abs(voltage - previous)))
            if error <= self.tolerance:
                converged = True
                message = f"converged with max voltage update {error:.3e} pu"
                break

        branch_current: dict[str, float] = {}
        branch_loss: dict[str, float] = {}
        for branch in self.branches:
            i = self._bus_index[branch.from_bus]
            j = self._bus_index[branch.to_bus]
            impedance_pu = complex(branch.resistance_ohm, branch.reactance_ohm) / self.base_impedance_ohm
            current_pu = (voltage[i] - voltage[j]) / impedance_pu
            current_a = float(abs(current_pu) * self.base_current_a)
            branch_current[branch.branch_id] = current_a
            # Balanced three-phase copper loss, derived from solved line current.
            branch_loss[branch.branch_id] = 3.0 * current_a**2 * branch.resistance_ohm / 1000.0

        injected_current_pu = self._ybus @ voltage
        slack_s_pu = voltage[slack_idx] * np.conj(injected_current_pu[slack_idx])
        slack_s_kva = slack_s_pu * self.base_power_kva
        return PowerFlowResult(
            converged=converged,
            iterations=iterations,
            bus_voltage_complex_pu={
                bus: complex(voltage[idx]) for idx, bus in enumerate(self.bus_ids)
            },
            branch_current_a=branch_current,
            branch_loss_kw=branch_loss,
            slack_power_kw=float(slack_s_kva.real),
            slack_reactive_kvar=float(slack_s_kva.imag),
            specified_net_active_kw=active,
            specified_net_reactive_kvar=reactive,
            message=message,
        )

    # Familiar aliases ease integration with existing Objective 1 code.
    solve_power_flow = evaluate
    run_load_flow = evaluate


# Compatibility name; the instance still carries an explicit synthetic status.
GaussSeidelNetwork = ReferenceRadialNetwork
