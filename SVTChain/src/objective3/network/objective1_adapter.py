"""Strict adapter boundary for a future supplied Objective 1 feeder.

No Objective 1 topology was present during this implementation.  This module
does not infer one: callers must explicitly supply a backend and provenance.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping, Sequence

from .interface import NetworkLimits, NetworkModel, PowerFlowResult


class Objective1TopologyUnavailable(RuntimeError):
    """Raised when the external Objective 1 implementation was not supplied."""


class Objective1NetworkAdapter(NetworkModel):
    """Normalize a user-supplied Objective 1 load-flow backend.

    The backend must expose ``evaluate`` or ``run_load_flow`` and return either
    :class:`PowerFlowResult` or a mapping containing actual voltage, branch
    current, and branch I2R-loss outputs.  Missing physical outputs are rejected
    rather than estimated or fabricated.
    """

    def __init__(
        self,
        backend: Any,
        *,
        bus_ids: Sequence[str],
        slack_bus: str,
        microgrid_bus_map: Mapping[str, str],
        branch_limits_a: Mapping[str, float],
        limits: NetworkLimits = NetworkLimits(),
        topology_provenance: str,
        network_id: str = "OBJECTIVE1_EXTERNAL_FEEDER",
    ) -> None:
        if backend is None:
            raise Objective1TopologyUnavailable("Objective 1 network backend was not supplied")
        if not topology_provenance.strip():
            raise ValueError("explicit topology_provenance is required")
        self.backend = backend
        self.bus_ids = tuple(str(bus) for bus in bus_ids)
        self.slack_bus = str(slack_bus)
        self.microgrid_bus_map = {str(key): str(value) for key, value in microgrid_bus_map.items()}
        self.branch_limits_a = {str(key): float(value) for key, value in branch_limits_a.items()}
        self.limits = limits
        self.network_id = network_id
        self.topology_status = f"external_objective1_topology:{topology_provenance}"
        if self.slack_bus not in self.bus_ids:
            raise ValueError("slack_bus must occur in bus_ids")

    def evaluate(
        self,
        net_active_kw: Mapping[str, float],
        net_reactive_kvar: Mapping[str, float] | None = None,
    ) -> PowerFlowResult:
        runner = getattr(self.backend, "evaluate", None) or getattr(self.backend, "run_load_flow", None)
        if runner is None:
            raise TypeError("Objective 1 backend must expose evaluate or run_load_flow")
        raw = runner(dict(net_active_kw), dict(net_reactive_kvar or {}))
        if isinstance(raw, PowerFlowResult):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError("Objective 1 backend returned an unsupported result")
        required = {
            "bus_voltage_complex_pu",
            "branch_current_a",
            "branch_loss_kw",
            "slack_power_kw",
        }
        missing = sorted(required - set(raw))
        if missing:
            raise ValueError(
                "Objective 1 backend omitted required measured/derived physical outputs: "
                + ", ".join(missing)
            )
        return PowerFlowResult(
            converged=bool(raw.get("converged", False)),
            iterations=int(raw.get("iterations", 0)),
            bus_voltage_complex_pu={
                str(key): complex(value) for key, value in raw["bus_voltage_complex_pu"].items()
            },
            branch_current_a={str(key): float(value) for key, value in raw["branch_current_a"].items()},
            branch_loss_kw={str(key): float(value) for key, value in raw["branch_loss_kw"].items()},
            slack_power_kw=float(raw["slack_power_kw"]),
            slack_reactive_kvar=float(raw.get("slack_reactive_kvar", 0.0)),
            specified_net_active_kw={str(key): float(value) for key, value in net_active_kw.items()},
            specified_net_reactive_kvar={
                str(key): float(value) for key, value in (net_reactive_kvar or {}).items()
            },
            message=str(raw.get("message", "external Objective 1 backend")),
        )


def import_objective1_backend(module_name: str, factory_name: str, **factory_kwargs: Any) -> Any:
    """Import an explicitly named external backend or raise a clear blocker."""

    try:
        module = import_module(module_name)
    except (ImportError, ModuleNotFoundError) as exc:
        raise Objective1TopologyUnavailable(
            f"Objective 1 module {module_name!r} is unavailable"
        ) from exc
    factory = getattr(module, factory_name, None)
    if factory is None:
        raise Objective1TopologyUnavailable(
            f"Objective 1 factory {factory_name!r} is absent from {module_name!r}"
        )
    return factory(**factory_kwargs)
