"""Reviewer-revision experiment for binding AC constraints and post-backoff cost.

The experiment replays one frozen C10 scenario-CVaR market interval on two
balanced radial network models.  The replay is deliberately a *simulated
stress experiment*: the measured-behaviour-derived operating point is scaled
to a feeder aggregation and selected branch ratings are derated.  It must not
be described as a field feeder or as an AC optimal-power-flow result.

Two policies are compared on the same proposed trades and fixed EV service:

``sequential_common_backoff``
    Existing C10 behaviour: solve the market proposal first, then apply one
    common AC-feasible back-off factor.

``ac_corrective_redispatch``
    A deterministic feasible-search benchmark.  It considers several fixed,
    auditable seller-priority orders, independently increases each trade to
    its largest AC-feasible value by bisection, and retains the least-cost
    feasible candidate (including the common-backoff candidate).  This is a
    corrective benchmark, not a certificate of globally optimal AC dispatch.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from objective3.network.gauss_seidel import ReferenceRadialNetwork, load_network_config
from objective3.network.interface import NetworkModel, PowerFlowResult
from objective3.network.losses import allocate_i2r_losses
from objective3.network.screening import NetworkTrade, screen_trades
from objective3.tsg_extension.ieee33 import LOADS, network_config as ieee33_network_config


ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = "objective3.reviewer-network-optimality.v1"


@dataclass(frozen=True)
class ReplayTrade:
    trade_id: str
    seller_id: str
    buyer_id: str
    source_proposed_kwh: float
    unit_energy_price: float


@dataclass(frozen=True)
class EvaluatedDispatch:
    quantities_kwh: tuple[float, ...]
    result: PowerFlowResult
    received_kwh: tuple[float, ...]
    losses_kwh: tuple[float, ...]
    grid_replacement_kwh: float
    p2p_cost: float
    grid_cost: float
    network_charge: float
    objective_cost: float
    order_label: str

    @property
    def sent_kwh(self) -> float:
        return float(sum(self.quantities_kwh))

    @property
    def total_received_kwh(self) -> float:
        return float(sum(self.received_kwh))

    @property
    def total_loss_kwh(self) -> float:
        return float(sum(self.losses_kwh))


def read_config(path: str | Path) -> dict[str, Any]:
    """Read the checked-in JSON-compatible YAML configuration."""

    config_path = Path(path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("reviewer network configuration must be a mapping")
    return payload


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resolved_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _load_source_interval(
    config: Mapping[str, Any],
) -> tuple[list[ReplayTrade], dict[str, Any], Path]:
    source = dict(config["source"])
    path = _resolved_project_path(str(source["network_trade_csv"]))
    required = {
        "case",
        "timestamp",
        "network_record_type",
        "trade_id",
        "seller_id",
        "buyer_id",
        "proposed_kwh",
        "unit_energy_price",
        "base_active_kw_json",
        "base_reactive_kvar_json",
        "scheduled_ev_kw_json",
        "local_pv_used_kw_json",
    }
    frame = pd.read_csv(path, low_memory=False)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"source trade CSV is missing columns: {sorted(missing)}")
    selected = frame.loc[
        frame["case"].astype(str).eq(str(source["case"]))
        & frame["timestamp"].astype(str).eq(str(source["timestamp"]))
        & frame["network_record_type"].astype(str).eq("trade")
        & frame["proposed_kwh"].astype(float).gt(0.0)
    ].copy()
    selected = selected.sort_values("trade_id", kind="mergesort").reset_index(drop=True)
    if len(selected) < 2:
        raise RuntimeError("the configured replay interval must contain at least two positive trades")
    if selected["trade_id"].duplicated().any():
        raise RuntimeError("source replay trade IDs are not unique")

    def common_json(column: str) -> dict[str, float]:
        values = selected[column].drop_duplicates()
        if len(values) != 1:
            raise RuntimeError(f"source interval has inconsistent {column}")
        parsed = json.loads(str(values.iloc[0]))
        if not isinstance(parsed, dict):
            raise TypeError(f"{column} is not a JSON object")
        result = {str(key): float(value) for key, value in parsed.items()}
        if any(not isfinite(value) for value in result.values()):
            raise ValueError(f"{column} contains non-finite values")
        return result

    trades = [
        ReplayTrade(
            trade_id=str(row.trade_id),
            seller_id=str(row.seller_id),
            buyer_id=str(row.buyer_id),
            source_proposed_kwh=float(row.proposed_kwh),
            unit_energy_price=float(row.unit_energy_price),
        )
        for row in selected.itertuples(index=False)
    ]
    if any(trade.source_proposed_kwh <= 0.0 for trade in trades):
        raise ValueError("source proposal quantities must be positive")
    if any(trade.unit_energy_price < 0.0 for trade in trades):
        raise ValueError("source prices must be non-negative")
    state = {
        "base_active_kw": common_json("base_active_kw_json"),
        "base_reactive_kvar": common_json("base_reactive_kvar_json"),
        "scheduled_ev_kw": common_json("scheduled_ev_kw_json"),
        "local_pv_used_kw": common_json("local_pv_used_kw_json"),
    }
    return trades, state, path


def _override_branch_limits(config: dict[str, Any], ratings: Mapping[str, Any]) -> None:
    requested = {str(key): float(value) for key, value in ratings.items()}
    known: set[str] = set()
    for branch in config["branches"]:
        branch_id = str(branch["branch_id"])
        known.add(branch_id)
        if branch_id in requested:
            branch["imax_a"] = requested[branch_id]
    unknown = set(requested) - known
    if unknown:
        raise KeyError(f"branch-limit overrides reference unknown branches: {sorted(unknown)}")


def _build_network(
    topology: str,
    topology_config: Mapping[str, Any],
) -> tuple[ReferenceRadialNetwork, dict[str, str]]:
    if topology == "five_bus":
        path = _resolved_project_path(str(topology_config["network_config"]))
        payload = deepcopy(load_network_config(path))
        payload["solver"] = dict(topology_config.get("solver", payload.get("solver", {})))
        payload["limits"]["vmin_pu"] = float(topology_config.get("vmin_pu", 0.95))
        payload["limits"]["vmax_pu"] = float(topology_config.get("vmax_pu", 1.05))
        _override_branch_limits(payload, topology_config["branch_limits_a"])
        network = ReferenceRadialNetwork(payload)
        return network, {str(key): str(value) for key, value in network.microgrid_bus_map.items()}

    if topology == "ieee33":
        mapping = {str(key): str(value) for key, value in topology_config["microgrid_bus_map"].items()}
        payload = ieee33_network_config(
            mapping,
            vmin=float(topology_config.get("vmin_pu", 0.95)),
            vmax=float(topology_config.get("vmax_pu", 1.05)),
            imax=float(topology_config.get("default_imax_a", 1000.0)),
            branch_limit_scale=1.0,
        )
        payload["solver"] = dict(topology_config["solver"])
        _override_branch_limits(payload, topology_config["branch_limits_a"])
        return ReferenceRadialNetwork(payload), mapping

    raise ValueError(f"unsupported topology: {topology}")


def guarded_network(
    network: ReferenceRadialNetwork, thermal_reserve_a: float, voltage_reserve_pu: float
) -> ReferenceRadialNetwork:
    """Use tightened limits in the search and check reported states against physical limits."""
    config = deepcopy(network.config)
    config["limits"]["vmin_pu"] += voltage_reserve_pu
    config["limits"]["vmax_pu"] -= voltage_reserve_pu
    for branch in config["branches"]:
        branch["imax_a"] = network.branch_limits_a[str(branch["branch_id"])] - thermal_reserve_a
        if branch["imax_a"] <= 0:
            raise ValueError("thermal reserve is too large")
    return ReferenceRadialNetwork(config)


def _base_state(
    topology: str,
    topology_config: Mapping[str, Any],
    mapping: Mapping[str, str],
    source_state: Mapping[str, Any],
    aggregation_scale: float,
) -> tuple[dict[str, float], dict[str, float]]:
    active: dict[str, float] = {}
    reactive: dict[str, float] = {}
    if topology == "ieee33":
        loading_scale = float(topology_config["background_load_scale"])
        active.update({str(bus): -float(p_kw) * loading_scale for bus, (p_kw, _q) in LOADS.items()})
        reactive.update({str(bus): -float(q_kvar) * loading_scale for bus, (_p, q_kvar) in LOADS.items()})

    for microgrid_id, value in dict(source_state["base_active_kw"]).items():
        bus = mapping[str(microgrid_id)]
        active[bus] = active.get(bus, 0.0) + float(value) * aggregation_scale
    for microgrid_id, value in dict(source_state["base_reactive_kvar"]).items():
        bus = mapping[str(microgrid_id)]
        reactive[bus] = reactive.get(bus, 0.0) + float(value) * aggregation_scale
    return active, reactive


def _hop_distance_from_slack(network: ReferenceRadialNetwork) -> dict[str, int]:
    adjacency = {bus: set() for bus in network.bus_ids}
    for branch in network.branches:
        adjacency[branch.from_bus].add(branch.to_bus)
        adjacency[branch.to_bus].add(branch.from_bus)
    distance = {network.slack_bus: 0}
    queue = [network.slack_bus]
    while queue:
        bus = queue.pop(0)
        for neighbour in sorted(adjacency[bus]):
            if neighbour not in distance:
                distance[neighbour] = distance[bus] + 1
                queue.append(neighbour)
    return distance


def _active_with_quantities(
    network: NetworkModel,
    base_active_kw: Mapping[str, float],
    trades: Sequence[ReplayTrade],
    quantities_kwh: Sequence[float],
    interval_hours: float,
) -> dict[str, float]:
    active = {str(key): float(value) for key, value in base_active_kw.items()}
    for trade, quantity in zip(trades, quantities_kwh, strict=True):
        bus = network.bus_for_microgrid(trade.seller_id)
        active[bus] = active.get(bus, 0.0) + float(quantity) / interval_hours
    return active


def _evaluate_dispatch(
    *,
    network: NetworkModel,
    base_result: PowerFlowResult,
    base_active_kw: Mapping[str, float],
    base_reactive_kvar: Mapping[str, float],
    trades: Sequence[ReplayTrade],
    quantities_kwh: Sequence[float],
    proposed_kwh: Sequence[float],
    interval_hours: float,
    local_pv_kwh: float,
    requested_ev_kwh: float,
    grid_tariff: float,
    network_rate: float,
    order_label: str,
) -> EvaluatedDispatch:
    quantities = tuple(float(value) for value in quantities_kwh)
    if len(quantities) != len(trades) or len(proposed_kwh) != len(trades):
        raise ValueError("dispatch vectors do not match the trade count")
    if any(value < -1e-12 for value in quantities):
        raise ValueError("dispatch quantities cannot be negative")
    if any(value > float(limit) + 1e-8 for value, limit in zip(quantities, proposed_kwh, strict=True)):
        raise ValueError("corrective dispatch cannot exceed the proposal")
    active = _active_with_quantities(network, base_active_kw, trades, quantities, interval_hours)
    result = network.evaluate(active, base_reactive_kvar)
    incremental_loss_kwh = max(0.0, result.total_loss_kw - base_result.total_loss_kw) * interval_hours
    sent_by_id = {trade.trade_id: value for trade, value in zip(trades, quantities, strict=True)}
    loss_by_id = allocate_i2r_losses(sent_by_id, incremental_loss_kwh)
    losses = tuple(loss_by_id[trade.trade_id] for trade in trades)
    received = tuple(max(0.0, sent - loss) for sent, loss in zip(quantities, losses, strict=True))
    grid_replacement = max(0.0, requested_ev_kwh - local_pv_kwh - sum(received))
    p2p_cost = sum(
        delivered * trade.unit_energy_price
        for trade, delivered in zip(trades, received, strict=True)
    )
    network_charge = sum(received) * network_rate
    grid_cost = grid_replacement * grid_tariff
    return EvaluatedDispatch(
        quantities_kwh=quantities,
        result=result,
        received_kwh=received,
        losses_kwh=losses,
        grid_replacement_kwh=grid_replacement,
        p2p_cost=float(p2p_cost),
        grid_cost=float(grid_cost),
        network_charge=float(network_charge),
        objective_cost=float(p2p_cost + grid_cost + network_charge),
        order_label=order_label,
    )


def _corrective_redispatch(
    *,
    network: ReferenceRadialNetwork,
    base_result: PowerFlowResult,
    base_active_kw: Mapping[str, float],
    base_reactive_kvar: Mapping[str, float],
    trades: Sequence[ReplayTrade],
    proposed_kwh: Sequence[float],
    sequential_quantities_kwh: Sequence[float],
    interval_hours: float,
    local_pv_kwh: float,
    requested_ev_kwh: float,
    grid_tariff: float,
    network_rate: float,
    quantity_tolerance_kwh: float,
    requested_orderings: Iterable[str],
) -> EvaluatedDispatch:
    evaluation_cache: dict[tuple[float, ...], PowerFlowResult] = {}

    def power_flow(quantities: Sequence[float]) -> PowerFlowResult:
        key = tuple(float(value) for value in quantities)
        if key not in evaluation_cache:
            active = _active_with_quantities(network, base_active_kw, trades, key, interval_hours)
            evaluation_cache[key] = network.evaluate(active, base_reactive_kvar)
        return evaluation_cache[key]

    def feasible(quantities: Sequence[float]) -> bool:
        return network.is_feasible(power_flow(quantities))

    distances = _hop_distance_from_slack(network)
    available_orders: dict[str, list[int]] = {
        "price_then_id": sorted(
            range(len(trades)),
            key=lambda index: (trades[index].unit_energy_price, trades[index].trade_id),
        ),
        "near_to_slack": sorted(
            range(len(trades)),
            key=lambda index: (
                distances[network.bus_for_microgrid(trades[index].seller_id)],
                trades[index].trade_id,
            ),
        ),
        "far_from_slack": sorted(
            range(len(trades)),
            key=lambda index: (
                -distances[network.bus_for_microgrid(trades[index].seller_id)],
                trades[index].trade_id,
            ),
        ),
        "largest_proposal": sorted(
            range(len(trades)),
            key=lambda index: (-float(proposed_kwh[index]), trades[index].trade_id),
        ),
    }
    labels = [str(label) for label in requested_orderings]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("corrective orderings must be a non-empty unique list")
    unknown = set(labels) - set(available_orders)
    if unknown:
        raise ValueError(f"unsupported corrective orderings: {sorted(unknown)}")

    candidates = [
        _evaluate_dispatch(
            network=network,
            base_result=base_result,
            base_active_kw=base_active_kw,
            base_reactive_kvar=base_reactive_kvar,
            trades=trades,
            quantities_kwh=sequential_quantities_kwh,
            proposed_kwh=proposed_kwh,
            interval_hours=interval_hours,
            local_pv_kwh=local_pv_kwh,
            requested_ev_kwh=requested_ev_kwh,
            grid_tariff=grid_tariff,
            network_rate=network_rate,
            order_label="common_backoff_candidate",
        )
    ]
    for label in labels:
        quantities = [0.0] * len(trades)
        if not feasible(quantities):
            raise RuntimeError("corrective redispatch received an infeasible zero-trade base state")
        for index in available_orders[label]:
            lower = 0.0
            upper = float(proposed_kwh[index])
            full = list(quantities)
            full[index] = upper
            if feasible(full):
                quantities[index] = upper
                continue
            while upper - lower > quantity_tolerance_kwh:
                midpoint = (lower + upper) / 2.0
                candidate = list(quantities)
                candidate[index] = midpoint
                if feasible(candidate):
                    lower = midpoint
                else:
                    upper = midpoint
            quantities[index] = lower
        candidate = _evaluate_dispatch(
            network=network,
            base_result=base_result,
            base_active_kw=base_active_kw,
            base_reactive_kvar=base_reactive_kvar,
            trades=trades,
            quantities_kwh=quantities,
            proposed_kwh=proposed_kwh,
            interval_hours=interval_hours,
            local_pv_kwh=local_pv_kwh,
            requested_ev_kwh=requested_ev_kwh,
            grid_tariff=grid_tariff,
            network_rate=network_rate,
            order_label=label,
        )
        if not network.is_feasible(candidate.result):
            raise RuntimeError(f"corrective order {label} returned an infeasible dispatch")
        candidates.append(candidate)
    return min(
        candidates,
        key=lambda item: (item.objective_cost, -item.total_received_kwh, item.order_label),
    )


def _dispatch_row(
    *,
    topology: str,
    scenario_id: str,
    method: str,
    dispatch: EvaluatedDispatch,
    network: ReferenceRadialNetwork,
    base_result: PowerFlowResult,
    pre_result: PowerFlowResult,
    proposed_kwh: Sequence[float],
    requested_ev_kwh: float,
    local_pv_kwh: float,
    sequential_factor: float,
    source_config: Mapping[str, Any],
    aggregation_scale: float,
    proposal_fraction: float,
    network_balance_tolerance_kwh: float,
) -> dict[str, Any]:
    voltage_violations = len(dispatch.result.voltage_violations(network.limits))
    current_violations = len(dispatch.result.current_violations(network.limits, network.branch_limits_a))
    served = local_pv_kwh + dispatch.total_received_kwh + dispatch.grid_replacement_kwh
    unmet = max(0.0, requested_ev_kwh - served)
    service_identity_residual = requested_ev_kwh - served - unmet
    trade_identity_residual = dispatch.sent_kwh - dispatch.total_received_kwh - dispatch.total_loss_kwh
    return {
        "schema_version": SCHEMA_VERSION,
        "topology": topology,
        "scenario_id": scenario_id,
        "method": method,
        "corrective_order": dispatch.order_label,
        "evidence_class": "simulated_scaled_replay",
        "source_case": str(source_config["case"]),
        "source_timestamp": str(source_config["timestamp"]),
        "aggregation_scale": aggregation_scale,
        "proposal_fraction": proposal_fraction,
        "base_network_feasible": bool(network.is_feasible(base_result)),
        "full_proposal_network_feasible": bool(network.is_feasible(pre_result)),
        "pre_voltage_violations": len(pre_result.voltage_violations(network.limits)),
        "pre_current_violations": len(pre_result.current_violations(network.limits, network.branch_limits_a)),
        "post_network_feasible": bool(network.is_feasible(dispatch.result)),
        "post_voltage_violations": voltage_violations,
        "post_current_violations": current_violations,
        "base_min_voltage_pu": base_result.min_voltage_pu,
        "pre_min_voltage_pu": pre_result.min_voltage_pu,
        "pre_max_voltage_pu": pre_result.max_voltage_pu,
        "post_min_voltage_pu": dispatch.result.min_voltage_pu,
        "post_max_voltage_pu": dispatch.result.max_voltage_pu,
        "base_max_current_a": base_result.max_current_a,
        "pre_max_current_a": pre_result.max_current_a,
        "post_max_current_a": dispatch.result.max_current_a,
        "proposed_trade_kwh": float(sum(proposed_kwh)),
        "approved_sent_kwh": dispatch.sent_kwh,
        "approved_received_kwh": dispatch.total_received_kwh,
        "network_loss_kwh": dispatch.total_loss_kwh,
        "rejected_trade_kwh": float(sum(proposed_kwh) - dispatch.sent_kwh),
        "sequential_common_backoff_factor": sequential_factor,
        "ev_requested_kwh": requested_ev_kwh,
        "ev_served_kwh": served,
        "ev_unmet_kwh": unmet,
        "local_pv_used_kwh": local_pv_kwh,
        "grid_replacement_kwh": dispatch.grid_replacement_kwh,
        "p2p_procurement_cost": dispatch.p2p_cost,
        "grid_procurement_cost": dispatch.grid_cost,
        "network_charge": dispatch.network_charge,
        "energy_only_procurement_cost": dispatch.p2p_cost + dispatch.grid_cost,
        "procurement_objective_cost": dispatch.objective_cost,
        "ev_service_identity_residual_kwh": service_identity_residual,
        "trade_loss_identity_residual_kwh": trade_identity_residual,
        "network_active_balance_residual_kwh": (
            dispatch.result.active_power_balance_residual_kw()
            * float(source_config["interval_hours"])
        ),
        "network_balance_tolerance_kwh": network_balance_tolerance_kwh,
        "ev_service_preserved": abs(service_identity_residual) <= 1e-8 and unmet <= 1e-8,
        "energy_identities_pass": (
            abs(service_identity_residual) <= 1e-8
            and abs(trade_identity_residual) <= 1e-8
            and abs(dispatch.result.active_power_balance_residual_kw() * float(source_config["interval_hours"]))
            <= network_balance_tolerance_kwh
        ),
    }


def _trade_rows(
    *,
    topology: str,
    scenario_id: str,
    method: str,
    trades: Sequence[ReplayTrade],
    proposed_kwh: Sequence[float],
    dispatch: EvaluatedDispatch,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade, proposed, sent, received, loss in zip(
        trades,
        proposed_kwh,
        dispatch.quantities_kwh,
        dispatch.received_kwh,
        dispatch.losses_kwh,
        strict=True,
    ):
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "topology": topology,
                "scenario_id": scenario_id,
                "method": method,
                "trade_id": trade.trade_id,
                "seller_id": trade.seller_id,
                "buyer_id": trade.buyer_id,
                "unit_energy_price": trade.unit_energy_price,
                "proposed_kwh": proposed,
                "approved_sent_kwh": sent,
                "approved_received_kwh": received,
                "network_loss_kwh": loss,
                "rejected_kwh": proposed - sent,
                "loss_identity_residual_kwh": sent - received - loss,
            }
        )
    return rows


def _summarize(raw: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for (topology, scenario_id), group in raw.groupby(["topology", "scenario_id"], sort=True):
        by_method = group.set_index("method")
        sequential = by_method.loc["sequential_common_backoff"]
        corrective = by_method.loc["ac_corrective_redispatch"]
        cost_gap = float(sequential["procurement_objective_cost"] - corrective["procurement_objective_cost"])
        records.append(
            {
                "topology": topology,
                "scenario_id": scenario_id,
                "proposal_fraction": float(sequential["proposal_fraction"]),
                "base_feasible": bool(sequential["base_network_feasible"]),
                "full_proposal_violations": int(sequential["pre_voltage_violations"] + sequential["pre_current_violations"]),
                "sequential_backoff_factor": float(sequential["sequential_common_backoff_factor"]),
                "proposed_trade_kwh": float(sequential["proposed_trade_kwh"]),
                "sequential_approved_kwh": float(sequential["approved_received_kwh"]),
                "corrective_approved_kwh": float(corrective["approved_received_kwh"]),
                "corrective_additional_kwh": float(corrective["approved_received_kwh"] - sequential["approved_received_kwh"]),
                "sequential_cost": float(sequential["procurement_objective_cost"]),
                "corrective_cost": float(corrective["procurement_objective_cost"]),
                "energy_only_sequential_cost": float(sequential["energy_only_procurement_cost"]),
                "energy_only_corrective_cost": float(corrective["energy_only_procurement_cost"]),
                "energy_only_penalty_pct_same_dispatch": 100.0 * (
                    sequential["energy_only_procurement_cost"] / corrective["energy_only_procurement_cost"] - 1.0
                ) if corrective["energy_only_procurement_cost"] > 0 else 0.0,
                "observed_sequential_cost_penalty": cost_gap,
                "observed_sequential_cost_penalty_pct": 0.0 if float(corrective["procurement_objective_cost"]) == 0.0 else 100.0 * cost_gap / float(corrective["procurement_objective_cost"]),
                "sequential_service_preserved": bool(sequential["ev_service_preserved"]),
                "corrective_service_preserved": bool(corrective["ev_service_preserved"]),
                "sequential_post_feasible": bool(sequential["post_network_feasible"]),
                "corrective_post_feasible": bool(corrective["post_network_feasible"]),
                "maximum_abs_energy_identity_residual_kwh": float(
                    max(
                        group["ev_service_identity_residual_kwh"].abs().max(),
                        group["trade_loss_identity_residual_kwh"].abs().max(),
                        group["network_active_balance_residual_kwh"].abs().max(),
                    )
                ),
                "selected_corrective_order": str(corrective["corrective_order"]),
            }
        )
    return pd.DataFrame.from_records(records).sort_values(
        ["topology", "proposal_fraction"], kind="mergesort"
    ).reset_index(drop=True)


def _write_latex_table(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        "% Generated by scripts/14_run_network_optimality_revision.py",
        "% Values are simulated scaled-replay evidence, not field measurements or a global AC-OPF certificate.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Binding-network replay with fee-inclusive cost penalties and a scaled grid cap.}",
        "\\label{tab:reviewer-network-optimality}",
        "\\begin{tabular}{llrrrrrrc}",
        "\\hline",
        "Topology & Stress & Viol. & Back-off & Seq. recv. & Corr. recv. & Added & Cost penalty & Service \\\\",
        " &  &  & factor & (kWh) & (kWh) & (kWh) & (\\%) & preserved \\\\",
        "\\hline",
    ]
    for row in summary.itertuples(index=False):
        service = "yes" if row.sequential_service_preserved and row.corrective_service_preserved else "no"
        lines.append(
            f"{str(row.topology).replace('_', r'\_')} & {100 * float(row.proposal_fraction):.0f}\\% & "
            f"{int(row.full_proposal_violations)} & {float(row.sequential_backoff_factor):.3f} & "
            f"{float(row.sequential_approved_kwh):.2f} & {float(row.corrective_approved_kwh):.2f} & "
            f"{float(row.corrective_additional_kwh):.2f} & {float(row.observed_sequential_cost_penalty_pct):.2f} & {service} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_figures(summary: pd.DataFrame, output_dir: Path) -> list[Path]:
    topology_labels = {"five_bus": "5 MG + slack", "ieee33": "IEEE-33"}
    labels = [
        f"{topology_labels.get(str(row.topology), str(row.topology))}\n{float(row.proposal_fraction):.0%}"
        for row in summary.itertuples(index=False)
    ]
    x = list(range(len(summary)))
    figure_paths: list[Path] = []

    fig, axis = plt.subplots(figsize=(9.2, 4.4))
    width = 0.36
    axis.bar([value - width / 2 for value in x], summary["sequential_approved_kwh"], width, label="Sequential back-off", color="#4776b4")
    axis.bar([value + width / 2 for value in x], summary["corrective_approved_kwh"], width, label="Corrective redispatch", color="#e17c45")
    axis.set_ylabel("Approved received P2P energy (kWh)")
    axis.set_xticks(x, labels)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = output_dir / f"approved_trade_comparison.{suffix}"
        metadata = {"Creator": "Objective3 reviewer revision", "CreationDate": None, "ModDate": None} if suffix == "pdf" else None
        fig.savefig(path, dpi=220, bbox_inches="tight", metadata=metadata)
        figure_paths.append(path)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9.2, 4.4))
    bars = axis.bar(x, summary["observed_sequential_cost_penalty_pct"], color="#5b9a63")
    axis.set_ylabel("Fee-inclusive cost penalty (%)")
    axis.set_xticks(x, labels)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, summary["observed_sequential_cost_penalty_pct"], strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{float(value):.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = output_dir / f"cost_gap_comparison.{suffix}"
        metadata = {"Creator": "Objective3 reviewer revision", "CreationDate": None, "ModDate": None} if suffix == "pdf" else None
        fig.savefig(path, dpi=220, bbox_inches="tight", metadata=metadata)
        figure_paths.append(path)
    plt.close(fig)
    return figure_paths


def run_network_optimality_revision(
    *,
    config: Mapping[str, Any],
    output_dir: str | Path,
    config_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the deterministic binding-network reviewer experiment."""

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_trades, source_state, source_path = _load_source_interval(config)
    source_config = dict(config["source"])
    interval_hours = float(source_config["interval_hours"])
    aggregation_scale = float(config["aggregation_scale"])
    grid_tariff = float(config["grid_tariff"])
    network_rate = float(config["network_charge_per_delivered_kwh"])
    site_limit_kw = float(config["unscaled_site_grid_limit_kw"]) * aggregation_scale
    thermal_reserve = float(config["thermal_reserve_a"])
    voltage_reserve = float(config["voltage_reserve_pu"])
    if not all(isfinite(v) and v > 0 for v in (site_limit_kw, thermal_reserve, voltage_reserve)):
        raise ValueError("reserves and grid cap must be positive")
    if not isfinite(network_rate) or network_rate < 0:
        raise ValueError("invalid network fee")
    tolerance = float(config["corrective_quantity_tolerance_kwh"])
    network_balance_tolerance = float(config["network_balance_tolerance_kwh"])
    if (
        interval_hours <= 0.0
        or aggregation_scale <= 0.0
        or grid_tariff < 0.0
        or tolerance <= 0.0
        or network_balance_tolerance <= 0.0
    ):
        raise ValueError("invalid interval, aggregation, tariff, or tolerance")
    fractions = [float(value) for value in config["proposal_fractions"]]
    if not fractions or any(not 0.0 < value <= 1.0 for value in fractions):
        raise ValueError("proposal fractions must lie in (0, 1]")
    topologies = [str(value) for value in config["topologies"]]
    if not topologies or len(set(topologies)) != len(topologies):
        raise ValueError("topologies must be a non-empty unique list")

    scheduled_ev_kwh = (
        sum(float(value) for value in dict(source_state["scheduled_ev_kw"]).values())
        * aggregation_scale
        * interval_hours
    )
    local_pv_kwh = (
        sum(float(value) for value in dict(source_state["local_pv_used_kw"]).values())
        * aggregation_scale
        * interval_hours
    )
    source_deficit_kwh = sum(trade.source_proposed_kwh for trade in source_trades) * aggregation_scale
    if abs((scheduled_ev_kwh - local_pv_kwh) - source_deficit_kwh) > 1e-6:
        raise RuntimeError("source C10 interval does not close scheduled EV = local PV + proposed P2P")

    raw_records: list[dict[str, Any]] = []
    trade_records: list[dict[str, Any]] = []
    for topology in topologies:
        topology_config = dict(config["network_cases"][topology])
        physical, mapping = _build_network(topology, topology_config)
        network = guarded_network(physical, thermal_reserve, voltage_reserve)
        base_active, base_reactive = _base_state(
            topology,
            topology_config,
            mapping,
            source_state,
            aggregation_scale,
        )
        base_result = network.evaluate(base_active, base_reactive)
        if not network.is_feasible(base_result):
            raise RuntimeError(f"{topology} reviewer stress base is infeasible")

        for fraction in fractions:
            scenario_id = f"{topology.upper()}_P2P_{int(round(100 * fraction)):03d}"
            proposed = tuple(
                trade.source_proposed_kwh * aggregation_scale * fraction
                for trade in source_trades
            )
            network_trades = [
                NetworkTrade(
                    trade_id=trade.trade_id,
                    seller_id=trade.seller_id,
                    buyer_id=trade.buyer_id,
                    proposed_kwh=quantity,
                )
                for trade, quantity in zip(source_trades, proposed, strict=True)
            ]
            screened = screen_trades(
                network,
                network_trades,
                interval_hours=interval_hours,
                base_active_kw=base_active,
                base_reactive_kvar=base_reactive,
                buyer_demand_in_base=True,
                factor_tolerance=float(config["sequential_factor_tolerance"]),
                maximum_backoff_iterations=int(config["maximum_backoff_iterations"]),
            )
            if physical.is_feasible(screened.pre_result) or not screened.pre_result.converged:
                raise RuntimeError(f"{scenario_id}: a converged physical violation is required")
            if not screened.base_network_feasible:
                raise RuntimeError(f"{scenario_id} is not initially base-feasible")
            if screened.pre_voltage_violations + screened.pre_current_violations <= 0:
                raise RuntimeError(f"{scenario_id} is vacuous: full P2P proposal does not bind")
            if not screened.feasible:
                raise RuntimeError(f"{scenario_id} common back-off did not restore AC feasibility")
            sequential_quantities = tuple(item.approved_sent_kwh for item in screened.approved_trades)
            sequential = _evaluate_dispatch(
                network=network,
                base_result=base_result,
                base_active_kw=base_active,
                base_reactive_kvar=base_reactive,
                trades=source_trades,
                quantities_kwh=sequential_quantities,
                proposed_kwh=proposed,
                interval_hours=interval_hours,
                local_pv_kwh=local_pv_kwh,
                requested_ev_kwh=scheduled_ev_kwh,
                grid_tariff=grid_tariff,
                network_rate=network_rate,
                order_label="common_factor",
            )
            corrective = _corrective_redispatch(
                network=network,
                base_result=base_result,
                base_active_kw=base_active,
                base_reactive_kvar=base_reactive,
                trades=source_trades,
                proposed_kwh=proposed,
                sequential_quantities_kwh=sequential_quantities,
                interval_hours=interval_hours,
                local_pv_kwh=local_pv_kwh,
                requested_ev_kwh=scheduled_ev_kwh,
                grid_tariff=grid_tariff,
                network_rate=network_rate,
                quantity_tolerance_kwh=tolerance,
                requested_orderings=config["corrective_orderings"],
            )
            if corrective.objective_cost > sequential.objective_cost + 1e-8:
                raise RuntimeError("corrective candidate selection cannot be worse than its included sequential candidate")

            for method, dispatch in (
                ("sequential_common_backoff", sequential),
                ("ac_corrective_redispatch", corrective),
            ):
                raw_records.append(
                    _dispatch_row(
                        topology=topology,
                        scenario_id=scenario_id,
                        method=method,
                        dispatch=dispatch,
                        network=physical,
                        base_result=base_result,
                        pre_result=screened.pre_result,
                        proposed_kwh=proposed,
                        requested_ev_kwh=scheduled_ev_kwh,
                        local_pv_kwh=local_pv_kwh,
                        sequential_factor=screened.backoff_factor,
                        source_config=source_config,
                        aggregation_scale=aggregation_scale,
                        proposal_fraction=fraction,
                        network_balance_tolerance_kwh=network_balance_tolerance,
                    )
                )
                currents = dispatch.result.branch_current_a
                margins = {b: physical.branch_limits_a[b] - currents[b] for b in currents}
                residual = {mg: (kw - source_state["local_pv_used_kw"][mg]) * aggregation_scale
                            for mg, kw in source_state["scheduled_ev_kw"].items()}
                for trade, delivered in zip(source_trades, dispatch.received_kwh, strict=True):
                    residual[trade.buyer_id] -= delivered / interval_hours
                if min(residual.values()) < -1e-7 or max(residual.values()) > site_limit_kw + 1e-7:
                    raise RuntimeError(f"{scenario_id} violates the scaled site grid bound")
                if abs(sum(residual.values()) * interval_hours - dispatch.grid_replacement_kwh) > 1e-7:
                    raise RuntimeError("grid replacement failed site reconciliation")
                if not network.is_feasible(dispatch.result) or min(margins.values()) < thermal_reserve - 1e-9:
                    raise RuntimeError(f"{scenario_id} violates the numerical reserve")
                raw_records[-1].update(
                    binding_branch=min(margins, key=margins.get),
                    minimum_ampacity_headroom_a=min(margins.values()),
                    solver_tolerance_pu=network.tolerance,
                    post_iterations=dispatch.result.iterations,
                    grid_kw_by_site_json=json.dumps(residual, sort_keys=True),
                    grid_limit_kw_per_site=site_limit_kw,
                    max_site_import_kw=max(residual.values()),
                    base_physical_loss_kwh=base_result.total_loss_kw * interval_hours,
                    post_physical_loss_kwh=dispatch.result.total_loss_kw * interval_hours,
                    network_rate_per_kwh=network_rate,
                )
                trade_records.extend(
                    _trade_rows(
                        topology=topology,
                        scenario_id=scenario_id,
                        method=method,
                        trades=source_trades,
                        proposed_kwh=proposed,
                        dispatch=dispatch,
                    )
                )

    raw = pd.DataFrame.from_records(raw_records).sort_values(
        ["topology", "proposal_fraction", "method"], kind="mergesort"
    ).reset_index(drop=True)
    trade_frame = pd.DataFrame.from_records(trade_records).sort_values(
        ["topology", "scenario_id", "method", "trade_id"], kind="mergesort"
    ).reset_index(drop=True)
    summary = _summarize(raw)
    if not raw["base_network_feasible"].all() or raw["full_proposal_network_feasible"].any():
        raise RuntimeError("non-vacuity gate failed")
    if not raw["post_network_feasible"].all() or not raw["ev_service_preserved"].all():
        raise RuntimeError("post-correction feasibility/service gate failed")
    if not raw["energy_identities_pass"].all():
        raise RuntimeError("post-correction energy identity gate failed")

    raw_path = output / "network_optimality_raw.csv"
    trade_path = output / "network_optimality_trade_results.csv"
    summary_path = output / "network_optimality_summary.csv"
    manuscript_csv = output / "manuscript_table_network_optimality.csv"
    latex_path = output / "manuscript_table_network_optimality.tex"
    raw.to_csv(raw_path, index=False)
    trade_frame.to_csv(trade_path, index=False)
    summary.to_csv(summary_path, index=False)
    summary.to_csv(manuscript_csv, index=False)
    _write_latex_table(summary, latex_path)
    figure_paths = _write_figures(summary, output)

    config_file = Path(config_path).resolve() if config_path is not None else None
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "evidence_class": "simulated_scaled_replay",
        "source_case": source_config["case"],
        "source_timestamp": source_config["timestamp"],
        "source_csv": str(source_path.relative_to(ROOT)) if source_path.is_relative_to(ROOT) else str(source_path),
        "source_csv_sha256": _sha256_file(source_path),
        "config_path": None if config_file is None else str(config_file.relative_to(ROOT)) if config_file.is_relative_to(ROOT) else str(config_file),
        "config_sha256": None if config_file is None else _sha256_file(config_file),
        "module_sha256": _sha256_file(Path(__file__)),
        "python_version": platform.python_version(),
        "topologies": topologies,
        "proposal_fractions": fractions,
        "raw_rows": len(raw),
        "trade_rows": len(trade_frame),
        "summary_rows": len(summary),
        "all_bases_feasible": bool(raw["base_network_feasible"].all()),
        "all_full_proposals_binding": bool((~raw["full_proposal_network_feasible"]).all()),
        "all_post_dispatches_feasible": bool(raw["post_network_feasible"].all()),
        "all_ev_service_preserved": bool(raw["ev_service_preserved"].all()),
        "all_energy_identities_pass": bool(raw["energy_identities_pass"].all()),
        "strict_corrective_improvement_cases": int((summary["observed_sequential_cost_penalty"] > 1e-8).sum()),
        "thermal_reserve_a": thermal_reserve,
        "voltage_reserve_pu": voltage_reserve,
        "objective": "Grid and seller procurement plus the configured network fee per delivered kWh, before ledger rounding",
        "energy_only_sensitivity": "Both costs on the same selected dispatches with the fee excluded",
        "grid_limit_kw_per_scaled_site": site_limit_kw,
        "interpretation": (
            "The reported gap is the observed penalty relative to a deterministic AC-feasible "
            "corrective redispatch search; it is not a certified global AC-OPF optimality gap."
        ),
        "limitations": [
            "balanced three-phase software power flow",
            "synthetic five-bus interface feeder and standard IEEE-33 benchmark mapping",
            "scaled replay of one frozen C10 interval",
            "assumed branch thermal deratings used to create initially feasible binding cases",
            "corrective priority-order search is not global nonlinear AC optimal power flow",
        ],
    }
    artifacts = [raw_path, trade_path, summary_path, manuscript_csv, latex_path, *figure_paths]
    metadata["artifact_sha256"] = {
        path.name: _sha256_file(path) for path in sorted(artifacts, key=lambda item: item.name)
    }
    _write_json(output / "network_optimality_metadata.json", metadata)
    return raw, summary, trade_frame

