"""AC feasibility screening and proportional back-off of proposed trades."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, isfinite, tan
from time import perf_counter
from typing import Any, Iterable, Mapping

from .backoff import BackoffResult, monotone_backoff
from .interface import NetworkModel, PowerFlowResult, count_limit_violations
from .losses import allocate_i2r_losses, reconcile_trade_losses


@dataclass(frozen=True)
class NetworkTrade:
    trade_id: str
    seller_id: str
    buyer_id: str
    proposed_kwh: float
    seller_bus: str | None = None
    buyer_bus: str | None = None

    @property
    def scheduled_kwh(self) -> float:
        return self.proposed_kwh

    @classmethod
    def from_value(cls, value: Any, sequence: int = 1) -> "NetworkTrade":
        def field(*names: str, default: Any = None) -> Any:
            if isinstance(value, Mapping):
                for name in names:
                    if name in value:
                        return value[name]
            else:
                for name in names:
                    if hasattr(value, name):
                        return getattr(value, name)
            return default

        seller = field("seller_id")
        buyer = field("buyer_id")
        if seller is None or buyer is None:
            raise ValueError("network trade requires seller_id and buyer_id")
        quantity = float(field("proposed_kwh", "scheduled_kwh", "quantity_kwh", default=0.0))
        if quantity < 0 or not isfinite(quantity):
            raise ValueError("proposed_kwh must be finite and non-negative")
        return cls(
            trade_id=str(field("trade_id", default=f"T{sequence:06d}")),
            seller_id=str(seller),
            buyer_id=str(buyer),
            proposed_kwh=quantity,
            seller_bus=None if field("seller_bus", "seller_bus_id") is None else str(field("seller_bus", "seller_bus_id")),
            buyer_bus=None if field("buyer_bus", "buyer_bus_id") is None else str(field("buyer_bus", "buyer_bus_id")),
        )


@dataclass(frozen=True)
class ApprovedTrade:
    trade_id: str
    seller_id: str
    buyer_id: str
    proposed_kwh: float
    approved_sent_kwh: float
    received_kwh: float
    loss_kwh: float
    loss_pct: float
    backoff_factor: float
    seller_bus: str
    buyer_bus: str

    @property
    def approved_kwh(self) -> float:
        return self.approved_sent_kwh


@dataclass(frozen=True)
class NetworkScreeningResult:
    network_id: str
    topology_status: str
    base_result: PowerFlowResult
    pre_result: PowerFlowResult
    post_result: PowerFlowResult
    backoff_factor: float
    approved_trades: tuple[ApprovedTrade, ...]
    base_network_feasible: bool
    network_runtime_ms: float
    backoff_iterations: int
    reason: str
    buyer_demand_in_base: bool = False

    @property
    def base_min_voltage_pu(self) -> float:
        return self.base_result.min_voltage_pu

    @property
    def base_max_voltage_pu(self) -> float:
        return self.base_result.max_voltage_pu

    @property
    def base_max_current_a(self) -> float:
        return self.base_result.max_current_a

    @property
    def base_voltage_violations(self) -> int:
        return len(self.base_result.voltage_violations(self._limits))

    @property
    def base_current_violations(self) -> int:
        return len(self.base_result.current_violations(self._limits, self._branch_limits))

    @property
    def pre_min_voltage_pu(self) -> float:
        return self.pre_result.min_voltage_pu

    @property
    def pre_max_voltage_pu(self) -> float:
        return self.pre_result.max_voltage_pu

    @property
    def pre_max_current_a(self) -> float:
        return self.pre_result.max_current_a

    @property
    def post_min_voltage_pu(self) -> float:
        return self.post_result.min_voltage_pu

    @property
    def post_max_voltage_pu(self) -> float:
        return self.post_result.max_voltage_pu

    @property
    def post_max_current_a(self) -> float:
        return self.post_result.max_current_a

    @property
    def pre_voltage_violations(self) -> int:
        return len(self.pre_result.voltage_violations(self._limits))

    @property
    def pre_current_violations(self) -> int:
        return len(self.pre_result.current_violations(self._limits, self._branch_limits))

    @property
    def post_voltage_violations(self) -> int:
        return len(self.post_result.voltage_violations(self._limits))

    @property
    def post_current_violations(self) -> int:
        return len(self.post_result.current_violations(self._limits, self._branch_limits))

    # Limits are attached in __post_init__ through private fields supplied by
    # the factory below.  They remain absent from CSV/domain serialization.
    _limits: Any = None
    _branch_limits: Any = None

    @property
    def feasible(self) -> bool:
        return self.base_network_feasible and self.post_voltage_violations == 0 and self.post_current_violations == 0 and self.post_result.converged


@dataclass(frozen=True)
class _CandidateEvaluation:
    result: PowerFlowResult
    attributable_loss_kwh: float
    loss_fixed_point_converged: bool


def _bus_mapping(network: NetworkModel, values: Mapping[str, float] | None) -> dict[str, float]:
    result = {bus: 0.0 for bus in network.bus_ids}
    for identity, raw in (values or {}).items():
        bus = identity if identity in network.bus_ids else network.bus_for_microgrid(identity)
        if bus == network.slack_bus and abs(float(raw)) > 1e-12:
            raise ValueError("base slack injection cannot be specified")
        result[bus] += float(raw)
    if any(not isfinite(value) for value in result.values()):
        raise ValueError("base injections must be finite")
    return result


def _reactive_for_net_active(active_kw: float, load_power_factor: float) -> float:
    if active_kw >= 0:
        return 0.0  # reference PV generation is unity power factor
    return -abs(active_kw) * tan(acos(load_power_factor))


def screen_trades(
    network: NetworkModel,
    trades: Iterable[NetworkTrade | Mapping[str, Any] | Any],
    *,
    interval_hours: float,
    base_active_kw: Mapping[str, float] | None = None,
    base_reactive_kvar: Mapping[str, float] | None = None,
    buyer_demand_in_base: bool = False,
    ev_power_factor_lagging: float = 0.95,
    factor_tolerance: float = 1e-5,
    maximum_backoff_iterations: int = 60,
) -> NetworkScreeningResult:
    """Validate all interval trades and back them off by one common factor.

    The common factor preserves seller/buyer allocation proportions. Base
    injections are kept fixed. If ``buyer_demand_in_base`` is false (the
    backwards-compatible transaction-only mode), a trade adds seller injection
    and buyer withdrawal. If true, the physical base already contains the
    buyer's complete scheduled load; a trade therefore adds only the seller's
    incremental PV generation and must not duplicate buyer consumption.

    Embedded-load mode attributes the non-negative increase in the actual
    full-state branch I2R loss over the fixed base state to the trades. This
    keeps the voltage/current and loss evidence on the same operating state
    while retaining the auditable ``sent = received + loss`` settlement
    identity. If seller injection reduces total feeder loss, the settlement
    allocation is conservatively floored at zero while both base and post
    total losses remain available on the returned power-flow results. If the
    base network is infeasible, no trade is approved and the result reports
    that condition.
    """

    started = perf_counter()
    if interval_hours <= 0 or not isfinite(interval_hours):
        raise ValueError("interval_hours must be finite and positive")
    if not 0 < ev_power_factor_lagging <= 1:
        raise ValueError("EV power factor must lie in (0, 1]")
    rows = [NetworkTrade.from_value(item, idx) for idx, item in enumerate(trades, start=1)]
    if len({row.trade_id for row in rows}) != len(rows):
        raise ValueError("trade IDs must be unique per interval")
    for row in rows:
        if row.seller_id == row.buyer_id:
            raise ValueError("a microgrid cannot trade with itself")

    base_p = _bus_mapping(network, base_active_kw)
    if base_reactive_kvar is None:
        base_q = {
            bus: _reactive_for_net_active(power, ev_power_factor_lagging)
            for bus, power in base_p.items()
        }
    else:
        base_q = _bus_mapping(network, base_reactive_kvar)

    resolved: list[tuple[NetworkTrade, str, str]] = []
    for row in rows:
        seller_bus = row.seller_bus or network.bus_for_microgrid(row.seller_id)
        buyer_bus = row.buyer_bus or network.bus_for_microgrid(row.buyer_id)
        if seller_bus not in network.bus_ids or buyer_bus not in network.bus_ids:
            raise KeyError("trade references unknown network bus")
        if seller_bus == buyer_bus:
            raise ValueError("seller and buyer must map to different buses")
        resolved.append((row, seller_bus, buyer_bus))

    # Solve the fixed base case once. Trade loss is then the non-negative
    # increment in physical branch I2R loss above this result.
    base_result = network.evaluate(base_p, base_q)
    cache: dict[float, _CandidateEvaluation] = {
        0.0: _CandidateEvaluation(base_result, 0.0, True)
    }

    def evaluate_factor(factor: float) -> _CandidateEvaluation:
        if factor in cache:
            return cache[factor]
        sent_by_id = {row.trade_id: row.proposed_kwh * factor for row, _s, _b in resolved}
        loss_by_id = {trade_id: 0.0 for trade_id in sent_by_id}
        total_sent = sum(sent_by_id.values())
        result = base_result
        fixed_point_converged = factor == 0.0
        attributable_loss = 0.0
        for _iteration in range(50):
            active = dict(base_p)
            reactive = dict(base_q)
            for row, seller_bus, buyer_bus in resolved:
                sent_kw = sent_by_id[row.trade_id] / interval_hours
                received_kw = max(0.0, sent_by_id[row.trade_id] - loss_by_id[row.trade_id]) / interval_hours
                active[seller_bus] += sent_kw
                if not buyer_demand_in_base:
                    active[buyer_bus] -= received_kw
                    reactive[buyer_bus] -= received_kw * tan(acos(ev_power_factor_lagging))
            result = network.evaluate(active, reactive)
            if not result.converged:
                break
            # In embedded-load mode the complete buyer demand remains fixed in
            # the physical base, so only seller PV is added above. In legacy
            # trade-only mode both sides are added. In either case, allocate
            # the non-negative I2R increment from this same solved state.
            new_loss = max(
                0.0, result.total_loss_kw - base_result.total_loss_kw
            ) * interval_hours
            if new_loss > total_sent + 1e-9:
                attributable_loss = new_loss
                break
            new_allocation = allocate_i2r_losses(sent_by_id, new_loss)
            difference = max(
                (abs(new_allocation[key] - loss_by_id[key]) for key in loss_by_id),
                default=0.0,
            )
            loss_by_id = new_allocation
            attributable_loss = new_loss
            if difference <= 1e-9:
                fixed_point_converged = True
                break
        candidate = _CandidateEvaluation(result, attributable_loss, fixed_point_converged)
        cache[factor] = candidate
        return candidate

    def candidate_is_feasible(candidate: _CandidateEvaluation) -> bool:
        return candidate.loss_fixed_point_converged and network.is_feasible(candidate.result)

    pre_candidate = evaluate_factor(1.0)
    base_network_feasible = network.is_feasible(base_result)
    if not base_network_feasible:
        # A trade may not conceal an infeasible scheduled operating point. The
        # scheduler/network gate must see and correct the base-state violation.
        backoff = BackoffResult(
            factor=0.0,
            evaluation=cache[0.0],
            feasible=False,
            iterations=0,
            factors_checked=(1.0, 0.0),
            reason="base network infeasible even with zero trade",
        )
    else:
        backoff = monotone_backoff(
            evaluate_factor,
            candidate_is_feasible,
            factor_tolerance=factor_tolerance,
            maximum_iterations=maximum_backoff_iterations,
        )
    pre = pre_candidate.result
    post_candidate = backoff.evaluation
    post = post_candidate.result
    base = base_result
    factor = backoff.factor if backoff.feasible else 0.0

    # Attribute only the non-negative I2R increment above the fixed base case.
    # In the common trade-only validation case this is the complete solved loss.
    attributable_loss_kwh = post_candidate.attributable_loss_kwh
    provisional = [
        {
            "trade_id": row.trade_id,
            "proposed_kwh": row.proposed_kwh,
            "approved_sent_kwh": row.proposed_kwh * factor,
        }
        for row, _seller_bus, _buyer_bus in resolved
    ]
    reconciled = {
        row.trade_id: row for row in reconcile_trade_losses(provisional, attributable_loss_kwh)
    }
    approved = tuple(
        ApprovedTrade(
            trade_id=row.trade_id,
            seller_id=row.seller_id,
            buyer_id=row.buyer_id,
            proposed_kwh=row.proposed_kwh,
            approved_sent_kwh=reconciled[row.trade_id].sent_kwh,
            received_kwh=reconciled[row.trade_id].received_kwh,
            loss_kwh=reconciled[row.trade_id].loss_kwh,
            loss_pct=reconciled[row.trade_id].loss_pct,
            backoff_factor=factor,
            seller_bus=seller_bus,
            buyer_bus=buyer_bus,
        )
        for row, seller_bus, buyer_bus in resolved
    )
    runtime_ms = (perf_counter() - started) * 1000.0
    return NetworkScreeningResult(
        network_id=network.network_id,
        topology_status=network.topology_status,
        base_result=base_result,
        pre_result=pre,
        post_result=post,
        backoff_factor=factor,
        approved_trades=approved,
        base_network_feasible=base_network_feasible,
        network_runtime_ms=runtime_ms,
        backoff_iterations=backoff.iterations,
        reason=backoff.reason,
        buyer_demand_in_base=buyer_demand_in_base,
        _limits=network.limits,
        _branch_limits=network.branch_limits_a,
    )


screen_and_backoff = screen_trades
