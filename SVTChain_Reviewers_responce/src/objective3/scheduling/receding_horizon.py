from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from .baselines import reactive_urgency_first_action, uncontrolled_first_action
from .optimizer import HorizonInputs, solve_horizon_lp
from .risk_optimizer import (
    SOLVER_FEASIBILITY_TOLERANCE_KWH,
    RiskHorizonInputs,
    solve_scenario_cvar_lp,
)
from ..market.confidence_roles import confidence_roles_from_scenarios
from ..uncertainty.scenario_generator import (
    JointForecastScenarios,
    scenario_content_hash,
)
from .state import (
    ENERGY_STATE_QUANTUM_KWH,
    POWER_STATE_QUANTUM_KW,
    EVSession,
    gateway_representable_optimizer_state,
    optimizer_state_metadata,
)
from .urgency import minimum_required_now_kwh, remaining_slots, urgency_score


AGGREGATE_EARLIEST_CHARGE = "aggregate_earliest_charge"
EXACT_FUTURE_ARRIVALS_ONLY = "exact_future_arrivals_only"
DECISION_PATH_SCHEMA_VERSION = "objective3.closed-loop-runtime.v1"
DECISION_PATH_ORDER = (
    "state>causal_forecast>optimizer>market>ac_screen>execution"
)
RUNTIME_DATA_CLASSIFICATION = (
    "measured_process_runtime_on_derived_closed_loop_simulation"
)
RUNTIME_MEASUREMENT_METHOD = (
    "same_interval_scheduler_loop_plus_market_network_component_time"
)


def _physical_deliverable_action(
    requested_action_kwh: float,
    optimizer_session: EVSession,
    physical_session: EVSession,
    timestamp: pd.Timestamp,
    slot_minutes: int,
) -> float:
    """Map a gateway-resolution command to exact physical delivery.

    A ROUND_HALF_UP wire value can overstate or understate the physical charger
    cap by at most half a mW. A physical deadline floor is applied only when
    its increment fits the maximum accumulated representation error for the
    remaining slots. Source-precision charger saturation and a terminal
    sub-mWh remainder are likewise reconciled before commitment. If a charger
    cap prevents immediate closure and a later slot exists, enough energy is
    deferred to leave one representable mWh for that slot. All adjustments are
    visible to market/network screening and execution; none mutates physical
    state before commitment.
    """

    requested = max(0.0, float(requested_action_kwh))
    slot_hours = slot_minutes / 60.0
    optimizer_cap = min(
        float(optimizer_session.remaining_energy_kwh),
        optimizer_session.max_charging_kw * slot_hours,
    )
    physical_cap = min(
        float(physical_session.remaining_energy_kwh),
        physical_session.max_charging_kw * slot_hours,
    )
    planned = min(requested, physical_cap)
    physical_minimum = minimum_required_now_kwh(
        physical_session,
        timestamp,
        slot_minutes,
    )
    future_slots = max(
        0,
        remaining_slots(physical_session, timestamp, slot_minutes) - 1,
    )
    representation_allowance = (
        ENERGY_STATE_QUANTUM_KWH / 2.0
        + future_slots * POWER_STATE_QUANTUM_KW / 2.0 * slot_hours
    )
    minimum_difference = physical_minimum - planned
    if (
        physical_minimum > planned
        and minimum_difference
        <= representation_allowance + 1e-12
    ):
        planned = min(physical_cap, physical_minimum)
    exhausts_visible_cap = requested >= optimizer_cap - 1e-10
    representation_residue = physical_cap - planned
    if (
        exhausts_visible_cap
        and representation_residue > 0.0
        and representation_residue <= ENERGY_STATE_QUANTUM_KWH / 2.0 + 1e-15
    ):
        planned = physical_cap
    terminal_residue = float(physical_session.remaining_energy_kwh) - planned
    if (
        planned > 0.0
        and terminal_residue > 0.0
        and terminal_residue <= ENERGY_STATE_QUANTUM_KWH / 2.0 + 1e-15
        and planned + terminal_residue <= physical_cap + 1e-15
    ):
        planned += terminal_residue
    elif (
        planned > 0.0
        and terminal_residue > 0.0
        and terminal_residue < ENERGY_STATE_QUANTUM_KWH / 2.0
        and remaining_slots(physical_session, timestamp, slot_minutes) > 1
    ):
        representable_remaining = min(
            ENERGY_STATE_QUANTUM_KWH,
            float(physical_session.remaining_energy_kwh),
        )
        deferred = representable_remaining - terminal_residue
        if deferred <= planned + 1e-15:
            planned = max(0.0, planned - deferred)
    return planned


def _canonical_nonnegative_solver_value(
    value: object,
    *,
    name: str,
    case: str,
    timestamp: pd.Timestamp,
    microgrid_id: str,
    tolerance_kwh: float = SOLVER_FEASIBILITY_TOLERANCE_KWH,
) -> float:
    """Canonicalize a bounded LP output without masking invalid values."""

    result = float(value)

    context = (
        f"case={case}, timestamp={pd.Timestamp(timestamp).isoformat()}, "
        f"microgrid_id={microgrid_id}"
    )

    if not np.isfinite(result):
        raise RuntimeError(
            f"{name} is non-finite: {value!r}; {context}"
        )

    if result < -float(tolerance_kwh):
        raise RuntimeError(
            f"{name} is materially negative: {result:.17g} kWh; "
            f"tolerance={tolerance_kwh:.17g} kWh; {context}"
        )

    return 0.0 if result < 0.0 else result


@dataclass
class ForecastProvider:
    pv: Callable[[pd.Timestamp, int], np.ndarray]
    ev: Callable[[pd.Timestamp, int], np.ndarray]
    label: str
    ev_semantics: str = AGGREGATE_EARLIEST_CHARGE

    def __post_init__(self) -> None:
        supported = {AGGREGATE_EARLIEST_CHARGE, EXACT_FUTURE_ARRIVALS_ONLY}
        if self.ev_semantics not in supported:
            raise ValueError(
                f"unsupported EV forecast semantics {self.ev_semantics!r}; "
                f"expected one of {sorted(supported)}"
            )


@dataclass
class ForecastDistributionProvider:
    median_pv: Callable[[pd.Timestamp, int], np.ndarray]
    median_ev: Callable[[pd.Timestamp, int], np.ndarray]
    scenarios: Callable[[pd.Timestamp, int], JointForecastScenarios]
    label: str
    ev_semantics: str = AGGREGATE_EARLIEST_CHARGE

    def __post_init__(self) -> None:
        supported = {AGGREGATE_EARLIEST_CHARGE, EXACT_FUTURE_ARRIVALS_ONLY}
        if self.ev_semantics not in supported:
            raise ValueError(
                f"unsupported EV forecast semantics {self.ev_semantics!r}; "
                f"expected one of {sorted(supported)}"
            )


class CurrentStateBoundary(Protocol):
    """Transport boundary that returns only the scheduler-visible current state."""

    def read_current_state(
        self,
        timestamp: pd.Timestamp,
        connected_sessions: Sequence[EVSession],
        current_pv_kw: Mapping[str, float],
        microgrids: Sequence[str],
    ) -> tuple[list[EVSession], dict[str, float]]: ...

    def commit_plan(
        self,
        timestamp: pd.Timestamp,
        connected_sessions: Sequence[EVSession],
        current_pv_kw: Mapping[str, float],
        pv_safe_kw: np.ndarray,
        future_ev_kw: np.ndarray,
        actions_kwh: Mapping[str, float],
        forecast_label: str,
        market_network_decision: Mapping[str, object],
    ) -> object: ...

    def mark_delivery_started(self, timestamp: pd.Timestamp, interval_id: str) -> None: ...

    def mark_delivery_completed(self, timestamp: pd.Timestamp, interval_id: str) -> None: ...


@dataclass
class PreDeliveryDecision:
    """Market/network decision produced from a provisional first action."""

    interval_rows: pd.DataFrame
    network_rows: pd.DataFrame
    commitment_payload: Mapping[str, object]
    runtime_ms: float


class PreDeliveryDecisionController(Protocol):
    """Causal market/network stage executed before physical EV delivery."""

    def decide_before_delivery(
        self,
        timestamp: pd.Timestamp,
        interval_rows: pd.DataFrame,
    ) -> PreDeliveryDecision: ...

    def record_plan_anchor(self, timestamp: pd.Timestamp, interval_id: str) -> None: ...


class PostDeliveryDecisionConsumer(Protocol):
    """Meter/settlement stage consuming the already committed decision."""

    def consume_committed_decision(
        self,
        timestamp: pd.Timestamp,
        interval_rows: pd.DataFrame,
        network_rows: pd.DataFrame,
        interval_id: str,
    ) -> None: ...

    def settlement_frame(self) -> pd.DataFrame: ...


def _prices(timeline: pd.DatetimeIndex) -> np.ndarray:
    hours = timeline.hour
    return np.where((hours >= 16) & (hours < 21), 0.28, np.where((hours >= 8) & (hours < 16), 0.18, 0.12))


def _known_connected_uncontrolled_forecast(
    sessions: list[EVSession],
    origin: pd.Timestamp,
    horizon_slots: int,
    microgrids: list[str],
    slot_minutes: int,
) -> np.ndarray:
    """Return future aggregate demand attributable to currently known EVs.

    The aggregate EV forecaster is trained on earliest-charge profiles. This
    causal projection removes that known component before the residual forecast
    is used as a proxy for not-yet-connected EVs. Future session objects are
    never passed to this function.
    """
    dt = slot_minutes / 60.0
    state = [session.copy() for session in sessions]
    index = {microgrid: row for row, microgrid in enumerate(microgrids)}
    output = np.zeros((len(microgrids), horizon_slots), dtype=float)
    # Execute the known earliest-charge action at the origin before forming the
    # first strictly-future (origin + one slot) aggregate forecast.
    for step in range(horizon_slots + 1):
        timestamp = pd.Timestamp(origin) + pd.Timedelta(minutes=step * slot_minutes)
        for session in state:
            if not session.is_connected(timestamp):
                continue
            delivered = session.deliver(
                min(float(session.remaining_energy_kwh), session.max_charging_kw * dt),
                dt,
            )
            if step > 0:
                output[index[session.microgrid_id], step - 1] += delivered / dt
    return output


def _align_strict_future_forecasts(
    raw_pv_kw: np.ndarray,
    raw_ev_kw: np.ndarray,
    current_pv_kw: np.ndarray,
    known_connected_ev_kw: np.ndarray,
    *,
    ev_semantics: str = AGGREGATE_EARLIEST_CHARGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Align strict-future forecasts with an LP whose first slot starts now."""
    if raw_pv_kw.shape != raw_ev_kw.shape or known_connected_ev_kw.shape != raw_ev_kw.shape:
        raise ValueError("Forecast matrices must have identical shapes")
    microgrids, horizon = raw_pv_kw.shape
    if current_pv_kw.shape != (microgrids,):
        raise ValueError("Current PV measurement vector has an invalid shape")
    pv = np.zeros_like(raw_pv_kw, dtype=float)
    ev = np.zeros_like(raw_ev_kw, dtype=float)
    # Current PV is measured state, not a forecast. The EV state of connected
    # sessions is represented explicitly by charge variables, so its aggregate
    # proxy is zero in the first slot.
    pv[:, 0] = np.clip(current_pv_kw, 0.0, None)
    if horizon > 1:
        pv[:, 1:] = np.clip(raw_pv_kw[:, : horizon - 1], 0.0, None)
        if ev_semantics == AGGREGATE_EARLIEST_CHARGE:
            unknown_future = np.clip(raw_ev_kw - known_connected_ev_kw, 0.0, None)
        elif ev_semantics == EXACT_FUTURE_ARRIVALS_ONLY:
            # The oracle provider has already selected only sessions whose
            # identities are unrevealed at the origin. Subtracting a projection
            # of currently controlled EVs would corrupt that exact residual.
            unknown_future = np.clip(raw_ev_kw, 0.0, None)
        else:
            raise ValueError(f"unsupported EV forecast semantics {ev_semantics!r}")
        ev[:, 1:] = unknown_future[:, : horizon - 1]
    return pv, ev


def simulate_receding_horizon(
    case: str,
    sessions: list[EVSession],
    timeline: pd.DatetimeIndex,
    microgrids: list[str],
    actual_pv_kw: pd.DataFrame,
    forecasts: ForecastProvider | None,
    slot_minutes: int,
    horizon_slots: int,
    scheduler_config: dict[str, float],
    state_boundary: CurrentStateBoundary | None = None,
    pre_delivery_controller: PreDeliveryDecisionController | None = None,
    post_delivery_consumer: PostDeliveryDecisionConsumer | None = None,
    risk_forecasts: ForecastDistributionProvider | None = None,
    scenario_trace: list[tuple[pd.Timestamp, JointForecastScenarios, JointForecastScenarios]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run a closed-loop simulation; only each solve's first action is executed."""
    is_digital_testbed = case in {
        "C7_FULL_DIGITAL_TESTBED",
        "C12_RISK_DIGITAL_TESTBED",
    }
    if is_digital_testbed and (
        state_boundary is None
        or pre_delivery_controller is None
        or post_delivery_consumer is None
    ):
        raise ValueError(
            "digital-testbed cases require gateway state, a pre-delivery market/network "
            "controller, and a post-delivery meter/settlement consumer"
        )
    if pre_delivery_controller is not None and state_boundary is None:
        raise ValueError("a pre-delivery controller requires a current-state boundary")
    if post_delivery_consumer is not None and pre_delivery_controller is None:
        raise ValueError("a post-delivery consumer requires a pre-delivery controller")
    if forecasts is not None and risk_forecasts is not None:
        raise ValueError("point and distribution forecast providers are mutually exclusive")
    state = [session.copy() for session in sessions]
    dt = slot_minutes / 60.0
    optimizer_state_provenance = optimizer_state_metadata()
    pv = actual_pv_kw.copy()
    pv["timestamp"] = pd.to_datetime(pv["timestamp"])
    pv = pv.set_index("timestamp").reindex(timeline).fillna(0.0)
    prices = pd.Series(_prices(timeline), index=timeline)
    interval_rows: list[dict[str, object]] = []
    session_rows: list[dict[str, object]] = []
    runtime_rows: list[dict[str, object]] = []
    previous_first_action_kwh: dict[str, float] = {}
    for position, timestamp in enumerate(timeline):
        loop_start = perf_counter()
        physical_active = [session for session in state if session.is_connected(timestamp)]
        current_pv_state = {
            microgrid: max(0.0, float(pv.loc[timestamp, microgrid]))
            for microgrid in microgrids
        }
        if state_boundary is None:
            active = physical_active
        else:
            # The emulator/orchestrator receives only the devices visible now;
            # the scheduler state is reconstructed exclusively from messages
            # accepted by the configured gateway transport.
            active, current_pv_state = state_boundary.read_current_state(
                timestamp,
                tuple(session.copy() for session in physical_active),
                current_pv_state,
                tuple(microgrids),
            )
            physical_ids = {session.session_id for session in physical_active}
            observed_ids = {session.session_id for session in active}
            if physical_ids != observed_ids or len(active) != len(observed_ids):
                raise RuntimeError("gateway current-state session set does not match revealed devices")
            if set(current_pv_state) != set(microgrids):
                raise RuntimeError("gateway current-state PV set is incomplete")
        # Every case solves from the same transport-representable numerical
        # state. Physical session objects remain separate and retain exact
        # delivery/accounting values.
        active, current_pv_state = gateway_representable_optimizer_state(
            active,
            current_pv_state,
            microgrids,
        )
        pre_action_remaining = {
            session.session_id: float(session.remaining_energy_kwh) for session in active
        }
        urgency_by_mg = {
            mg: max(
                (
                    urgency_score(session, timestamp, slot_minutes)
                    for session in active
                    if session.microgrid_id == mg
                ),
                default=0.0,
            )
            for mg in microgrids
        }
        remaining_by_mg = {
            mg: sum(
                pre_action_remaining[session.session_id]
                for session in active
                if session.microgrid_id == mg
            )
            for mg in microgrids
        }
        horizon_times = pd.date_range(
            timestamp, periods=horizon_slots, freq=f"{slot_minutes}min"
        )
        committed_pv_future = np.zeros(
            (len(microgrids), horizon_slots), dtype=float
        )
        committed_ev_future = np.zeros(
            (len(microgrids), horizon_slots), dtype=float
        )
        active_provider = risk_forecasts if risk_forecasts is not None else forecasts
        provider_label = active_provider.label if active_provider is not None else "none"
        aligned_scenarios: JointForecastScenarios | None = None
        if active_provider is None:
            actions = (
                uncontrolled_first_action(active, timestamp, slot_minutes)
                if case == "C0_GRID_UNCONTROLLED"
                else reactive_urgency_first_action(active, timestamp, slot_minutes)
            )
            solution = None
        elif active or pre_delivery_controller is not None:
            if risk_forecasts is not None:
                raw_pv_future = np.asarray(
                    risk_forecasts.median_pv(timestamp, horizon_slots), dtype=float
                )
                raw_ev_future = np.asarray(
                    risk_forecasts.median_ev(timestamp, horizon_slots), dtype=float
                )
            else:
                raw_pv_future = np.asarray(
                    forecasts.pv(timestamp, horizon_slots), dtype=float
                )
                raw_ev_future = np.asarray(
                    forecasts.ev(timestamp, horizon_slots), dtype=float
                )
            expected_shape = (len(microgrids), horizon_slots)
            if raw_pv_future.shape != expected_shape or raw_ev_future.shape != expected_shape:
                raise ValueError("Forecast provider returned an invalid matrix shape")
            if not np.isfinite(raw_pv_future).all() or not np.isfinite(raw_ev_future).all():
                raise ValueError("Forecast provider returned non-finite values")
            semantics = active_provider.ev_semantics
            if semantics == EXACT_FUTURE_ARRIVALS_ONLY:
                known_ev_future = np.zeros_like(raw_ev_future)
            else:
                known_ev_future = _known_connected_uncontrolled_forecast(
                    active, timestamp, horizon_slots, microgrids, slot_minutes
                )
            current_pv = np.array(
                [current_pv_state[mg] for mg in microgrids], dtype=float
            )
            pv_future, ev_future = _align_strict_future_forecasts(
                raw_pv_future,
                raw_ev_future,
                current_pv,
                known_ev_future,
                ev_semantics=semantics,
            )
            committed_pv_future = pv_future.copy()
            committed_ev_future = ev_future.copy()
            if risk_forecasts is not None:
                raw_scenarios = risk_forecasts.scenarios(timestamp, horizon_slots)
                if raw_scenarios.pv_kw.shape[1:] != expected_shape:
                    raise ValueError("risk forecast provider returned an invalid scenario shape")
                aligned_pv = np.empty_like(raw_scenarios.pv_kw, dtype=float)
                aligned_ev = np.empty_like(raw_scenarios.ev_kw, dtype=float)
                for scenario_index in range(raw_scenarios.pv_kw.shape[0]):
                    aligned_pv[scenario_index], aligned_ev[scenario_index] = (
                        _align_strict_future_forecasts(
                            raw_scenarios.pv_kw[scenario_index],
                            raw_scenarios.ev_kw[scenario_index],
                            current_pv,
                            known_ev_future,
                            ev_semantics=semantics,
                        )
                    )
                aligned_metadata = dict(raw_scenarios.metadata)
                aligned_metadata.update(
                    {
                        "schema_version": "objective3.aligned-joint-scenarios.v1",
                        "parent_raw_scenario_sha256": raw_scenarios.scenario_hash,
                        "alignment_method": "strict_future_plus_measured_current_state_v1",
                        "optimizer_input_hash_scope": (
                            "aligned_pv_ev_scenario_arrays_probabilities_and_metadata"
                        ),
                        "current_pv_kw": np.round(current_pv, 12).tolist(),
                        "known_connected_ev_kw": np.round(
                            known_ev_future,
                            12,
                        ).tolist(),
                        "ev_semantics": semantics,
                    }
                )
                aligned_scenario_hash = scenario_content_hash(
                    aligned_pv,
                    aligned_ev,
                    raw_scenarios.probabilities,
                    aligned_metadata,
                )
                aligned_scenarios = JointForecastScenarios(
                    pv_kw=aligned_pv,
                    ev_kw=aligned_ev,
                    probabilities=raw_scenarios.probabilities.copy(),
                    scenario_hash=aligned_scenario_hash,
                    metadata=aligned_metadata,
                )
                if scenario_trace is not None:
                    scenario_trace.append((timestamp, raw_scenarios, aligned_scenarios))
            if active:
                price_vector = prices.reindex(horizon_times).fillna(prices.iloc[-1]).to_numpy(float)
                if risk_forecasts is not None:
                    solution = solve_scenario_cvar_lp(
                        RiskHorizonInputs(
                            origin=timestamp,
                            slot_minutes=slot_minutes,
                            horizon_slots=horizon_slots,
                            microgrids=microgrids,
                            active_sessions=active,
                            pv_scenarios_kw=aligned_scenarios.pv_kw,
                            future_ev_scenarios_kw=aligned_scenarios.ev_kw,
                            scenario_probabilities=aligned_scenarios.probabilities,
                            price_per_kwh=price_vector,
                            grid_limit_kw=float(scheduler_config["grid_limit_kw_per_mg"]),
                            exchange_limit_kw=float(scheduler_config["exchange_limit_kw_per_mg"]),
                            cvar_alpha=float(scheduler_config.get("cvar_alpha", 0.95)),
                            cvar_weight=float(scheduler_config.get("cvar_weight", 0.25)),
                            peak_penalty_per_kw=float(scheduler_config.get("peak_penalty_per_kw", 0.10)),
                            stability_penalty_per_kwh=float(scheduler_config.get("stability_penalty_per_kwh", 0.01)),
                            previous_first_action_kwh=previous_first_action_kwh,
                            terminal_margin_kwh=float(scheduler_config.get("terminal_margin_kwh", 0.0)),
                            unmet_penalty=float(scheduler_config["unmet_penalty_per_kwh"]),
                            curtailment_penalty=float(scheduler_config["curtailment_penalty_per_kwh"]),
                            network_use_penalty=float(scheduler_config.get("network_use_penalty_per_kwh", 0.01)),
                            future_ev_slack_penalty=float(scheduler_config["future_ev_slack_penalty_per_kwh"]),
                            solver_time_limit_seconds=float(scheduler_config["solver_time_limit_seconds"]),
                        )
                    )
                else:
                    solution = solve_horizon_lp(
                        HorizonInputs(
                            origin=timestamp,
                            slot_minutes=slot_minutes,
                            horizon_slots=horizon_slots,
                            microgrids=microgrids,
                            active_sessions=active,
                            pv_safe_kw=pv_future,
                            future_ev_kw=ev_future,
                            price_per_kwh=price_vector,
                            grid_limit_kw=float(scheduler_config["grid_limit_kw_per_mg"]),
                            exchange_limit_kw=float(scheduler_config["exchange_limit_kw_per_mg"]),
                            unmet_penalty=float(scheduler_config["unmet_penalty_per_kwh"]),
                            curtailment_penalty=float(scheduler_config["curtailment_penalty_per_kwh"]),
                            network_use_penalty=float(scheduler_config.get("network_use_penalty_per_kwh", 0.01)),
                            future_ev_slack_penalty=float(scheduler_config["future_ev_slack_penalty_per_kwh"]),
                            solver_time_limit_seconds=float(scheduler_config["solver_time_limit_seconds"]),
                        )
                    )
                if not solution.success:
                    remaining = {
                        session.session_id: float(session.remaining_energy_kwh)
                        for session in active
                    }
                    raise RuntimeError(
                        f"LP failed at {timestamp}: {solution.status}; "
                        f"active_remaining_kwh={remaining}"
                    )
                actions = solution.first_charge_kwh
            else:
                solution = None
                actions = {}
        else:
            solution = None
            actions = {}

        active_by_id = {session.session_id: session for session in active}
        physical_by_id = {
            session.session_id: session for session in physical_active
        }
        unknown_actions = set(actions).difference(active_by_id)
        if unknown_actions:
            raise RuntimeError(
                f"scheduler returned actions for unrevealed sessions: {sorted(unknown_actions)}"
            )
        planned_by_session: dict[str, float] = {}
        planned_charge_by_mg = {mg: 0.0 for mg in microgrids}
        for session_id, session in active_by_id.items():
            requested_action = float(actions.get(session_id, 0.0))
            if not np.isfinite(requested_action) or requested_action < -1e-10:
                raise RuntimeError("scheduler action must be finite and non-negative")
            # The scheduler action is based solely on the gateway state. The
            # physical actuator then applies its current charger/remaining-
            # energy saturation before market/network screening. That
            # deliverable command is known before mutation and is what the
            # controller commits; no future or outcome row is exposed.
            physical_session = physical_by_id[session_id]
            planned = _physical_deliverable_action(
                requested_action,
                session,
                physical_session,
                timestamp,
                slot_minutes,
            )
            planned_by_session[session_id] = planned
            planned_charge_by_mg[session.microgrid_id] += planned

        confidence_roles = {}
        if aligned_scenarios is not None:
            confidence_roles = confidence_roles_from_scenarios(
                aligned_scenarios.pv_kw,
                aligned_scenarios.ev_kw,
                aligned_scenarios.probabilities,
                microgrids=microgrids,
                slot_minutes=slot_minutes,
                planned_charge_kwh=planned_charge_by_mg,
                seller_quantile=float(scheduler_config.get("conservative_seller_quantile", 0.10)),
                buyer_quantile=float(scheduler_config.get("conservative_buyer_quantile", 0.90)),
                lookahead_steps=int(scheduler_config.get("role_lookahead_steps", min(4, horizon_slots))),
            )
        provisional_records: list[dict[str, object]] = []
        for mg in microgrids:
            demand = planned_charge_by_mg[mg]
            available = max(0.0, float(current_pv_state[mg])) * dt
            local = min(demand, available)
            provisional_records.append(
                {
                    "timestamp": timestamp,
                    "case": case,
                    "microgrid_id": mg,
                    "requested_active_kwh": remaining_by_mg[mg],
                    "buyer_urgency": urgency_by_mg[mg],
                    "scheduled_kwh": demand,
                    "pv_available_kwh": available,
                    "local_pv_used_kwh": local,
                    "pretrade_deficit_kwh": max(0.0, demand - local),
                    "pretrade_surplus_kwh": max(0.0, available - local),
                    "planned_buy_kwh": (
                        _canonical_nonnegative_solver_value(
                            solution.first_buy_kwh.get(mg, 0.0),
                            name="planned_buy_kwh",
                            case=case,
                            timestamp=timestamp,
                            microgrid_id=str(mg),
                        )
                        if solution
                        else 0.0
                    ),
                    "planned_sell_kwh": (
                        _canonical_nonnegative_solver_value(
                            solution.first_sell_kwh.get(mg, 0.0),
                            name="planned_sell_kwh",
                            case=case,
                            timestamp=timestamp,
                            microgrid_id=str(mg),
                        )
                        if solution
                        else 0.0
                    ),
                    "planned_grid_kwh": (
                        _canonical_nonnegative_solver_value(
                            solution.first_grid_kwh.get(mg, 0.0),
                            name="planned_grid_kwh",
                            case=case,
                            timestamp=timestamp,
                            microgrid_id=str(mg),
                        )
                        if solution
                        else max(0.0, demand - local)
                    ),
                    "planned_pv_used_kwh": (
                        _canonical_nonnegative_solver_value(
                            solution.first_pv_used_kwh.get(mg, 0.0),
                            name="planned_pv_used_kwh",
                            case=case,
                            timestamp=timestamp,
                            microgrid_id=str(mg),
                        )
                        if solution
                        else local
                    ),
                    "buy_probability": (
                        confidence_roles[mg].buy_probability if mg in confidence_roles else 0.0
                    ),
                    "sell_probability": (
                        confidence_roles[mg].sell_probability if mg in confidence_roles else 0.0
                    ),
                    "conservative_sell_kwh": (
                        confidence_roles[mg].conservative_sell_kwh
                        if mg in confidence_roles else max(0.0, available - local)
                    ),
                    "conservative_buy_kwh": (
                        confidence_roles[mg].conservative_buy_kwh
                        if mg in confidence_roles else max(0.0, demand - local)
                    ),
                    "forecast_uncertainty_width_kwh": (
                        confidence_roles[mg].uncertainty_width_kwh
                        if mg in confidence_roles else 0.0
                    ),
                    "role_confidence": (
                        confidence_roles[mg].role_confidence if mg in confidence_roles else 0.0
                    ),
                    "forecast_distribution_mode": (
                        str(aligned_scenarios.metadata.get("schema_version", "joint_residual_scenarios"))
                        if aligned_scenarios is not None
                        else "point_or_safe"
                    ),
                    "structured_ev_scenario_enabled": bool(
                        aligned_scenarios is not None
                        and aligned_scenarios.metadata.get("structured_ev_enabled", False)
                    ),
                    "structured_ev_scenario_sha256": (
                        str(aligned_scenarios.metadata.get("structured_ev_scenario_hash", ""))
                        if aligned_scenarios is not None
                        else ""
                    ),
                    "structured_ev_expected_kwh": (
                        float(aligned_scenarios.metadata.get("structured_ev_expected_kwh", 0.0))
                        if aligned_scenarios is not None
                        else 0.0
                    ),
                    "scenario_count": (
                        int(aligned_scenarios.pv_kw.shape[0]) if aligned_scenarios is not None else 0
                    ),
                    "joint_scenario_sha256": (
                        aligned_scenarios.scenario_hash if aligned_scenarios is not None else ""
                    ),
                    "parent_raw_scenario_sha256": (
                        str(
                            aligned_scenarios.metadata.get(
                                "parent_raw_scenario_sha256",
                                "",
                            )
                        )
                        if aligned_scenarios is not None
                        else ""
                    ),
                    "scenario_alignment_method": (
                        str(aligned_scenarios.metadata.get("alignment_method", ""))
                        if aligned_scenarios is not None
                        else ""
                    ),
                    "scenario_hash_scope": (
                        str(aligned_scenarios.metadata.get("optimizer_input_hash_scope", ""))
                        if aligned_scenarios is not None
                        else ""
                    ),
                    "cvar_alpha": float(scheduler_config.get("cvar_alpha", 0.0)) if aligned_scenarios is not None else 0.0,
                    "cvar_value": float(getattr(solution, "cvar_value", 0.0)) if solution else 0.0,
                    "expected_risk_cost": float(getattr(solution, "expected_objective", 0.0)) if solution else 0.0,
                    "predicted_peak_grid_kw": float(getattr(solution, "predicted_peak_kw", 0.0)) if solution else 0.0,
                    "terminal_margin_kwh": float(min(getattr(solution, "terminal_margin_kwh", {"_": 0.0}).values(), default=0.0)) if solution else 0.0,
                    "action_change_kwh": float(getattr(solution, "action_change_kwh", 0.0)) if solution else 0.0,
                    "grid_import_kwh": max(0.0, demand - local),
                    "pv_curtailment_kwh": max(0.0, available - local),
                    "optimizer_status": solution.status if solution else "baseline",
                    "optimizer_runtime_ms": solution.runtime_ms if solution else 0.0,
                    "forecast_mode": provider_label,
                    "ev_forecast_semantics": (
                        active_provider.ev_semantics if active_provider else "none"
                    ),
                    "state_source": (
                        "gateway_current_state"
                        if state_boundary is not None
                        else "direct_simulation_state"
                    ),
                    **optimizer_state_provenance,
                }
            )
        provisional = pd.DataFrame(provisional_records)
        selected_intervals = provisional
        selected_network = pd.DataFrame()
        market_network_runtime_ms = 0.0
        plan_interval_id: str | None = None
        if pre_delivery_controller is not None:
            decision = pre_delivery_controller.decide_before_delivery(
                timestamp, provisional.copy()
            )
            selected_intervals = decision.interval_rows.copy()
            selected_network = decision.network_rows.copy()
            market_network_runtime_ms = float(decision.runtime_ms)
            key_columns = ["timestamp", "case", "microgrid_id"]
            if (
                selected_intervals.empty
                or not set(key_columns + ["scheduled_kwh"]).issubset(
                    selected_intervals.columns
                )
                or selected_intervals["microgrid_id"].duplicated().any()
                or set(selected_intervals["microgrid_id"].astype(str))
                != set(microgrids)
            ):
                raise RuntimeError(
                    "pre-delivery decision must preserve one interval row per microgrid"
                )
            scheduled = provisional[key_columns + ["scheduled_kwh"]].merge(
                selected_intervals[key_columns + ["scheduled_kwh"]],
                on=key_columns,
                how="outer",
                suffixes=("_scheduler", "_decision"),
                validate="one_to_one",
                indicator=True,
            )
            scheduled_error = (
                pd.to_numeric(scheduled["scheduled_kwh_scheduler"], errors="coerce")
                - pd.to_numeric(scheduled["scheduled_kwh_decision"], errors="coerce")
            ).abs()
            if (
                not scheduled["_merge"].eq("both").all()
                or scheduled_error.isna().any()
                or scheduled_error.gt(1e-9).any()
            ):
                raise RuntimeError(
                    "market/network decision changed the scheduler's first action"
                )
            if (
                selected_network.empty
                or "network_record_type" not in selected_network
                or selected_network["network_record_type"]
                .astype(str)
                .eq("interval_state")
                .sum()
                != 1
            ):
                raise RuntimeError(
                    "C7 pre-delivery decision requires one full-state AC network record"
                )
            if not isinstance(decision.commitment_payload, Mapping):
                raise RuntimeError("pre-delivery decision lacks a canonical commitment payload")
            # PlanAnchor submission completes before the first mutable delivery
            # operation. The payload contains the exact market/network decision
            # that the meter/settlement consumer will receive below.
            anchor = state_boundary.commit_plan(
                timestamp,
                tuple(session.copy() for session in active),
                current_pv_state,
                committed_pv_future,
                committed_ev_future,
                planned_by_session,
                provider_label if active_provider is not None else "no_forecast",
                decision.commitment_payload,
            )
            plan_interval_id = str(getattr(anchor, "interval_id", ""))
            if not plan_interval_id:
                raise RuntimeError("pre-delivery PlanAnchor lacks an interval identifier")
            for frame in (selected_intervals, selected_network):
                frame["plan_interval_id"] = plan_interval_id
                frame["pre_delivery_decision_committed"] = True
                frame["causal_execution_order"] = (
                    "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
                )
            pre_delivery_controller.record_plan_anchor(timestamp, plan_interval_id)
            state_boundary.mark_delivery_started(timestamp, plan_interval_id)

        delivered_by_mg = {mg: 0.0 for mg in microgrids}
        for session in physical_active:
            planned = planned_by_session.get(session.session_id, 0.0)
            delivered = session.deliver(planned, dt)
            if abs(delivered - planned) > 1e-9:
                raise RuntimeError(
                    "physical delivery differs from the committed first action"
                )
            delivered_by_mg[session.microgrid_id] += delivered
            session_rows.append(
                {
                    "timestamp": timestamp,
                    "case": case,
                    "session_id": session.session_id,
                    "microgrid_id": session.microgrid_id,
                    "charge_kwh": delivered,
                    "remaining_kwh": float(session.remaining_energy_kwh),
                    "max_slot_kwh": session.max_charging_kw * dt,
                    "plan_interval_id": plan_interval_id,
                }
            )
        committed_schedule = selected_intervals.set_index("microgrid_id")[
            "scheduled_kwh"
        ]
        for mg in microgrids:
            if abs(float(committed_schedule.loc[mg]) - delivered_by_mg[mg]) > 1e-9:
                raise RuntimeError(
                    "aggregate physical delivery differs from the committed schedule"
                )
        if plan_interval_id is not None:
            state_boundary.mark_delivery_completed(timestamp, plan_interval_id)
            post_delivery_consumer.consume_committed_decision(
                timestamp,
                selected_intervals.copy(),
                selected_network.copy(),
                plan_interval_id,
            )
        previous_first_action_kwh = {
            session_id: float(value) for session_id, value in planned_by_session.items()
        }
        interval_rows.extend(selected_intervals.to_dict("records"))
        runtime_rows.append(
            {
                "timestamp": timestamp,
                "case": case,
                "optimizer_runtime_ms": solution.runtime_ms if solution else 0.0,
                "market_network_runtime_ms": market_network_runtime_ms,
                "full_loop_runtime_ms": (perf_counter() - loop_start) * 1000.0,
                "state_source": (
                    "gateway_current_state"
                    if state_boundary is not None
                    else "direct_simulation_state"
                ),
                "plan_interval_id": plan_interval_id,
                # These row-level facts are emitted only after the selected
                # first action has been checked against physical delivery.
                # Market and AC-screen facts are attached by run_matched_cases,
                # which owns those stages and can join their evidence by the
                # same case/timestamp key.
                "decision_path_schema_version": DECISION_PATH_SCHEMA_VERSION,
                "decision_path_order": DECISION_PATH_ORDER,
                "decision_path_applicable": bool(
                    active_provider is not None
                    and active_provider.ev_semantics == AGGREGATE_EARLIEST_CHARGE
                    and solution is not None
                    and solution.success
                ),
                "state_stage_completed": True,
                "causal_forecast_stage_completed": bool(
                    active_provider is not None
                    and active_provider.ev_semantics == AGGREGATE_EARLIEST_CHARGE
                    and solution is not None
                ),
                "optimizer_stage_completed": bool(
                    solution is not None and solution.success
                ),
                "market_stage_completed": False,
                "ac_screen_stage_completed": False,
                "execution_stage_completed": bool(
                    active_provider is not None
                    and active_provider.ev_semantics == AGGREGATE_EARLIEST_CHARGE
                    and solution is not None
                    and solution.success
                ),
                "decision_path_complete": False,
                "control_interval_minutes": int(slot_minutes),
                "runtime_data_classification": RUNTIME_DATA_CLASSIFICATION,
                "runtime_measurement_method": RUNTIME_MEASUREMENT_METHOD,
                "forecast_distribution_mode": (
                    str(aligned_scenarios.metadata.get("schema_version", "joint_residual_scenarios"))
                    if aligned_scenarios is not None
                    else "point_or_safe"
                ),
                "structured_ev_scenario_enabled": bool(
                    aligned_scenarios is not None
                    and aligned_scenarios.metadata.get("structured_ev_enabled", False)
                ),
                "structured_ev_scenario_sha256": (
                    str(aligned_scenarios.metadata.get("structured_ev_scenario_hash", ""))
                    if aligned_scenarios is not None
                    else ""
                ),
                "structured_ev_expected_kwh": (
                    float(aligned_scenarios.metadata.get("structured_ev_expected_kwh", 0.0))
                    if aligned_scenarios is not None
                    else 0.0
                ),
                "scenario_count": int(aligned_scenarios.pv_kw.shape[0]) if aligned_scenarios is not None else 0,
                "joint_scenario_sha256": aligned_scenarios.scenario_hash if aligned_scenarios is not None else "",
                "parent_raw_scenario_sha256": (
                    str(aligned_scenarios.metadata.get("parent_raw_scenario_sha256", ""))
                    if aligned_scenarios is not None
                    else ""
                ),
                "scenario_alignment_method": (
                    str(aligned_scenarios.metadata.get("alignment_method", ""))
                    if aligned_scenarios is not None
                    else ""
                ),
                "scenario_hash_scope": (
                    str(aligned_scenarios.metadata.get("optimizer_input_hash_scope", ""))
                    if aligned_scenarios is not None
                    else ""
                ),
                "cvar_value": float(getattr(solution, "cvar_value", 0.0)) if solution else 0.0,
                "predicted_peak_grid_kw": float(getattr(solution, "predicted_peak_kw", 0.0)) if solution else 0.0,
                "action_change_kwh": float(getattr(solution, "action_change_kwh", 0.0)) if solution else 0.0,
                **optimizer_state_provenance,
            }
        )
    for session in state:
        if session.departure > timeline[-1] + pd.Timedelta(minutes=slot_minutes):
            raise AssertionError(f"Simulation ended before session {session.session_id} departure")
    session_summary = pd.DataFrame(
        [
            {
                "case": case,
                "session_id": session.session_id,
                "microgrid_id": session.microgrid_id,
                "arrival": session.arrival,
                "departure": session.departure,
                "requested_energy_kwh": session.requested_energy_kwh,
                "served_energy_kwh": session.served_energy_kwh,
                "unmet_energy_kwh": float(session.remaining_energy_kwh),
                "deadline_complete": float(session.remaining_energy_kwh) <= float(scheduler_config["deadline_tolerance_kwh"]),
                **optimizer_state_provenance,
            }
            for session in state
        ]
    )
    error = np.abs(
        session_summary["requested_energy_kwh"]
        - session_summary["served_energy_kwh"]
        - session_summary["unmet_energy_kwh"]
    ).max()
    if error > 1e-8:
        raise AssertionError(f"Session energy identity failed: {error}")
    return pd.DataFrame(interval_rows), session_summary, pd.DataFrame(runtime_rows)
