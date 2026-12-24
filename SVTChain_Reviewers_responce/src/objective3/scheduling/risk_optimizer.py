from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from .state import EVSession
from .terminal_feasibility import required_energy_inside_horizon


# HiGHS accepts primal/dual bound residuals up to this declared
# feasibility tolerance. Values within this tolerance are numerical
# solver residue, not physical negative energy.
SOLVER_FEASIBILITY_TOLERANCE_KWH = 1e-7


@dataclass
class RiskHorizonInputs:
    origin: pd.Timestamp
    slot_minutes: int
    horizon_slots: int
    microgrids: list[str]
    active_sessions: list[EVSession]
    pv_scenarios_kw: np.ndarray
    future_ev_scenarios_kw: np.ndarray
    scenario_probabilities: np.ndarray
    price_per_kwh: np.ndarray
    grid_limit_kw: float
    exchange_limit_kw: float
    cvar_alpha: float = 0.95
    cvar_weight: float = 0.25
    peak_penalty_per_kw: float = 0.10
    stability_penalty_per_kwh: float = 0.01
    previous_first_action_kwh: dict[str, float] = field(default_factory=dict)
    terminal_margin_kwh: float = 0.0
    unmet_penalty: float = 10000.0
    curtailment_penalty: float = 0.02
    network_use_penalty: float = 0.01
    future_ev_slack_penalty: float = 1.0
    solver_time_limit_seconds: float = 10.0


@dataclass
class RiskHorizonSolution:
    status: str
    success: bool
    objective: float
    expected_objective: float
    cvar_value: float
    predicted_peak_kw: float
    runtime_ms: float
    first_charge_kwh: dict[str, float]
    first_buy_kwh: dict[str, float]
    first_sell_kwh: dict[str, float]
    first_grid_kwh: dict[str, float]
    first_pv_used_kwh: dict[str, float]
    deadline_slack_kwh: dict[str, float]
    terminal_margin_kwh: dict[str, float]
    action_change_kwh: float
    raw_status_code: int
    scenario_costs: tuple[float, ...]


def _validate(inputs: RiskHorizonInputs) -> tuple[int, int, int, int, float]:
    M = len(inputs.microgrids)
    H = int(inputs.horizon_slots)
    J = len(inputs.active_sessions)
    pv = np.asarray(inputs.pv_scenarios_kw, dtype=float)
    ev = np.asarray(inputs.future_ev_scenarios_kw, dtype=float)
    if M == 0 or H <= 0 or inputs.slot_minutes <= 0:
        raise ValueError("microgrids, horizon_slots, and slot_minutes must be positive/non-empty")
    if len(set(inputs.microgrids)) != M:
        raise ValueError("microgrid identifiers must be unique")
    if pv.shape != ev.shape or pv.ndim != 3 or pv.shape[1:] != (M, H):
        raise ValueError("scenario arrays must have shape (scenario, microgrid, horizon)")
    S = pv.shape[0]
    probabilities = np.asarray(inputs.scenario_probabilities, dtype=float)
    if probabilities.shape != (S,) or not np.isfinite(probabilities).all():
        raise ValueError("scenario probabilities have an invalid shape or non-finite values")
    if (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1.0, atol=1e-12):
        raise ValueError("scenario probabilities must be non-negative and sum to one")
    if not np.isfinite(pv).all() or not np.isfinite(ev).all() or (pv < 0).any() or (ev < 0).any():
        raise ValueError("scenario forecasts must be finite and non-negative")
    if np.asarray(inputs.price_per_kwh).shape != (H,) or not np.isfinite(inputs.price_per_kwh).all():
        raise ValueError("price vector must be finite and match the horizon")
    if (np.asarray(inputs.price_per_kwh) < 0).any():
        raise ValueError("prices must be non-negative")
    if not 0.0 < float(inputs.cvar_alpha) < 1.0:
        raise ValueError("cvar_alpha must lie strictly between zero and one")
    for name in (
        "cvar_weight",
        "peak_penalty_per_kw",
        "stability_penalty_per_kwh",
        "terminal_margin_kwh",
        "unmet_penalty",
        "curtailment_penalty",
        "network_use_penalty",
        "future_ev_slack_penalty",
        "solver_time_limit_seconds",
    ):
        value = float(getattr(inputs, name))
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if inputs.grid_limit_kw < 0 or inputs.exchange_limit_kw < 0:
        raise ValueError("grid and exchange limits must be non-negative")
    session_ids = [session.session_id for session in inputs.active_sessions]
    if len(session_ids) != len(set(session_ids)):
        raise ValueError("active session identifiers must be unique")
    if any(session.microgrid_id not in inputs.microgrids for session in inputs.active_sessions):
        raise ValueError("active session references an unknown microgrid")
    if any(not session.is_connected(inputs.origin) for session in inputs.active_sessions):
        raise ValueError("active_sessions may contain only sessions connected at the origin")
    return S, M, H, J, inputs.slot_minutes / 60.0


def _canonicalize_solver_vector_to_bounds(
    vector: np.ndarray,
    bounds: list[tuple[float | None, float | None]],
    *,
    tolerance_kwh: float = SOLVER_FEASIBILITY_TOLERANCE_KWH,
) -> np.ndarray:
    """Canonicalize only solver residuals within declared bound tolerance.

    HiGHS may return a variable slightly below its mathematical lower
    bound or above its upper bound by an amount within its feasibility
    tolerance. Such values are projected onto the exact bound. Non-finite
    values and material violations remain hard failures.
    """

    tolerance = float(tolerance_kwh)

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(
            "solver feasibility tolerance must be finite and positive"
        )

    values = np.asarray(
        vector,
        dtype=float,
    ).copy()

    if values.shape != (len(bounds),):
        raise RuntimeError(
            "solver vector and bound dimensions differ: "
            f"vector_shape={values.shape}; bounds={len(bounds)}"
        )

    if not np.isfinite(values).all():
        bad = np.flatnonzero(
            ~np.isfinite(values)
        )
        raise RuntimeError(
            "solver returned non-finite values at indices "
            f"{bad[:20].tolist()}"
        )

    for index, (lower, upper) in enumerate(bounds):
        value = float(values[index])

        if lower is not None and value < float(lower):
            violation = float(lower) - value

            if violation > tolerance:
                raise RuntimeError(
                    "solver lower-bound violation is material: "
                    f"index={index}; value={value:.17g}; "
                    f"lower={float(lower):.17g}; "
                    f"violation={violation:.17g}; "
                    f"tolerance={tolerance:.17g}"
                )

            values[index] = float(lower)
            value = float(lower)

        if upper is not None and value > float(upper):
            violation = value - float(upper)

            if violation > tolerance:
                raise RuntimeError(
                    "solver upper-bound violation is material: "
                    f"index={index}; value={value:.17g}; "
                    f"upper={float(upper):.17g}; "
                    f"violation={violation:.17g}; "
                    f"tolerance={tolerance:.17g}"
                )

            values[index] = float(upper)

    return values


def solve_scenario_cvar_lp(inputs: RiskHorizonInputs) -> RiskHorizonSolution:
    """Solve a two-stage scenario-CVaR LP with first-slot nonanticipativity.

    All current-slot physical and market actions are identical across forecast
    scenarios. Future horizon decisions are scenario recourse variables. The
    returned action is therefore implementable at the forecast origin.
    """

    started = perf_counter()
    S, M, H, J, dt = _validate(inputs)
    pv_scenarios = np.asarray(inputs.pv_scenarios_kw, dtype=float)
    ev_scenarios = np.asarray(inputs.future_ev_scenarios_kw, dtype=float)
    probabilities = np.asarray(inputs.scenario_probabilities, dtype=float)
    prices = np.asarray(inputs.price_per_kwh, dtype=float)
    mg_index = {mg: index for index, mg in enumerate(inputs.microgrids)}

    # Scenario variable blocks: charge[S,J,H], six MG blocks[S,M,H], slack[S,J].
    starts: dict[str, int] = {}
    cursor = 0
    starts["x"] = cursor; cursor += S * J * H
    for name in ("grid", "pv", "buy", "sell", "curtail", "proxy"):
        starts[name] = cursor; cursor += S * M * H
    starts["slack"] = cursor; cursor += S * J
    starts["eta"] = cursor; cursor += 1
    starts["z"] = cursor; cursor += S
    starts["peak"] = cursor; cursor += 1
    starts["dev_plus"] = cursor; cursor += J
    starts["dev_minus"] = cursor; cursor += J
    n = cursor

    def xidx(s: int, j: int, k: int) -> int:
        return starts["x"] + (s * J + j) * H + k

    def midx(block: str, s: int, m: int, k: int) -> int:
        return starts[block] + (s * M + m) * H + k

    def slack_idx(s: int, j: int) -> int:
        return starts["slack"] + s * J + j

    c = np.zeros(n, dtype=float)
    bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * n
    scenario_cost_rows: list[np.ndarray] = [np.zeros(n, dtype=float) for _ in range(S)]

    for s in range(S):
        probability = probabilities[s]
        for j, session in enumerate(inputs.active_sessions):
            for k in range(H):
                time = pd.Timestamp(inputs.origin) + pd.Timedelta(
                    minutes=k * inputs.slot_minutes
                )
                cap = (
                    min(
                        float(session.remaining_energy_kwh),
                        float(session.max_charging_kw) * dt,
                    )
                    if time < session.departure
                    else 0.0
                )
                bounds[xidx(s, j, k)] = (0.0, max(0.0, cap))
            bounds[slack_idx(s, j)] = (0.0, float(session.remaining_energy_kwh))
            scenario_cost_rows[s][slack_idx(s, j)] = float(inputs.unmet_penalty)
            c[slack_idx(s, j)] += probability * float(inputs.unmet_penalty)
        for m in range(M):
            for k in range(H):
                bounds[midx("grid", s, m, k)] = (0.0, inputs.grid_limit_kw * dt)
                bounds[midx("pv", s, m, k)] = (0.0, pv_scenarios[s, m, k] * dt)
                bounds[midx("buy", s, m, k)] = (0.0, inputs.exchange_limit_kw * dt)
                bounds[midx("sell", s, m, k)] = (0.0, inputs.exchange_limit_kw * dt)
                bounds[midx("curtail", s, m, k)] = (0.0, pv_scenarios[s, m, k] * dt)
                proxy = ev_scenarios[s, m, k] * dt
                bounds[midx("proxy", s, m, k)] = (0.0, proxy)
                coefficients = {
                    "grid": float(prices[k]),
                    "buy": float(inputs.network_use_penalty) / 2.0,
                    "sell": float(inputs.network_use_penalty) / 2.0,
                    "curtail": float(inputs.curtailment_penalty),
                    "proxy": float(inputs.future_ev_slack_penalty),
                }
                for block, coefficient in coefficients.items():
                    index = midx(block, s, m, k)
                    scenario_cost_rows[s][index] = coefficient
                    c[index] += probability * coefficient

    # CVaR and peak/stability objective terms.
    bounds[starts["eta"]] = (0.0, None)
    c[starts["eta"]] = float(inputs.cvar_weight)
    tail_scale = float(inputs.cvar_weight) / (1.0 - float(inputs.cvar_alpha))
    for s in range(S):
        bounds[starts["z"] + s] = (0.0, None)
        c[starts["z"] + s] = tail_scale * probabilities[s]
    bounds[starts["peak"]] = (0.0, float(inputs.grid_limit_kw))
    c[starts["peak"]] = float(inputs.peak_penalty_per_kw)
    for j in range(J):
        c[starts["dev_plus"] + j] = float(inputs.stability_penalty_per_kwh)
        c[starts["dev_minus"] + j] = float(inputs.stability_penalty_per_kwh)

    # Constraint matrices are extremely sparse.  Building every row as a
    # dense length-n NumPy array causes hundreds of megabytes of transient
    # allocation for the full 30-scenario research profile.  Preallocate
    # sparse LIL matrices and convert to CSR only for HiGHS.
    eq_count = (
        S * (2 * M * H + H)
        + (S - 1) * (J + 6 * M)
        + J
    )
    ub_count = S * (M * H + 2 * J + 1)

    A_eq = lil_matrix(
        (eq_count, n),
        dtype=float,
    )
    b_eq = np.zeros(
        eq_count,
        dtype=float,
    )

    A_ub = lil_matrix(
        (ub_count, n),
        dtype=float,
    )
    b_ub = np.zeros(
        ub_count,
        dtype=float,
    )

    eq_row = 0
    ub_row = 0

    # --------------------------------------------------------
    # Scenario energy balance, PV accounting and peak limits.
    # --------------------------------------------------------
    for s in range(S):
        for m, mg in enumerate(inputs.microgrids):
            for k in range(H):

                # Microgrid energy balance.
                for j, session in enumerate(
                    inputs.active_sessions
                ):
                    if session.microgrid_id == mg:
                        A_eq[
                            eq_row,
                            xidx(s, j, k),
                        ] = 1.0

                A_eq[
                    eq_row,
                    midx("sell", s, m, k),
                ] = 1.0

                A_eq[
                    eq_row,
                    midx("grid", s, m, k),
                ] = -1.0

                A_eq[
                    eq_row,
                    midx("pv", s, m, k),
                ] = -1.0

                A_eq[
                    eq_row,
                    midx("buy", s, m, k),
                ] = -1.0

                A_eq[
                    eq_row,
                    midx("proxy", s, m, k),
                ] = -1.0

                b_eq[eq_row] = (
                    -ev_scenarios[s, m, k] * dt
                )

                eq_row += 1

                # PV use + curtailment = available PV.
                A_eq[
                    eq_row,
                    midx("pv", s, m, k),
                ] = 1.0

                A_eq[
                    eq_row,
                    midx("curtail", s, m, k),
                ] = 1.0

                b_eq[eq_row] = (
                    pv_scenarios[s, m, k] * dt
                )

                eq_row += 1

                # Scenario grid import <= common peak.
                A_ub[
                    ub_row,
                    midx("grid", s, m, k),
                ] = 1.0

                A_ub[
                    ub_row,
                    starts["peak"],
                ] = -dt

                b_ub[ub_row] = 0.0
                ub_row += 1

        # P2P market balance for each horizon step.
        for k in range(H):
            for m in range(M):
                A_eq[
                    eq_row,
                    midx("buy", s, m, k),
                ] = 1.0

                A_eq[
                    eq_row,
                    midx("sell", s, m, k),
                ] = -1.0

            b_eq[eq_row] = 0.0
            eq_row += 1

        # Session energy and terminal feasibility.
        for j, session in enumerate(
            inputs.active_sessions
        ):
            for k in range(H):
                A_ub[
                    ub_row,
                    xidx(s, j, k),
                ] = 1.0

            b_ub[ub_row] = float(
                session.remaining_energy_kwh
            )

            ub_row += 1

            required = required_energy_inside_horizon(
                session,
                inputs.origin,
                H,
                inputs.slot_minutes,
                terminal_margin_kwh=float(
                    inputs.terminal_margin_kwh
                ),
            )

            for k in range(H):
                A_ub[
                    ub_row,
                    xidx(s, j, k),
                ] = -1.0

            A_ub[
                ub_row,
                slack_idx(s, j),
            ] = -1.0

            b_ub[ub_row] = -required
            ub_row += 1

        # CVaR:
        # scenario_cost_s - eta - z_s <= 0.
        scenario_row = scenario_cost_rows[s]

        nonzero = np.flatnonzero(
            scenario_row
        )

        for index in nonzero:
            A_ub[
                ub_row,
                int(index),
            ] = float(
                scenario_row[index]
            )

        A_ub[
            ub_row,
            starts["eta"],
        ] = -1.0

        A_ub[
            ub_row,
            starts["z"] + s,
        ] = -1.0

        b_ub[ub_row] = 0.0
        ub_row += 1

    # --------------------------------------------------------
    # Exact first-stage nonanticipativity.
    # --------------------------------------------------------
    for s in range(1, S):

        for j in range(J):
            A_eq[
                eq_row,
                xidx(s, j, 0),
            ] = 1.0

            A_eq[
                eq_row,
                xidx(0, j, 0),
            ] = -1.0

            b_eq[eq_row] = 0.0
            eq_row += 1

        for block in (
            "grid",
            "pv",
            "buy",
            "sell",
            "curtail",
            "proxy",
        ):
            for m in range(M):
                A_eq[
                    eq_row,
                    midx(block, s, m, 0),
                ] = 1.0

                A_eq[
                    eq_row,
                    midx(block, 0, m, 0),
                ] = -1.0

                b_eq[eq_row] = 0.0
                eq_row += 1

    # --------------------------------------------------------
    # Absolute first-action stability.
    # --------------------------------------------------------
    for j, session in enumerate(
        inputs.active_sessions
    ):
        previous = max(
            0.0,
            float(
                inputs.previous_first_action_kwh.get(
                    session.session_id,
                    0.0,
                )
            ),
        )

        A_eq[
            eq_row,
            xidx(0, j, 0),
        ] = 1.0

        A_eq[
            eq_row,
            starts["dev_plus"] + j,
        ] = -1.0

        A_eq[
            eq_row,
            starts["dev_minus"] + j,
        ] = 1.0

        b_eq[eq_row] = previous
        eq_row += 1

    if eq_row != eq_count:
        raise AssertionError(
            "risk LP equality-row accounting failed: "
            f"{eq_row}/{eq_count}"
        )

    if ub_row != ub_count:
        raise AssertionError(
            "risk LP inequality-row accounting failed: "
            f"{ub_row}/{ub_count}"
        )

    # CSR is the efficient format expected by HiGHS.
    A_eq_csr = A_eq.tocsr()
    A_ub_csr = A_ub.tocsr()

    solve_kwargs = dict(
        c=c,
        A_ub=A_ub_csr,
        b_ub=b_ub,
        A_eq=A_eq_csr,
        b_eq=b_eq,
        bounds=bounds,
        options={
            "time_limit": float(
                inputs.solver_time_limit_seconds
            ),
            "primal_feasibility_tolerance": (
                SOLVER_FEASIBILITY_TOLERANCE_KWH
            ),
            "dual_feasibility_tolerance": (
                SOLVER_FEASIBILITY_TOLERANCE_KWH
            ),
        },
    )
    result = linprog(method="highs", **solve_kwargs)
    used_retry = False
    if not result.success:
        result = linprog(method="highs-ds", **solve_kwargs)
        used_retry = True
    runtime_ms = (perf_counter() - started) * 1000.0
    if not result.success:
        return RiskHorizonSolution(
            status=str(result.message),
            success=False,
            objective=float("nan"),
            expected_objective=float("nan"),
            cvar_value=float("nan"),
            predicted_peak_kw=float("nan"),
            runtime_ms=runtime_ms,
            first_charge_kwh={},
            first_buy_kwh={},
            first_sell_kwh={},
            first_grid_kwh={},
            first_pv_used_kwh={},
            deadline_slack_kwh={},
            terminal_margin_kwh={},
            action_change_kwh=float("nan"),
            raw_status_code=int(result.status),
            scenario_costs=(),
        )

    vector = _canonicalize_solver_vector_to_bounds(
        result.x,
        bounds,
        tolerance_kwh=SOLVER_FEASIBILITY_TOLERANCE_KWH,
    )
    scenario_costs = tuple(
        float(scenario_cost_rows[s] @ vector) for s in range(S)
    )
    expected_objective = float(np.dot(probabilities, np.asarray(scenario_costs)))
    eta = float(vector[starts["eta"]])
    cvar_value = eta + float(
        np.dot(
            probabilities,
            vector[starts["z"] : starts["z"] + S],
        )
        / (1.0 - float(inputs.cvar_alpha))
    )
    terminal_margins: dict[str, float] = {}
    deadline_slack: dict[str, float] = {}
    for j, session in enumerate(inputs.active_sessions):
        required = required_energy_inside_horizon(
            session,
            inputs.origin,
            H,
            inputs.slot_minutes,
            terminal_margin_kwh=float(inputs.terminal_margin_kwh),
        )
        scheduled_by_scenario = [
            sum(float(vector[xidx(s, j, k)]) for k in range(H))
            for s in range(S)
        ]
        terminal_margins[session.session_id] = min(scheduled_by_scenario) - required
        deadline_slack[session.session_id] = max(
            float(vector[slack_idx(s, j)]) for s in range(S)
        )
    action_change = sum(
        float(vector[starts["dev_plus"] + j] + vector[starts["dev_minus"] + j])
        for j in range(J)
    )
    return RiskHorizonSolution(
        status="optimal_highs_dual_simplex_retry" if used_retry else "optimal",
        success=True,
        objective=float(c @ vector),
        expected_objective=expected_objective,
        cvar_value=cvar_value,
        predicted_peak_kw=float(vector[starts["peak"]]),
        runtime_ms=runtime_ms,
        first_charge_kwh={
            session.session_id: float(vector[xidx(0, j, 0)])
            for j, session in enumerate(inputs.active_sessions)
        },
        first_buy_kwh={
            mg: float(vector[midx("buy", 0, m, 0)])
            for m, mg in enumerate(inputs.microgrids)
        },
        first_sell_kwh={
            mg: float(vector[midx("sell", 0, m, 0)])
            for m, mg in enumerate(inputs.microgrids)
        },
        first_grid_kwh={
            mg: float(vector[midx("grid", 0, m, 0)])
            for m, mg in enumerate(inputs.microgrids)
        },
        first_pv_used_kwh={
            mg: float(vector[midx("pv", 0, m, 0)])
            for m, mg in enumerate(inputs.microgrids)
        },
        deadline_slack_kwh=deadline_slack,
        terminal_margin_kwh=terminal_margins,
        action_change_kwh=action_change,
        raw_status_code=int(result.status),
        scenario_costs=scenario_costs,
    )
