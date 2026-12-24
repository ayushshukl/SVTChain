from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .state import EVSession
from .urgency import urgency_score


@dataclass
class HorizonInputs:
    origin: pd.Timestamp
    slot_minutes: int
    horizon_slots: int
    microgrids: list[str]
    active_sessions: list[EVSession]
    pv_safe_kw: np.ndarray
    future_ev_kw: np.ndarray
    price_per_kwh: np.ndarray
    grid_limit_kw: float
    exchange_limit_kw: float
    unmet_penalty: float = 10000.0
    curtailment_penalty: float = 0.02
    network_use_penalty: float = 0.01
    future_ev_slack_penalty: float = 1.0
    solver_time_limit_seconds: float = 5.0


@dataclass
class HorizonSolution:
    status: str
    success: bool
    objective: float
    runtime_ms: float
    first_charge_kwh: dict[str, float]
    first_buy_kwh: dict[str, float]
    first_sell_kwh: dict[str, float]
    first_grid_kwh: dict[str, float]
    first_pv_used_kwh: dict[str, float]
    deadline_slack_kwh: dict[str, float]
    raw_status_code: int


def solve_horizon_lp(inputs: HorizonInputs) -> HorizonSolution:
    """Solve a transparent multi-MG LP and return only the first implementable action."""
    started = perf_counter()
    M, H = len(inputs.microgrids), inputs.horizon_slots
    J = len(inputs.active_sessions)
    if M == 0 or H <= 0 or inputs.slot_minutes <= 0:
        raise ValueError("microgrids, horizon_slots, and slot_minutes must be positive/non-empty")
    if len(set(inputs.microgrids)) != M:
        raise ValueError("microgrid identifiers must be unique")
    if inputs.pv_safe_kw.shape != (M, H) or inputs.future_ev_kw.shape != (M, H):
        raise ValueError("PV and EV forecast arrays must have shape (microgrids, horizon_slots)")
    if len(inputs.price_per_kwh) != H:
        raise ValueError("Price vector length must equal horizon_slots")
    if not (
        np.isfinite(inputs.pv_safe_kw).all()
        and np.isfinite(inputs.future_ev_kw).all()
        and np.isfinite(inputs.price_per_kwh).all()
    ):
        raise ValueError("Forecast and price inputs must be finite")
    if (inputs.pv_safe_kw < 0).any() or (inputs.future_ev_kw < 0).any() or (inputs.price_per_kwh < 0).any():
        raise ValueError("Forecast and price inputs must be non-negative")
    if inputs.grid_limit_kw < 0 or inputs.exchange_limit_kw < 0:
        raise ValueError("Grid and exchange limits must be non-negative")
    session_ids = [session.session_id for session in inputs.active_sessions]
    if len(set(session_ids)) != len(session_ids):
        raise ValueError("active session identifiers must be unique")
    if any(session.microgrid_id not in inputs.microgrids for session in inputs.active_sessions):
        raise ValueError("Every active session must belong to a configured microgrid")
    if any(not session.is_connected(inputs.origin) for session in inputs.active_sessions):
        raise ValueError("active_sessions may contain only sessions connected at the origin")
    dt = inputs.slot_minutes / 60.0
    # Variable blocks: charge[J,H], grid[M,H], pv[M,H], buy[M,H], sell[M,H], curtail[M,H], proxy_slack[M,H], deadline_slack[J].
    size_x = J * H
    size_mh = M * H
    starts = {}
    cursor = 0
    starts["x"] = cursor; cursor += size_x
    for name in ("grid", "pv", "buy", "sell", "curtail", "proxy"):
        starts[name] = cursor; cursor += size_mh
    starts["slack"] = cursor; cursor += J
    n = cursor
    c = np.zeros(n)
    bounds: list[tuple[float, float | None]] = [(0.0, None)] * n
    mg_index = {mg: index for index, mg in enumerate(inputs.microgrids)}

    def xidx(j: int, k: int) -> int: return starts["x"] + j * H + k
    def midx(block: str, m: int, k: int) -> int: return starts[block] + m * H + k

    for j, session in enumerate(inputs.active_sessions):
        for k in range(H):
            time = pd.Timestamp(inputs.origin) + pd.Timedelta(minutes=k * inputs.slot_minutes)
            cap = min(session.max_charging_kw * dt, float(session.remaining_energy_kwh)) if time < session.departure else 0.0
            bounds[xidx(j, k)] = (0.0, max(0.0, cap))
            # Keep the primary LP numerically well-scaled: deadline feasibility
            # and the dominant slack penalty encode urgency. A tiny negative
            # reward next to a 10,000-unit penalty caused HiGHS status-15
            # ambiguity on otherwise feasible intervals in SciPy 1.16.
            c[xidx(j, k)] = 0.0
        bounds[starts["slack"] + j] = (0.0, float(session.remaining_energy_kwh))
        c[starts["slack"] + j] = inputs.unmet_penalty
    for m in range(M):
        for k in range(H):
            bounds[midx("grid", m, k)] = (0.0, inputs.grid_limit_kw * dt)
            bounds[midx("pv", m, k)] = (0.0, max(0.0, inputs.pv_safe_kw[m, k]) * dt)
            bounds[midx("buy", m, k)] = (0.0, inputs.exchange_limit_kw * dt)
            bounds[midx("sell", m, k)] = (0.0, inputs.exchange_limit_kw * dt)
            bounds[midx("curtail", m, k)] = (0.0, max(0.0, inputs.pv_safe_kw[m, k]) * dt)
            # future_ev_kw is the forecast requirement from sessions not yet
            # represented by an explicit connected-EV state. ``proxy`` is the
            # visible unmet portion of that aggregate requirement.
            proxy = inputs.future_ev_kw[m, k] * dt
            bounds[midx("proxy", m, k)] = (0.0, proxy)
            c[midx("grid", m, k)] = float(inputs.price_per_kwh[k])
            c[midx("buy", m, k)] = inputs.network_use_penalty / 2.0
            c[midx("sell", m, k)] = inputs.network_use_penalty / 2.0
            c[midx("curtail", m, k)] = inputs.curtailment_penalty
            c[midx("proxy", m, k)] = inputs.future_ev_slack_penalty

    A_eq: list[np.ndarray] = []
    b_eq: list[float] = []
    # MG energy balances and PV accounting.
    for m, mg in enumerate(inputs.microgrids):
        for k in range(H):
            balance = np.zeros(n)
            for j, session in enumerate(inputs.active_sessions):
                if session.microgrid_id == mg:
                    balance[xidx(j, k)] = 1.0
            balance[midx("sell", m, k)] = 1.0
            balance[midx("grid", m, k)] = -1.0
            balance[midx("pv", m, k)] = -1.0
            balance[midx("buy", m, k)] = -1.0
            balance[midx("proxy", m, k)] = -1.0
            A_eq.append(balance)
            b_eq.append(-inputs.future_ev_kw[m, k] * dt)
            pv_account = np.zeros(n)
            pv_account[midx("pv", m, k)] = 1.0
            pv_account[midx("curtail", m, k)] = 1.0
            A_eq.append(pv_account)
            b_eq.append(max(0.0, inputs.pv_safe_kw[m, k]) * dt)
    for k in range(H):
        market = np.zeros(n)
        for m in range(M):
            market[midx("buy", m, k)] = 1.0
            market[midx("sell", m, k)] = -1.0
        A_eq.append(market)
        b_eq.append(0.0)

    A_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for j, session in enumerate(inputs.active_sessions):
        # Never schedule more than remaining energy.
        upper = np.zeros(n)
        for k in range(H): upper[xidx(j, k)] = 1.0
        A_ub.append(upper); b_ub.append(float(session.remaining_energy_kwh))
        # Maintain a feasible minimum trajectory; slack is explicit and heavily penalized.
        horizon_end = pd.Timestamp(inputs.origin) + pd.Timedelta(minutes=H * inputs.slot_minutes)
        slots_after = max(0.0, (session.departure - horizon_end).total_seconds() / 3600.0)
        required = max(0.0, float(session.remaining_energy_kwh) - session.max_charging_kw * slots_after)
        lower = -upper
        lower[starts["slack"] + j] = -1.0
        A_ub.append(lower); b_ub.append(-required)

    options = {"time_limit": float(inputs.solver_time_limit_seconds)}
    solve_kwargs = dict(
        c=c,
        A_ub=np.asarray(A_ub) if A_ub else None,
        b_ub=np.asarray(b_ub) if b_ub else None,
        A_eq=np.asarray(A_eq),
        b_eq=np.asarray(b_eq),
        bounds=bounds,
        options=options,
    )
    result = linprog(
        method="highs",
        **solve_kwargs,
    )
    used_retry = False
    if not result.success:
        # HiGHS may exceptionally return model_status=Unknown with a merely
        # feasible primal point.  Do not execute that point; retry with the
        # explicit dual-simplex backend and accept only a certified optimum.
        result = linprog(method="highs-ds", **solve_kwargs)
        used_retry = True
    runtime_ms = (perf_counter() - started) * 1000.0
    if not result.success:
        return HorizonSolution(
            status=str(result.message), success=False, objective=float("nan"), runtime_ms=runtime_ms,
            first_charge_kwh={}, first_buy_kwh={}, first_sell_kwh={}, first_grid_kwh={},
            first_pv_used_kwh={}, deadline_slack_kwh={}, raw_status_code=int(result.status),
        )
    vector = result.x
    return HorizonSolution(
        status="optimal_highs_dual_simplex_retry" if used_retry else "optimal",
        success=True,
        objective=float(result.fun),
        runtime_ms=runtime_ms,
        first_charge_kwh={session.session_id: float(vector[xidx(j, 0)]) for j, session in enumerate(inputs.active_sessions)},
        first_buy_kwh={mg: float(vector[midx("buy", m, 0)]) for m, mg in enumerate(inputs.microgrids)},
        first_sell_kwh={mg: float(vector[midx("sell", m, 0)]) for m, mg in enumerate(inputs.microgrids)},
        first_grid_kwh={mg: float(vector[midx("grid", m, 0)]) for m, mg in enumerate(inputs.microgrids)},
        first_pv_used_kwh={mg: float(vector[midx("pv", m, 0)]) for m, mg in enumerate(inputs.microgrids)},
        deadline_slack_kwh={session.session_id: float(vector[starts["slack"] + j]) for j, session in enumerate(inputs.active_sessions)},
        raw_status_code=int(result.status),
    )
