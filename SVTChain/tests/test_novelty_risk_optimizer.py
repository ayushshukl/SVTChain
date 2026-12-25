from __future__ import annotations

import numpy as np
import pandas as pd

from objective3.scheduling.risk_optimizer import RiskHorizonInputs, solve_scenario_cvar_lp
from objective3.scheduling.state import EVSession


def _session() -> EVSession:
    origin = pd.Timestamp("2019-01-01T00:00:00", tz="America/Los_Angeles")
    return EVSession(
        "EV1", "MG1", origin - pd.Timedelta(minutes=15),
        origin + pd.Timedelta(hours=2), 2.0, 2.0, 7.2,
        "America/Los_Angeles", "fixture.csv",
    )


def test_scenario_cvar_returns_implementable_first_action():
    origin = pd.Timestamp("2019-01-01T00:00:00", tz="America/Los_Angeles")
    inputs = RiskHorizonInputs(
        origin=origin,
        slot_minutes=15,
        horizon_slots=2,
        microgrids=["MG1"],
        active_sessions=[_session()],
        pv_scenarios_kw=np.array([[[2.0, 2.0]], [[2.0, 0.5]]]),
        future_ev_scenarios_kw=np.zeros((2, 1, 2)),
        scenario_probabilities=np.array([0.5, 0.5]),
        price_per_kwh=np.array([0.12, 0.12]),
        grid_limit_kw=30.0,
        exchange_limit_kw=20.0,
    )
    solution = solve_scenario_cvar_lp(inputs)
    assert solution.success
    assert 0.0 <= solution.first_charge_kwh["EV1"] <= 1.8 + 1e-9
    assert solution.cvar_value >= 0.0
    assert solution.terminal_margin_kwh["EV1"] >= -1e-6
