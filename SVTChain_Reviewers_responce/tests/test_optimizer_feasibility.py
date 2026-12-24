import unittest

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.scheduling.optimizer import HorizonInputs, solve_horizon_lp
from objective3.scheduling.receding_horizon import ForecastProvider, simulate_receding_horizon
from objective3.scheduling.state import EVSession


class OptimizerFeasibilityTest(unittest.TestCase):
    def test_lp_serves_deadline_trajectory(self):
        session = EVSession("s1", "MG1", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01 01:00"), 2.0, 2.0, 4.0, "UTC", "x")
        result = solve_horizon_lp(HorizonInputs(
            origin=pd.Timestamp("2020-01-01"), slot_minutes=15, horizon_slots=4,
            microgrids=["MG1"], active_sessions=[session], pv_safe_kw=np.ones((1, 4)) * 2,
            future_ev_kw=np.zeros((1, 4)), price_per_kwh=np.ones(4) * 0.2,
            grid_limit_kw=30, exchange_limit_kw=20,
        ))
        self.assertTrue(result.success, result.status)
        self.assertAlmostEqual(result.deadline_slack_kwh["s1"], 0.0, places=8)
        self.assertLessEqual(result.first_charge_kwh["s1"], 1.0 + 1e-9)

    def test_ev_forecast_can_causally_change_the_first_action(self):
        origin = pd.Timestamp("2020-01-01")
        session = EVSession(
            "s1", "MG1", origin, origin + pd.Timedelta(minutes=45),
            1.0, 1.0, 4.0, "UTC", "x",
        )
        common = dict(
            origin=origin,
            slot_minutes=15,
            horizon_slots=4,
            microgrids=["MG1"],
            active_sessions=[session],
            pv_safe_kw=np.zeros((1, 4)),
            price_per_kwh=np.array([0.4, 0.1, 0.1, 0.1]),
            grid_limit_kw=4.0,
            exchange_limit_kw=0.0,
        )
        pv_only = solve_horizon_lp(HorizonInputs(**common, future_ev_kw=np.zeros((1, 4))))
        joint = solve_horizon_lp(
            HorizonInputs(**common, future_ev_kw=np.array([[0.0, 2.0, 4.0, 0.0]]))
        )
        self.assertTrue(pv_only.success and joint.success)
        self.assertNotAlmostEqual(
            pv_only.first_charge_kwh["s1"], joint.first_charge_kwh["s1"], places=8
        )

    def test_inactive_or_future_session_cannot_enter_the_lp(self):
        origin = pd.Timestamp("2020-01-01")
        future = EVSession(
            "future", "MG1", origin + pd.Timedelta(minutes=15),
            origin + pd.Timedelta(hours=1), 1.0, 1.0, 4.0, "UTC", "x",
        )
        with self.assertRaisesRegex(ValueError, "connected at the origin"):
            solve_horizon_lp(
                HorizonInputs(
                    origin, 15, 4, ["MG1"], [future], np.zeros((1, 4)),
                    np.zeros((1, 4)), np.ones(4) * 0.2, 30, 20,
                )
            )

    def test_joint_forecast_changes_closed_loop_first_action(self):
        timeline = pd.date_range("2020-01-01 20:45", periods=3, freq="15min")
        session = EVSession(
            "s", "MG1", timeline[0], timeline[-1] + pd.Timedelta(minutes=15),
            1.0, 1.0, 4.0, "UTC", "x",
        )
        pv = pd.DataFrame({"timestamp": timeline, "MG1": np.zeros(len(timeline))})
        zero = lambda _timestamp, horizon: np.zeros((1, horizon))
        pv_only = ForecastProvider(zero, zero, "pv_only")
        joint = ForecastProvider(
            zero,
            lambda _timestamp, horizon: np.array([[2.0, 4.0, 0.0, 0.0]])[:, :horizon],
            "joint",
        )
        config = {
            "grid_limit_kw_per_mg": 4.0,
            "exchange_limit_kw_per_mg": 0.0,
            "unmet_penalty_per_kwh": 10000.0,
            "curtailment_penalty_per_kwh": 0.02,
            "future_ev_slack_penalty_per_kwh": 1.0,
            "solver_time_limit_seconds": 5.0,
            "deadline_tolerance_kwh": 1e-6,
        }
        c2, c2_sessions, _ = simulate_receding_horizon(
            "C2", [session], timeline, ["MG1"], pv, pv_only, 15, 4, config
        )
        c3, c3_sessions, _ = simulate_receding_horizon(
            "C3", [session], timeline, ["MG1"], pv, joint, 15, 4, config
        )
        self.assertNotAlmostEqual(c2.iloc[0]["scheduled_kwh"], c3.iloc[0]["scheduled_kwh"])
        self.assertAlmostEqual(c2_sessions.iloc[0]["served_energy_kwh"], 1.0)
        self.assertAlmostEqual(c3_sessions.iloc[0]["served_energy_kwh"], 1.0)


if __name__ == "__main__":
    unittest.main()
