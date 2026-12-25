import unittest

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.scheduling.receding_horizon import ForecastProvider, simulate_receding_horizon
from objective3.scheduling.state import EVSession


class EVDeadlineTest(unittest.TestCase):
    def test_session_finishes_by_departure(self):
        timeline = pd.date_range("2020-01-01", periods=4, freq="15min")
        session = EVSession("s", "MG1", timeline[0], timeline[-1] + pd.Timedelta(minutes=15), 2.0, 2.0, 4.0, "UTC", "x")
        pv = pd.DataFrame({"timestamp": timeline, "MG1": np.ones(4) * 2.0})
        provider = ForecastProvider(lambda _t, h: np.ones((1, h)) * 2, lambda _t, h: np.zeros((1, h)), "pv_only")
        cfg = {"grid_limit_kw_per_mg":30,"exchange_limit_kw_per_mg":20,"unmet_penalty_per_kwh":10000,"curtailment_penalty_per_kwh":.02,"future_ev_slack_penalty_per_kwh":1,"solver_time_limit_seconds":5,"deadline_tolerance_kwh":1e-6}
        _, summary, _ = simulate_receding_horizon("C2", [session], timeline, ["MG1"], pv, provider, 15, 4, cfg)
        self.assertAlmostEqual(summary.unmet_energy_kwh.sum(), 0.0, places=7)
        self.assertAlmostEqual(summary.served_energy_kwh.sum(), 2.0, places=7)
        self.assertEqual(pd.Timestamp(summary.iloc[0]["arrival"]), timeline[0])
        self.assertEqual(
            pd.Timestamp(summary.iloc[0]["departure"]),
            timeline[-1] + pd.Timedelta(minutes=15),
        )


if __name__ == "__main__":
    unittest.main()
