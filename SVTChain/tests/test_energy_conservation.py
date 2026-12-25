import unittest

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.scheduling.receding_horizon import simulate_receding_horizon
from objective3.scheduling.state import EVSession


class EnergyConservationTest(unittest.TestCase):
    def test_requested_equals_served_plus_unmet(self):
        timeline = pd.date_range("2020-01-01", periods=4, freq="15min")
        session = EVSession("s", "MG1", timeline[0], timeline[-1]+pd.Timedelta(minutes=15), 1, 1, 4, "UTC", "x")
        pv = pd.DataFrame({"timestamp":timeline,"MG1":np.zeros(4)})
        cfg={"deadline_tolerance_kwh":1e-6}
        _, summary, _=simulate_receding_horizon("C0",[session],timeline,["MG1"],pv,None,15,4,cfg)
        self.assertAlmostEqual(float(summary.requested_energy_kwh.sum()),float(summary.served_energy_kwh.sum()+summary.unmet_energy_kwh.sum()),places=9)


if __name__ == "__main__":
    unittest.main()

