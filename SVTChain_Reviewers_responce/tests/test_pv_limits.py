import unittest

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.scheduling.optimizer import HorizonInputs, solve_horizon_lp
from objective3.scheduling.state import EVSession


class PVLimitTest(unittest.TestCase):
    def test_first_pv_use_does_not_exceed_safe_availability(self):
        session = EVSession("s", "MG1", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01 01:00"), 3, 3, 4, "UTC", "x")
        safe = np.ones((1, 4)) * 1.5
        result = solve_horizon_lp(HorizonInputs(pd.Timestamp("2020-01-01"), 15, 4, ["MG1"], [session], safe, np.zeros((1,4)), np.ones(4)*.2, 30, 20))
        self.assertLessEqual(result.first_pv_used_kwh["MG1"], 1.5 * 0.25 + 1e-9)


if __name__ == "__main__":
    unittest.main()

