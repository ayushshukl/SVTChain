import unittest

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.scheduling.receding_horizon import (
    _align_strict_future_forecasts,
    _known_connected_uncontrolled_forecast,
)
from objective3.scheduling.state import EVSession


class FutureEVHiddenTest(unittest.TestCase):
    def test_not_connected_before_arrival(self):
        session = EVSession("future", "MG1", pd.Timestamp("2020-01-01 01:00"), pd.Timestamp("2020-01-01 02:00"), 2, 2, 3.3, "UTC", "x")
        self.assertFalse(session.is_connected(pd.Timestamp("2020-01-01 00:45")))
        self.assertTrue(session.is_connected(pd.Timestamp("2020-01-01 01:00")))

    def test_connected_ev_component_is_removed_from_aggregate_future_proxy(self):
        origin = pd.Timestamp("2020-01-01 00:00")
        session = EVSession(
            "known", "MG1", origin, origin + pd.Timedelta(hours=1),
            3.0, 3.0, 4.0, "UTC", "x",
        )
        known = _known_connected_uncontrolled_forecast([session], origin, 4, ["MG1"], 15)
        raw_ev = known.copy()
        raw_pv = np.ones((1, 4))
        _, aligned_ev = _align_strict_future_forecasts(raw_pv, raw_ev, np.array([2.0]), known)
        np.testing.assert_allclose(aligned_ev, 0.0)

    def test_current_measured_pv_and_strict_future_forecast_are_aligned(self):
        pv, ev = _align_strict_future_forecasts(
            np.array([[11.0, 12.0, 13.0]]),
            np.array([[4.0, 5.0, 6.0]]),
            np.array([7.0]),
            np.zeros((1, 3)),
        )
        np.testing.assert_allclose(pv, [[7.0, 11.0, 12.0]])
        np.testing.assert_allclose(ev, [[0.0, 4.0, 5.0]])


if __name__ == "__main__":
    unittest.main()
