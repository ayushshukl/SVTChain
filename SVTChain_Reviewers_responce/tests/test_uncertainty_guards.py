import unittest

import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.uncertainty.adaptive_guard import apply_fixed_reserve


class UncertaintyGuardTest(unittest.TestCase):
    def test_fixed_reserve_is_asymmetric_for_pv_and_ev(self):
        predictions = pd.DataFrame({"prediction": [1.0, 0.1], "horizon_step": [1, 1]})
        pv = apply_fixed_reserve(predictions, 0.2, "pv_overforecast")
        ev = apply_fixed_reserve(predictions, 0.2, "ev_underforecast")
        self.assertEqual(pv["safe_prediction"].tolist(), [0.8, 0.0])
        self.assertEqual(ev["safe_prediction"].tolist(), [1.2, 0.30000000000000004])

    def test_negative_fixed_reserve_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_fixed_reserve(pd.DataFrame({"prediction": [1.0]}), -1.0, "pv_overforecast")


if __name__ == "__main__":
    unittest.main()
