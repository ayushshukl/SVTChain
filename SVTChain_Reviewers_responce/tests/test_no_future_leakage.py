import unittest

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.forecasting.features import causal_feature_frame, feature_columns


class NoFutureLeakageTest(unittest.TestCase):
    def test_future_mutation_does_not_change_earlier_origin_features(self):
        times = pd.date_range("2020-01-01", periods=300, freq="15min")
        base = pd.DataFrame({"timestamp": times, "value": np.arange(300, dtype=float)})
        changed = base.copy()
        cutoff = 180
        changed.loc[cutoff + 1 :, "value"] = 999999.0
        a = causal_feature_frame(base, "value", 4, 15)
        b = causal_feature_frame(changed, "value", 4, 15)
        cols = feature_columns(a)
        np.testing.assert_allclose(a.loc[:cutoff, cols], b.loc[:cutoff, cols], equal_nan=True)

    def test_irregular_or_duplicate_timestamp_grid_is_rejected(self):
        times = pd.date_range("2020-01-01", periods=20, freq="15min").delete(10)
        with self.assertRaisesRegex(ValueError, "regular control grid"):
            causal_feature_frame(
                pd.DataFrame({"timestamp": times, "value": np.arange(len(times))}),
                "value", 1, 15,
            )


if __name__ == "__main__":
    unittest.main()
