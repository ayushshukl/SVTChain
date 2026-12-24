import unittest

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.forecasting.features import assert_causal_schema, causal_feature_frame
from objective3.forecasting.rolling_origin import fit_select_and_forecast


class ForecastOriginTest(unittest.TestCase):
    def test_origin_precedes_target_by_configured_horizon(self):
        frame = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=20, freq="15min"), "pv": range(20)})
        supervised = causal_feature_frame(frame, "pv", 4, 15)
        assert_causal_schema(supervised)
        delta = supervised["target_timestamp"] - supervised["forecast_origin"]
        self.assertTrue((delta == pd.Timedelta(minutes=60)).all())

    def test_split_order_is_validated_before_training(self):
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2020-01-01", periods=200, freq="15min"),
                "pv": np.ones(200),
            }
        )
        with self.assertRaisesRegex(ValueError, "train_end"):
            fit_select_and_forecast(
                frame, "pv", 15, [1], pd.Timestamp("2020-01-02"),
                pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03"),
                pd.Timestamp("2020-01-04"), ["persistence"], 1,
            )

    def test_validation_residual_artifact_keeps_selected_model_only(self):
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2020-01-01", periods=500, freq="15min"),
                "pv": np.sin(np.arange(500) * 2 * np.pi / 96).clip(min=0),
            }
        )
        bundle = fit_select_and_forecast(
            frame,
            "pv",
            15,
            [1],
            frame.timestamp.iloc[299],
            frame.timestamp.iloc[399],
            frame.timestamp.iloc[400],
            frame.timestamp.iloc[-1],
            ["persistence", "ridge"],
            1,
        )
        self.assertEqual(set(bundle.selection["model_name"]), {"persistence", "ridge"})
        self.assertEqual(bundle.validation_predictions["model_name"].nunique(), 1)

    def test_test_predictions_do_not_start_before_test_window(self):
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2020-01-01", periods=500, freq="15min"),
                "pv": np.arange(500, dtype=float),
            }
        )
        test_start = frame.timestamp.iloc[400]
        test_end = frame.timestamp.iloc[-1]
        bundle = fit_select_and_forecast(
            frame, "pv", 15, [1, 4], frame.timestamp.iloc[299],
            frame.timestamp.iloc[399], test_start, test_end, ["persistence"], 1,
        )
        origins = pd.to_datetime(bundle.predictions["forecast_origin"])
        targets = pd.to_datetime(bundle.predictions["target_timestamp"])
        self.assertGreaterEqual(origins.min(), test_start)
        self.assertLessEqual(targets.max(), test_end)


if __name__ == "__main__":
    unittest.main()
