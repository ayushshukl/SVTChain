from __future__ import annotations

import numpy as np
import pandas as pd

from objective3.forecasting.model_registry import create_event_classifier, create_quantile_model
from objective3.forecasting.probabilistic import repair_quantile_monotonicity
from objective3.uncertainty.conformal import (
    apply_conformal_intervals,
    calibrate_horizonwise_conformal,
)


def test_quantile_and_event_factories_exist():
    assert create_quantile_model("hist_gradient_boosting_quantile", 0.5, 1) is not None
    assert hasattr(create_event_classifier("hist_gradient_boosting_classifier", 1), "predict_proba")


def test_quantile_repair_and_conformal_are_monotone():
    origins = pd.to_datetime(["2019-01-01T00:00:00Z"] * 3)
    frame = pd.DataFrame(
        {
            "forecast_origin": origins,
            "target_timestamp": pd.to_datetime(["2019-01-01T00:15:00Z"] * 3),
            "horizon_step": [1, 1, 1],
            "target": ["pv_kw"] * 3,
            "microgrid_id": ["MG1"] * 3,
            "quantile": [0.1, 0.5, 0.9],
            "prediction": [2.0, 1.0, 3.0],
            "actual": [2.5, 2.5, 2.5],
            "model_name": ["q"] * 3,
            "model_version": ["v"] * 3,
        }
    )
    repaired = repair_quantile_monotonicity(frame)
    assert repaired["prediction"].tolist() == [2.0, 2.0, 3.0]
    validation = pd.concat([repaired.assign(forecast_origin=pd.Timestamp("2018-12-01", tz="UTC"))] * 5, ignore_index=True)
    calibration = calibrate_horizonwise_conformal(
        validation, coverage=0.8, lower_quantile=0.1, upper_quantile=0.9
    )
    applied = apply_conformal_intervals(repaired, calibration)
    assert np.isfinite(applied[["lower_bound", "median_prediction", "upper_bound"]]).all().all()
    assert (applied["lower_bound"] <= applied["median_prediction"]).all()
    assert (applied["median_prediction"] <= applied["upper_bound"]).all()


def test_grouped_features_keep_histories_isolated():
    from objective3.forecasting.features import (
        causal_grouped_feature_frame,
        grouped_feature_columns,
    )

    timestamps = pd.date_range("2019-01-01", periods=6, freq="15min", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": list(timestamps) * 2,
            "microgrid_id": ["MG1"] * 6 + ["MG2"] * 6,
            "value": [1, 2, 3, 4, 5, 6] + [100, 101, 102, 103, 104, 105],
        }
    )
    supervised = causal_grouped_feature_frame(
        frame, "value", "microgrid_id", 1, 15, lags=(0, 1)
    )
    mg1 = supervised.loc[supervised["microgrid_id"].eq("MG1")].reset_index(drop=True)
    mg2 = supervised.loc[supervised["microgrid_id"].eq("MG2")].reset_index(drop=True)
    assert mg1.loc[1, "lag_1"] == 1
    assert mg2.loc[1, "lag_1"] == 100
    features = grouped_feature_columns(supervised)
    assert {"group__MG1", "group__MG2"}.issubset(features)
