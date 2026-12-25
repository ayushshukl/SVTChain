from __future__ import annotations

import numpy as np
import pandas as pd

from .quantiles import ResidualQuantiles


def apply_fixed_reserve(
    predictions: pd.DataFrame,
    reserve: float,
    protect: str,
) -> pd.DataFrame:
    """Apply a deterministic fixed reserve in the target's native power unit."""
    if protect not in {"pv_overforecast", "ev_underforecast"}:
        raise ValueError("protect must be pv_overforecast or ev_underforecast")
    if not np.isfinite(reserve) or reserve < 0:
        raise ValueError("reserve must be a finite non-negative value")
    result = predictions.copy()
    prediction = result["prediction"].to_numpy(float)
    result["lower_bound"] = np.clip(prediction - reserve, 0.0, None)
    result["upper_bound"] = np.clip(prediction + reserve, 0.0, None)
    result["safe_prediction"] = (
        result["lower_bound"] if protect == "pv_overforecast" else result["upper_bound"]
    )
    result["uncertainty_method"] = "fixed_reserve"
    return result


def apply_asymmetric_guard(
    predictions: pd.DataFrame,
    quantiles: dict[int, ResidualQuantiles],
    protect: str,
) -> pd.DataFrame:
    """Apply past-residual guards: lower PV availability or raise EV requirement."""
    if protect not in {"pv_overforecast", "ev_underforecast"}:
        raise ValueError("protect must be pv_overforecast or ev_underforecast")
    result = predictions.copy()
    missing = set(result["horizon_step"].astype(int)).difference(quantiles)
    if missing:
        raise ValueError(f"Missing calibrated residual quantiles for horizons: {sorted(missing)}")
    lowers = []
    uppers = []
    safe = []
    for row in result.itertuples():
        q = quantiles[int(row.horizon_step)]
        lower = max(0.0, float(row.prediction) + q.lower_residual)
        upper = max(lower, float(row.prediction) + q.upper_residual)
        lowers.append(lower)
        uppers.append(upper)
        safe.append(lower if protect == "pv_overforecast" else upper)
    result["lower_bound"] = np.asarray(lowers)
    result["upper_bound"] = np.asarray(uppers)
    result["safe_prediction"] = np.asarray(safe)
    result["uncertainty_method"] = "validation_residual_asymmetric_quantile"
    return result
