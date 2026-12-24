from __future__ import annotations

import numpy as np
import pandas as pd


def realized_operational_cost(
    metrics: pd.DataFrame,
    *,
    grid_cost_weight: float = 1.0,
    unmet_penalty_per_kwh: float = 10000.0,
    curtailment_penalty_per_kwh: float = 0.02,
    loss_penalty_per_kwh: float = 0.01,
    peak_penalty_per_kw: float = 0.10,
) -> pd.Series:
    """Compute a transparent downstream decision cost from case metrics."""

    required = {"grid_energy_cost", "unmet_kwh", "curtailment_kwh", "peak_grid_kw"}
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"decision metrics missing columns: {sorted(missing)}")
    loss = pd.to_numeric(metrics.get("i2r_loss_kwh", 0.0), errors="coerce").fillna(0.0)
    return (
        grid_cost_weight * pd.to_numeric(metrics["grid_energy_cost"], errors="raise")
        + unmet_penalty_per_kwh * pd.to_numeric(metrics["unmet_kwh"], errors="raise")
        + curtailment_penalty_per_kwh * pd.to_numeric(metrics["curtailment_kwh"], errors="raise")
        + loss_penalty_per_kwh * loss
        + peak_penalty_per_kw * pd.to_numeric(metrics["peak_grid_kw"], errors="raise")
    )


def realized_operational_regret(
    candidate_cost: float,
    oracle_cost: float,
) -> float:
    values = np.asarray([candidate_cost, oracle_cost], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("candidate and oracle costs must be finite")
    return max(0.0, float(candidate_cost) - float(oracle_cost))


def select_joint_model_pair(
    candidate_results: pd.DataFrame,
    *,
    reliability_floor: float = 0.999999,
    coverage_floor: float = 0.85,
) -> pd.Series:
    """Select a PV-EV pair on validation operational regret, not test RMSE."""

    required = {
        "pv_model",
        "ev_model",
        "operational_regret",
        "reliability",
        "empirical_coverage",
    }
    missing = required.difference(candidate_results.columns)
    if missing:
        raise ValueError(f"decision-selection table missing columns: {sorted(missing)}")
    eligible = candidate_results.loc[
        pd.to_numeric(candidate_results["reliability"], errors="raise").ge(reliability_floor)
        & pd.to_numeric(candidate_results["empirical_coverage"], errors="raise").ge(coverage_floor)
    ].copy()
    if eligible.empty:
        raise RuntimeError("no forecast-model pair passes decision-selection gates")
    return eligible.sort_values(
        ["operational_regret", "pv_model", "ev_model"],
        kind="stable",
    ).iloc[0]


def value_of_forecast(reactive_cost: float, forecast_aware_cost: float) -> float:
    values = np.asarray([reactive_cost, forecast_aware_cost], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("forecast-value costs must be finite")
    return float(reactive_cost) - float(forecast_aware_cost)
