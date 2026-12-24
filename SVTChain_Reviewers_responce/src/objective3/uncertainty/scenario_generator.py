from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class JointForecastScenarios:
    pv_kw: np.ndarray
    ev_kw: np.ndarray
    probabilities: np.ndarray
    scenario_hash: str
    metadata: dict[str, object]

    def __post_init__(self) -> None:
        if self.pv_kw.shape != self.ev_kw.shape or self.pv_kw.ndim != 3:
            raise ValueError("PV and EV scenarios must have shape (scenario, microgrid, horizon)")
        if self.probabilities.shape != (self.pv_kw.shape[0],):
            raise ValueError("scenario probability vector has an invalid shape")
        if not (
            np.isfinite(self.pv_kw).all()
            and np.isfinite(self.ev_kw).all()
            and np.isfinite(self.probabilities).all()
        ):
            raise ValueError("scenario values must be finite")
        if (self.pv_kw < 0).any() or (self.ev_kw < 0).any() or (self.probabilities < 0).any():
            raise ValueError("scenario values and probabilities must be non-negative")
        if not np.isclose(self.probabilities.sum(), 1.0, atol=1e-12):
            raise ValueError("scenario probabilities must sum to one")


def median_residual_library(
    validation_predictions: pd.DataFrame,
    *,
    median_quantile: float = 0.5,
) -> pd.DataFrame:
    """Build a causal residual library from validation-only median forecasts."""

    required = {
        "forecast_origin",
        "target_timestamp",
        "horizon_step",
        "target",
        "microgrid_id",
        "actual",
        "prediction",
        "quantile",
    }
    missing = required.difference(validation_predictions.columns)
    if missing:
        raise ValueError(f"validation predictions missing columns: {sorted(missing)}")
    frame = validation_predictions.loc[
        np.isclose(
            pd.to_numeric(validation_predictions["quantile"], errors="raise"),
            float(median_quantile),
        )
    ].copy()
    if frame.empty:
        raise ValueError("validation predictions contain no median quantile")
    frame["forecast_origin"] = pd.to_datetime(frame["forecast_origin"], utc=True)
    frame["residual"] = (
        pd.to_numeric(frame["actual"], errors="raise")
        - pd.to_numeric(frame["prediction"], errors="raise")
    )
    return frame[
        [
            "forecast_origin",
            "target_timestamp",
            "horizon_step",
            "target",
            "microgrid_id",
            "residual",
        ]
    ].sort_values(["forecast_origin", "target", "microgrid_id", "horizon_step"])


def scenario_content_hash(
    pv_kw: np.ndarray,
    ev_kw: np.ndarray,
    probabilities: np.ndarray,
    metadata: dict[str, object],
) -> str:
    """Return the canonical SHA-256 for the exact optimizer scenario tensor.

    The public helper is intentionally shared by scenario generation and the
    real-time alignment boundary.  Consequently, the persisted hash describes
    the arrays actually supplied to the optimizer, not merely their raw
    pre-alignment parent scenarios.
    """

    pv = np.asarray(pv_kw, dtype=float)
    ev = np.asarray(ev_kw, dtype=float)
    probability = np.asarray(probabilities, dtype=float)
    if pv.shape != ev.shape or pv.ndim != 3:
        raise ValueError("PV and EV scenarios must have shape (scenario, microgrid, horizon)")
    if probability.shape != (pv.shape[0],):
        raise ValueError("scenario probability vector has an invalid shape")
    if not (
        np.isfinite(pv).all()
        and np.isfinite(ev).all()
        and np.isfinite(probability).all()
    ):
        raise ValueError("scenario hash inputs must be finite")
    if (pv < 0).any() or (ev < 0).any() or (probability < 0).any():
        raise ValueError("scenario hash inputs must be non-negative")
    if not np.isclose(probability.sum(), 1.0, atol=1e-12):
        raise ValueError("scenario probabilities must sum to one")
    payload = {
        "pv_kw": np.round(pv, 12).tolist(),
        "ev_kw": np.round(ev, 12).tolist(),
        "probabilities": np.round(probability, 15).tolist(),
        "metadata": metadata,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def generate_joint_residual_scenarios(
    pv_median_kw: np.ndarray,
    ev_median_kw: np.ndarray,
    residual_library: pd.DataFrame,
    *,
    microgrids: Iterable[str],
    scenario_count: int,
    seed: int,
) -> JointForecastScenarios:
    """Bootstrap complete validation residual vectors across PV, EV, MG, and horizon.

    One sampled validation forecast origin contributes the complete residual
    tensor for a scenario.  This preserves empirical cross-target,
    cross-microgrid, and horizon dependence without exposing any test outcome.
    """

    pv_median_kw = np.asarray(pv_median_kw, dtype=float)
    ev_median_kw = np.asarray(ev_median_kw, dtype=float)
    if pv_median_kw.shape != ev_median_kw.shape or pv_median_kw.ndim != 2:
        raise ValueError("median forecasts must have shape (microgrid, horizon)")
    if not np.isfinite(pv_median_kw).all() or not np.isfinite(ev_median_kw).all():
        raise ValueError("median forecasts must be finite")
    if (pv_median_kw < 0).any() or (ev_median_kw < 0).any():
        raise ValueError("median forecasts must be non-negative")
    if int(scenario_count) <= 0:
        raise ValueError("scenario_count must be positive")
    microgrid_ids = tuple(str(value) for value in microgrids)
    if pv_median_kw.shape[0] != len(microgrid_ids):
        raise ValueError("microgrid count does not match median matrices")
    horizon = pv_median_kw.shape[1]
    required = {"forecast_origin", "horizon_step", "target", "microgrid_id", "residual"}
    missing = required.difference(residual_library.columns)
    if missing:
        raise ValueError(f"residual library missing columns: {sorted(missing)}")
    library = residual_library.copy()
    library["forecast_origin"] = pd.to_datetime(library["forecast_origin"], utc=True)
    library["horizon_step"] = pd.to_numeric(library["horizon_step"], errors="raise").astype(int)
    library = library.loc[
        library["target"].isin(["pv_kw", "ev_kw"])
        & library["microgrid_id"].astype(str).isin(microgrid_ids)
        & library["horizon_step"].between(1, horizon)
    ].copy()
    library["column_key"] = list(
        zip(
            library["target"].astype(str),
            library["microgrid_id"].astype(str),
            library["horizon_step"].astype(int),
        )
    )
    pivot = library.pivot_table(
        index="forecast_origin",
        columns="column_key",
        values="residual",
        aggfunc="first",
    )
    expected_columns = [
        (target, microgrid, step)
        for target in ("pv_kw", "ev_kw")
        for microgrid in microgrid_ids
        for step in range(1, horizon + 1)
    ]
    complete = pivot.reindex(columns=expected_columns).dropna(axis=0, how="any")
    if complete.empty:
        raise ValueError(
            "validation residual library has no complete joint PV-EV horizon vector"
        )
    rng = np.random.default_rng(int(seed))
    sampled_positions = rng.integers(0, len(complete), size=int(scenario_count))
    pv_scenarios = np.empty((int(scenario_count), len(microgrid_ids), horizon), dtype=float)
    ev_scenarios = np.empty_like(pv_scenarios)
    for scenario_index, row_position in enumerate(sampled_positions):
        residual_row = complete.iloc[int(row_position)]
        for mg_index, microgrid in enumerate(microgrid_ids):
            pv_residual = np.array(
                [residual_row[("pv_kw", microgrid, step)] for step in range(1, horizon + 1)],
                dtype=float,
            )
            ev_residual = np.array(
                [residual_row[("ev_kw", microgrid, step)] for step in range(1, horizon + 1)],
                dtype=float,
            )
            pv_scenarios[scenario_index, mg_index, :] = np.clip(
                pv_median_kw[mg_index] + pv_residual,
                0.0,
                None,
            )
            ev_scenarios[scenario_index, mg_index, :] = np.clip(
                ev_median_kw[mg_index] + ev_residual,
                0.0,
                None,
            )
    probabilities = np.full(int(scenario_count), 1.0 / int(scenario_count), dtype=float)
    metadata = {
        "schema_version": "objective3.joint-residual-scenarios.v1",
        "method": "complete_validation_origin_residual_vector_bootstrap",
        "scenario_count": int(scenario_count),
        "microgrids": list(microgrid_ids),
        "horizon_slots": int(horizon),
        "residual_origins_available": int(len(complete)),
        "seed": int(seed),
        "data_boundary": "validation_only",
    }
    return JointForecastScenarios(
        pv_kw=pv_scenarios,
        ev_kw=ev_scenarios,
        probabilities=probabilities,
        scenario_hash=scenario_content_hash(
            pv_scenarios,
            ev_scenarios,
            probabilities,
            metadata,
        ),
        metadata=metadata,
    )


@dataclass(frozen=True)
class CompiledResidualLibrary:
    pv_residual_kw: np.ndarray
    ev_residual_kw: np.ndarray
    forecast_origins: tuple[str, ...]
    microgrids: tuple[str, ...]
    horizon_slots: int

    def __post_init__(self) -> None:
        if self.pv_residual_kw.shape != self.ev_residual_kw.shape or self.pv_residual_kw.ndim != 3:
            raise ValueError("compiled residual arrays must have shape (origin, microgrid, horizon)")
        if self.pv_residual_kw.shape[0] != len(self.forecast_origins):
            raise ValueError("compiled residual origin metadata is incomplete")
        if self.pv_residual_kw.shape[1] != len(self.microgrids):
            raise ValueError("compiled residual microgrid metadata is incomplete")
        if self.pv_residual_kw.shape[2] != self.horizon_slots:
            raise ValueError("compiled residual horizon metadata is inconsistent")


def compile_joint_residual_library(
    residual_library: pd.DataFrame,
    *,
    microgrids: Iterable[str],
    horizon_slots: int,
) -> CompiledResidualLibrary:
    microgrid_ids = tuple(str(value) for value in microgrids)
    if horizon_slots <= 0:
        raise ValueError("horizon_slots must be positive")
    required = {"forecast_origin", "horizon_step", "target", "microgrid_id", "residual"}
    missing = required.difference(residual_library.columns)
    if missing:
        raise ValueError(f"residual library missing columns: {sorted(missing)}")
    library = residual_library.copy()
    library["forecast_origin"] = pd.to_datetime(library["forecast_origin"], utc=True)
    library["horizon_step"] = pd.to_numeric(library["horizon_step"], errors="raise").astype(int)
    library = library.loc[
        library["target"].isin(["pv_kw", "ev_kw"])
        & library["microgrid_id"].astype(str).isin(microgrid_ids)
        & library["horizon_step"].between(1, int(horizon_slots))
    ].copy()
    library["column_key"] = list(
        zip(
            library["target"].astype(str),
            library["microgrid_id"].astype(str),
            library["horizon_step"].astype(int),
        )
    )
    pivot = library.pivot_table(
        index="forecast_origin",
        columns="column_key",
        values="residual",
        aggfunc="first",
    )
    expected_columns = [
        (target, microgrid, step)
        for target in ("pv_kw", "ev_kw")
        for microgrid in microgrid_ids
        for step in range(1, int(horizon_slots) + 1)
    ]
    complete = pivot.reindex(columns=expected_columns).dropna(axis=0, how="any")
    if complete.empty:
        raise ValueError("no complete joint residual vectors are available")
    pv = np.empty((len(complete), len(microgrid_ids), int(horizon_slots)), dtype=float)
    ev = np.empty_like(pv)
    for origin_index, (_, row) in enumerate(complete.iterrows()):
        for mg_index, microgrid in enumerate(microgrid_ids):
            pv[origin_index, mg_index] = [
                float(row[("pv_kw", microgrid, step)])
                for step in range(1, int(horizon_slots) + 1)
            ]
            ev[origin_index, mg_index] = [
                float(row[("ev_kw", microgrid, step)])
                for step in range(1, int(horizon_slots) + 1)
            ]
    return CompiledResidualLibrary(
        pv_residual_kw=pv,
        ev_residual_kw=ev,
        forecast_origins=tuple(str(value) for value in complete.index),
        microgrids=microgrid_ids,
        horizon_slots=int(horizon_slots),
    )


def scenarios_from_compiled_library(
    pv_median_kw: np.ndarray,
    ev_median_kw: np.ndarray,
    library: CompiledResidualLibrary,
    *,
    scenario_count: int,
    seed: int,
) -> JointForecastScenarios:
    pv_median = np.asarray(pv_median_kw, dtype=float)
    ev_median = np.asarray(ev_median_kw, dtype=float)
    expected = (len(library.microgrids), library.horizon_slots)
    if pv_median.shape != expected or ev_median.shape != expected:
        raise ValueError("median matrices do not match compiled residual dimensions")
    if scenario_count <= 0:
        raise ValueError("scenario_count must be positive")
    rng = np.random.default_rng(int(seed))
    positions = rng.integers(0, len(library.forecast_origins), size=int(scenario_count))
    pv = np.clip(pv_median[None, :, :] + library.pv_residual_kw[positions], 0.0, None)
    ev = np.clip(ev_median[None, :, :] + library.ev_residual_kw[positions], 0.0, None)
    probabilities = np.full(int(scenario_count), 1.0 / int(scenario_count), dtype=float)
    metadata = {
        "schema_version": "objective3.joint-residual-scenarios.v1",
        "method": "compiled_validation_origin_residual_vector_bootstrap",
        "scenario_count": int(scenario_count),
        "microgrids": list(library.microgrids),
        "horizon_slots": int(library.horizon_slots),
        "residual_origins_available": int(len(library.forecast_origins)),
        "seed": int(seed),
        "data_boundary": "validation_only",
    }
    return JointForecastScenarios(
        pv_kw=pv,
        ev_kw=ev,
        probabilities=probabilities,
        scenario_hash=scenario_content_hash(pv, ev, probabilities, metadata),
        metadata=metadata,
    )
