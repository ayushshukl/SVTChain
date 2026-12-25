from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .structured_ev import StructuredEVForecastBundle
from ..uncertainty.scenario_generator import JointForecastScenarios


@dataclass(frozen=True)
class StructuredEVLoadScenarios:
    """Causal future-arrival EV load scenarios derived from hurdle forecasts.

    Arrays use the same ``(scenario, microgrid, horizon)`` kW convention as the
    aggregate residual scenarios.  The target is future-arrival charging load;
    no session identity or realised post-origin row is consumed.
    """

    ev_kw: np.ndarray
    expected_ev_kw: np.ndarray
    scenario_hash: str
    metadata: dict[str, object]

    def __post_init__(self) -> None:
        if self.ev_kw.ndim != 3 or self.expected_ev_kw.ndim != 2:
            raise ValueError("structured EV arrays must have scenario/MG/horizon shape")
        if self.ev_kw.shape[1:] != self.expected_ev_kw.shape:
            raise ValueError("structured EV expected-load shape is inconsistent")
        if not np.isfinite(self.ev_kw).all() or not np.isfinite(self.expected_ev_kw).all():
            raise ValueError("structured EV loads must be finite")
        if (self.ev_kw < 0).any() or (self.expected_ev_kw < 0).any():
            raise ValueError("structured EV loads must be non-negative")


@dataclass(frozen=True)
class CompiledStructuredEVForecasts:
    microgrids: tuple[str, ...]
    horizon_slots: int
    slot_minutes: int
    arrival_probability: dict[int, np.ndarray]
    arrival_count_quantiles: dict[float, dict[int, np.ndarray]]
    arrival_energy_quantiles: dict[float, dict[int, np.ndarray]]
    dwell_quantiles: dict[float, dict[int, np.ndarray]]
    model_version: str = "objective3.structured-ev-demand.v1"

    def expected_load_at(
        self,
        origin: pd.Timestamp,
        horizon: int,
        *,
        energy_quantile: float = 0.5,
        dwell_quantile: float = 0.5,
        max_power_kw_per_microgrid: float = 30.0,
    ) -> np.ndarray:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        p = _cached_matrix(self.arrival_probability, origin, horizon, len(self.microgrids))
        energy = _cached_quantile_matrix(
            self.arrival_energy_quantiles,
            energy_quantile,
            origin,
            horizon,
            len(self.microgrids),
        )
        dwell = _cached_quantile_matrix(
            self.dwell_quantiles,
            dwell_quantile,
            origin,
            horizon,
            len(self.microgrids),
        )
        return _cohort_load(
            np.clip(p, 0.0, 1.0) * np.clip(energy, 0.0, None),
            dwell,
            slot_minutes=self.slot_minutes,
            max_power_kw_per_microgrid=max_power_kw_per_microgrid,
        )

    def scenarios_at(
        self,
        origin: pd.Timestamp,
        horizon: int,
        *,
        scenario_count: int,
        seed: int,
        max_power_kw_per_microgrid: float = 30.0,
    ) -> StructuredEVLoadScenarios:
        if scenario_count <= 0:
            raise ValueError("scenario_count must be positive")
        p = _cached_matrix(self.arrival_probability, origin, horizon, len(self.microgrids))
        count_q = _quantile_triplet(
            self.arrival_count_quantiles, origin, horizon, len(self.microgrids)
        )
        energy_q = _quantile_triplet(
            self.arrival_energy_quantiles, origin, horizon, len(self.microgrids)
        )
        dwell_q = _quantile_triplet(
            self.dwell_quantiles, origin, horizon, len(self.microgrids)
        )
        rng = np.random.default_rng(int(seed))
        loads = np.zeros((int(scenario_count), len(self.microgrids), horizon), dtype=float)
        sampled_event_count = 0
        sampled_arrival_count = 0.0
        for scenario_index in range(int(scenario_count)):
            event_draws = rng.random((len(self.microgrids), horizon))
            count_draws = rng.random((len(self.microgrids), horizon))
            energy_draws = rng.random((len(self.microgrids), horizon))
            dwell_draws = rng.random((len(self.microgrids), horizon))
            event_energy = np.zeros((len(self.microgrids), horizon), dtype=float)
            event_dwell = np.ones((len(self.microgrids), horizon), dtype=float)
            for mg_index in range(len(self.microgrids)):
                for step in range(horizon):
                    if event_draws[mg_index, step] >= np.clip(p[mg_index, step], 0.0, 1.0):
                        continue
                    sampled_count = max(
                        1.0,
                        _sample_from_triplet(
                            count_q[:, mg_index, step], count_draws[mg_index, step]
                        ),
                    )
                    sampled_energy = max(
                        0.0,
                        _sample_from_triplet(
                            energy_q[:, mg_index, step], energy_draws[mg_index, step]
                        ),
                    )
                    sampled_dwell = max(
                        1.0,
                        _sample_from_triplet(
                            dwell_q[:, mg_index, step], dwell_draws[mg_index, step]
                        ),
                    )
                    # Arrival energy is already the aggregate energy of the
                    # cohort in this interval. Arrival count is retained as an
                    # independently sampled structured state and audit metric;
                    # multiplying by it would double-count cohort energy.
                    event_energy[mg_index, step] = sampled_energy
                    event_dwell[mg_index, step] = sampled_dwell
                    sampled_event_count += 1
                    sampled_arrival_count += sampled_count
            loads[scenario_index] = _cohort_load(
                event_energy,
                event_dwell,
                slot_minutes=self.slot_minutes,
                max_power_kw_per_microgrid=max_power_kw_per_microgrid,
            )
        expected = self.expected_load_at(
            origin,
            horizon,
            max_power_kw_per_microgrid=max_power_kw_per_microgrid,
        )
        metadata: dict[str, object] = {
            "schema_version": self.model_version,
            "method": "hurdle_arrival_probability_conditional_energy_dwell",
            "scenario_count": int(scenario_count),
            "microgrids": list(self.microgrids),
            "horizon_slots": int(horizon),
            "slot_minutes": int(self.slot_minutes),
            "seed": int(seed),
            "sampled_event_count": int(sampled_event_count),
            "sampled_arrival_count_sum": float(sampled_arrival_count),
            "identity_exposure": "aggregate_forecasts_only",
            "future_actuals_used": False,
        }
        scenario_hash = _hash_payload(loads, expected, metadata)
        return StructuredEVLoadScenarios(
            ev_kw=loads,
            expected_ev_kw=expected,
            scenario_hash=scenario_hash,
            metadata=metadata,
        )


def compile_structured_ev_forecasts(
    bundle: StructuredEVForecastBundle,
    *,
    microgrids: Iterable[str],
    horizon_slots: int,
    slot_minutes: int,
) -> CompiledStructuredEVForecasts:
    microgrid_ids = tuple(str(value) for value in microgrids)
    if not microgrid_ids or len(set(microgrid_ids)) != len(microgrid_ids):
        raise ValueError("microgrids must be non-empty and unique")
    if horizon_slots <= 0 or slot_minutes <= 0:
        raise ValueError("horizon_slots and slot_minutes must be positive")
    probability = _compile_probability_cache(
        bundle.arrival_probability,
        microgrid_ids,
        horizon_slots,
    )
    return CompiledStructuredEVForecasts(
        microgrids=microgrid_ids,
        horizon_slots=int(horizon_slots),
        slot_minutes=int(slot_minutes),
        arrival_probability=probability,
        arrival_count_quantiles=_compile_store_quantiles(
            bundle.arrival_count, microgrid_ids, horizon_slots
        ),
        arrival_energy_quantiles=_compile_store_quantiles(
            bundle.arrival_energy, microgrid_ids, horizon_slots
        ),
        dwell_quantiles=_compile_store_quantiles(
            bundle.dwell, microgrid_ids, horizon_slots
        ),
    )


def combine_aggregate_and_structured_scenarios(
    aggregate: JointForecastScenarios,
    structured: StructuredEVLoadScenarios,
    *,
    mode: str = "elementwise_max",
) -> JointForecastScenarios:
    """Combine two estimates of the same future-arrival load without summing it twice."""

    if aggregate.ev_kw.shape != structured.ev_kw.shape:
        raise ValueError("aggregate and structured EV scenarios must have identical shapes")
    aliases = {
        "elementwise_max": "elementwise_max",
        "maximum_non_double_counting_envelope": "elementwise_max",
    }
    normalized_mode = aliases.get(str(mode))
    if normalized_mode is None:
        raise ValueError(
            "only the conservative non-double-counting elementwise_max mode is supported"
        )
    combined_ev = np.maximum(aggregate.ev_kw, structured.ev_kw)
    metadata = {
        **dict(aggregate.metadata),
        "schema_version": "objective3.joint-structured-risk-scenarios.v1",
        "structured_ev_enabled": True,
        "structured_ev_combination": normalized_mode,
        "aggregate_scenario_hash": aggregate.scenario_hash,
        "structured_ev_scenario_hash": structured.scenario_hash,
        "structured_ev_expected_kwh": float(
            structured.expected_ev_kw.sum()
            * float(structured.metadata.get("slot_minutes", 0))
            / 60.0
        ),
    }
    scenario_hash = _hash_payload(
        aggregate.pv_kw,
        combined_ev,
        aggregate.probabilities,
        metadata,
    )
    return JointForecastScenarios(
        pv_kw=aggregate.pv_kw.copy(),
        ev_kw=combined_ev,
        probabilities=aggregate.probabilities.copy(),
        scenario_hash=scenario_hash,
        metadata=metadata,
    )


def _compile_probability_cache(
    frame: pd.DataFrame,
    microgrids: tuple[str, ...],
    horizon: int,
) -> dict[int, np.ndarray]:
    required = {"forecast_origin", "horizon_step", "microgrid_id", "arrival_probability"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"arrival-probability frame missing columns: {sorted(missing)}")
    return _long_matrix_cache(
        frame,
        value_column="arrival_probability",
        microgrids=microgrids,
        horizon=horizon,
    )


def _compile_store_quantiles(
    store: dict[str, object],
    microgrids: tuple[str, ...],
    horizon: int,
) -> dict[float, dict[int, np.ndarray]]:
    parts: list[pd.DataFrame] = []
    for microgrid, bundle in sorted(store.items()):
        frame = bundle.predictions.copy()
        if "microgrid_id" not in frame:
            frame["microgrid_id"] = str(microgrid)
        parts.append(frame)
    if not parts:
        raise ValueError("structured EV conditional quantile store is empty")
    frame = pd.concat(parts, ignore_index=True)
    required = {"forecast_origin", "horizon_step", "microgrid_id", "quantile", "prediction"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"structured EV quantile frame missing columns: {sorted(missing)}")
    output: dict[float, dict[int, np.ndarray]] = {}
    for quantile, subset in frame.groupby("quantile", sort=True):
        output[float(quantile)] = _long_matrix_cache(
            subset,
            value_column="prediction",
            microgrids=microgrids,
            horizon=horizon,
        )
    if not {0.1, 0.5, 0.9}.issubset({round(value, 10) for value in output}):
        raise ValueError("structured EV scenarios require q10, q50, and q90 forecasts")
    return output


def _long_matrix_cache(
    frame: pd.DataFrame,
    *,
    value_column: str,
    microgrids: tuple[str, ...],
    horizon: int,
) -> dict[int, np.ndarray]:
    mg_index = {mg: index for index, mg in enumerate(microgrids)}
    work = frame.copy()
    work["origin_key"] = pd.to_datetime(work["forecast_origin"], utc=True).astype("int64")
    cache: dict[int, np.ndarray] = {}
    for row in work.itertuples(index=False):
        mg = str(row.microgrid_id)
        step = int(row.horizon_step)
        if mg not in mg_index or not 1 <= step <= horizon:
            continue
        matrix = cache.setdefault(
            int(row.origin_key),
            np.zeros((len(microgrids), horizon), dtype=float),
        )
        matrix[mg_index[mg], step - 1] = max(0.0, float(getattr(row, value_column)))
    return cache


def _origin_key(origin: pd.Timestamp) -> int:
    timestamp = pd.Timestamp(origin)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("America/Los_Angeles")
    return int(timestamp.tz_convert("UTC").value)


def _cached_matrix(
    cache: dict[int, np.ndarray],
    origin: pd.Timestamp,
    horizon: int,
    microgrid_count: int,
) -> np.ndarray:
    matrix = cache.get(_origin_key(origin))
    if matrix is None:
        return np.zeros((microgrid_count, horizon), dtype=float)
    if horizon <= matrix.shape[1]:
        return matrix[:, :horizon].copy()
    output = np.zeros((microgrid_count, horizon), dtype=float)
    output[:, : matrix.shape[1]] = matrix
    output[:, matrix.shape[1] :] = matrix[:, [-1]]
    return output


def _nearest_quantile(
    store: dict[float, dict[int, np.ndarray]],
    requested: float,
) -> float:
    if not store:
        raise ValueError("quantile store is empty")
    return min(store, key=lambda value: (abs(float(value) - float(requested)), float(value)))


def _cached_quantile_matrix(
    store: dict[float, dict[int, np.ndarray]],
    quantile: float,
    origin: pd.Timestamp,
    horizon: int,
    microgrid_count: int,
) -> np.ndarray:
    selected = _nearest_quantile(store, quantile)
    return _cached_matrix(store[selected], origin, horizon, microgrid_count)


def _quantile_triplet(
    store: dict[float, dict[int, np.ndarray]],
    origin: pd.Timestamp,
    horizon: int,
    microgrid_count: int,
) -> np.ndarray:
    return np.stack(
        [
            _cached_quantile_matrix(store, quantile, origin, horizon, microgrid_count)
            for quantile in (0.1, 0.5, 0.9)
        ],
        axis=0,
    )


def _sample_from_triplet(values: np.ndarray, draw: float) -> float:
    q10, q50, q90 = (float(value) for value in values)
    q10, q50, q90 = np.maximum.accumulate([q10, q50, q90])
    u = float(np.clip(draw, 0.0, 1.0))
    if u <= 0.1:
        return float(q10)
    if u <= 0.5:
        return float(q10 + (q50 - q10) * ((u - 0.1) / 0.4))
    if u <= 0.9:
        return float(q50 + (q90 - q50) * ((u - 0.5) / 0.4))
    return float(q90)


def _cohort_load(
    arrival_energy_kwh: np.ndarray,
    dwell_slots: np.ndarray,
    *,
    slot_minutes: int,
    max_power_kw_per_microgrid: float,
) -> np.ndarray:
    energy = np.asarray(arrival_energy_kwh, dtype=float)
    dwell = np.asarray(dwell_slots, dtype=float)
    if energy.shape != dwell.shape or energy.ndim != 2:
        raise ValueError("arrival energy and dwell must have MG/horizon shape")
    dt = float(slot_minutes) / 60.0
    if dt <= 0 or max_power_kw_per_microgrid <= 0:
        raise ValueError("slot duration and maximum power must be positive")
    output = np.zeros_like(energy, dtype=float)
    for mg_index in range(energy.shape[0]):
        for arrival_step in range(energy.shape[1]):
            cohort_energy = max(0.0, float(energy[mg_index, arrival_step]))
            if cohort_energy <= 0:
                continue
            slots = max(1, int(round(max(1.0, float(dwell[mg_index, arrival_step])))))
            power = min(float(max_power_kw_per_microgrid), cohort_energy / (slots * dt))
            end = min(energy.shape[1], arrival_step + slots)
            output[mg_index, arrival_step:end] += power
    return output


def _hash_payload(*parts: object) -> str:
    serializable: list[object] = []
    for part in parts:
        if isinstance(part, np.ndarray):
            serializable.append(np.round(part, 12).tolist())
        else:
            serializable.append(part)
    encoded = json.dumps(serializable, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
