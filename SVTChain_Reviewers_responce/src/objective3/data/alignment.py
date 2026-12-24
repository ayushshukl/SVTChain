"""Time-alignment and strict evaluation-window safeguards."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd


def infer_resolution_seconds(values: pd.Series | pd.DatetimeIndex) -> int | None:
    timestamps = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce")).dropna().unique().sort_values()
    if len(timestamps) < 2:
        return None
    deltas = pd.Series(timestamps[1:] - timestamps[:-1]).dt.total_seconds()
    deltas = deltas[deltas > 0]
    if deltas.empty:
        return None
    mode = deltas.mode()
    return int(mode.iloc[0] if not mode.empty else deltas.median())


def _coerce_boundary(value: str | pd.Timestamp, timezone) -> pd.Timestamp:
    boundary = pd.Timestamp(value)
    if timezone is None:
        return boundary.tz_localize(None) if boundary.tzinfo is not None else boundary
    if boundary.tzinfo is None:
        return boundary.tz_localize(timezone, ambiguous=False, nonexistent="shift_forward")
    return boundary.tz_convert(timezone)


def select_complete_sessions(
    sessions: pd.DataFrame,
    window_start: str | pd.Timestamp,
    window_end: str | pd.Timestamp,
    *,
    copy: bool = True,
) -> pd.DataFrame:
    """Select sessions whose measured connection window is fully scored.

    A session is eligible only when ``arrival >= window_start`` and
    ``departure <= window_end``.  This prevents a simulation ending before an
    actual departure from incorrectly counting a boundary session as unmet.
    """

    required = {"arrival", "departure"}
    if not required.issubset(sessions):
        raise ValueError(f"session table missing {sorted(required - set(sessions.columns))}")
    if sessions.empty:
        return sessions.copy() if copy else sessions
    arrivals = pd.to_datetime(sessions["arrival"], errors="coerce")
    departures = pd.to_datetime(sessions["departure"], errors="coerce")
    timezone = getattr(arrivals.dt, "tz", None)
    start = _coerce_boundary(window_start, timezone)
    end = _coerce_boundary(window_end, timezone)
    if end <= start:
        raise ValueError("window_end must be later than window_start")
    mask = arrivals.notna() & departures.notna() & (arrivals >= start) & (departures <= end)
    selected = sessions.loc[mask]
    return selected.copy() if copy else selected


def assert_complete_sessions(
    sessions: pd.DataFrame,
    window_start: str | pd.Timestamp,
    window_end: str | pd.Timestamp,
) -> None:
    selected = select_complete_sessions(sessions, window_start, window_end, copy=False)
    if len(selected) != len(sessions):
        invalid = sessions.index.difference(selected.index).tolist()
        raise AssertionError(
            f"{len(invalid)} sessions cross or lie outside the scored window; examples={invalid[:5]}"
        )


def canonical_requested_energy(sessions: pd.DataFrame) -> float:
    if "requested_energy_kwh" not in sessions:
        raise ValueError("session table has no requested_energy_kwh")
    values = pd.to_numeric(sessions["requested_energy_kwh"], errors="coerce")
    if values.isna().any() or (values < 0).any():
        raise ValueError("requested_energy_kwh must be finite and non-negative")
    return float(values.sum())


def assert_same_requested_energy(
    cases: Mapping[str, pd.DataFrame] | pd.DataFrame,
    *,
    case_column: str = "case",
    tolerance_kwh: float = 1e-9,
) -> float:
    """Assert matched algorithms receive one identical requested denominator."""

    if isinstance(cases, pd.DataFrame):
        if case_column not in cases:
            raise ValueError(f"case table has no {case_column!r} column")
        grouped = {str(name): group for name, group in cases.groupby(case_column, sort=True)}
    else:
        grouped = dict(cases)
    if not grouped:
        raise ValueError("no cases supplied")
    totals = {name: canonical_requested_energy(frame) for name, frame in grouped.items()}
    reference_name = sorted(totals)[0]
    reference = totals[reference_name]
    mismatches = {
        name: value for name, value in totals.items() if abs(value - reference) > tolerance_kwh
    }
    if mismatches:
        raise AssertionError(
            f"requested-energy denominator differs from {reference_name}={reference:.12g}: {mismatches}"
        )
    return reference


def build_slot_index(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    resolution_minutes: int,
) -> pd.DatetimeIndex:
    if resolution_minutes <= 0:
        raise ValueError("resolution_minutes must be positive")
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if end_ts <= start_ts:
        raise ValueError("end must be later than start")
    return pd.date_range(
        start=start_ts,
        end=end_ts,
        freq=f"{resolution_minutes}min",
        inclusive="left",
    )


def resample_timeseries(
    frame: pd.DataFrame,
    *,
    resolution_minutes: int,
    timestamp_column: str = "timestamp",
    aggregation: Literal["mean", "sum", "last"] = "mean",
    allow_interpolation: bool = False,
) -> pd.DataFrame:
    """Resample while preventing false claims of finer measured resolution."""

    if timestamp_column not in frame:
        raise ValueError(f"frame has no {timestamp_column!r} column")
    native_seconds = infer_resolution_seconds(frame[timestamp_column])
    target_seconds = resolution_minutes * 60
    if native_seconds is None:
        raise ValueError("cannot infer native resolution from fewer than two timestamps")
    working = frame.copy()
    working[timestamp_column] = pd.to_datetime(working[timestamp_column], errors="raise")
    working = working.sort_values(timestamp_column, kind="stable").set_index(timestamp_column)
    numeric = working.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric:
        raise ValueError("no numeric columns are available for resampling")

    quality = "measured_native"
    if native_seconds < target_seconds:
        resampler = working[numeric].resample(f"{resolution_minutes}min")
        result = getattr(resampler, aggregation)()
        quality = "derived_downsampled_from_measured"
    elif native_seconds == target_seconds:
        result = working[numeric].copy()
    else:
        if not allow_interpolation:
            raise ValueError(
                f"target {target_seconds}s is finer than native {native_seconds}s; "
                "set allow_interpolation only for labelled interface testing"
            )
        target_index = pd.date_range(
            working.index.min(), working.index.max(), freq=f"{resolution_minutes}min"
        )
        result = working[numeric].reindex(working.index.union(target_index)).interpolate(
            method="time", limit_area="inside"
        ).reindex(target_index)
        quality = "interpolated_interface_test_only_not_measured"
    result = result.reset_index().rename(columns={result.index.name or "index": timestamp_column})
    result["quality_flag"] = quality
    result.attrs.update(frame.attrs)
    result.attrs.update(
        {
            "native_resolution_seconds": native_seconds,
            "output_resolution_seconds": target_seconds,
            "quality_flag": quality,
            "interpolated": quality.startswith("interpolated"),
        }
    )
    return result


def align_timeseries(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    resolution_minutes: int,
    how: Literal["inner", "outer", "left", "right"] = "inner",
    allow_interpolation: bool = False,
    left_prefix: str = "left_",
    right_prefix: str = "right_",
) -> pd.DataFrame:
    """Resample two frames under the same policy and align by timestamp."""

    left_ready = resample_timeseries(
        left, resolution_minutes=resolution_minutes, allow_interpolation=allow_interpolation
    )
    right_ready = resample_timeseries(
        right, resolution_minutes=resolution_minutes, allow_interpolation=allow_interpolation
    )
    left_ready = left_ready.rename(
        columns={column: f"{left_prefix}{column}" for column in left_ready if column != "timestamp"}
    )
    right_ready = right_ready.rename(
        columns={column: f"{right_prefix}{column}" for column in right_ready if column != "timestamp"}
    )
    result = left_ready.merge(right_ready, on="timestamp", how=how, validate="one_to_one")
    result.attrs["resolution_seconds"] = resolution_minutes * 60
    result.attrs["contains_interpolation"] = bool(
        left_ready.attrs.get("interpolated") or right_ready.attrs.get("interpolated")
    )
    return result.sort_values("timestamp", kind="stable").reset_index(drop=True)


def session_availability_matrix(
    sessions: pd.DataFrame,
    slots: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Return a deterministic Boolean session-by-slot connection matrix."""

    if sessions["session_id"].duplicated().any():
        raise ValueError("session_id must be unique")
    arrivals = pd.to_datetime(sessions["arrival"], errors="raise")
    departures = pd.to_datetime(sessions["departure"], errors="raise")
    values = np.asarray(
        [
            (slots >= arrival) & (slots < departure)
            for arrival, departure in zip(arrivals, departures, strict=True)
        ],
        dtype=bool,
    )
    return pd.DataFrame(values, index=sessions["session_id"].astype(str), columns=slots)
