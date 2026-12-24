from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_LAGS = (0, 1, 2, 4, 8, 96)


def causal_feature_frame(
    frame: pd.DataFrame,
    target: str,
    horizon_step: int,
    slot_minutes: int,
    lags: tuple[int, ...] = DEFAULT_LAGS,
) -> pd.DataFrame:
    """Build a direct-horizon supervised table using only origin-or-earlier values."""
    if horizon_step < 1:
        raise ValueError("horizon_step must be at least one")
    if slot_minutes <= 0:
        raise ValueError("slot_minutes must be positive")
    if not lags or any(int(lag) < 0 for lag in lags):
        raise ValueError("lags must be non-empty and non-negative")
    work = frame[["timestamp", target]].copy().sort_values("timestamp").reset_index(drop=True)
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    if work["timestamp"].isna().any():
        raise ValueError("timestamps must be parseable")
    if work["timestamp"].duplicated().any():
        raise ValueError("timestamps must be unique before supervised feature construction")
    if not work["timestamp"].is_monotonic_increasing:
        raise ValueError("timestamps must be strictly increasing")
    expected = pd.Timedelta(minutes=slot_minutes)
    deltas = work["timestamp"].diff().dropna()
    if not deltas.empty and not (deltas == expected).all():
        raise ValueError("timestamps must form a complete regular control grid")
    work["forecast_origin"] = work["timestamp"]
    work["target_timestamp"] = work["forecast_origin"] + pd.to_timedelta(horizon_step * slot_minutes, unit="m")
    work["horizon_step"] = horizon_step
    for lag in lags:
        work[f"lag_{lag}"] = work[target].shift(lag)
    # Rolling windows end at the forecast origin; no negative shift is permitted.
    work["rolling_mean_4"] = work[target].rolling(4, min_periods=1).mean()
    work["rolling_std_4"] = work[target].rolling(4, min_periods=2).std().fillna(0.0)
    work["rolling_mean_96"] = work[target].rolling(96, min_periods=1).mean()
    work["rolling_max_96"] = work[target].rolling(96, min_periods=1).max()
    target_ts = work["target_timestamp"]
    minute = target_ts.dt.hour * 60 + target_ts.dt.minute
    work["sin_day"] = np.sin(2 * np.pi * minute / 1440.0)
    work["cos_day"] = np.cos(2 * np.pi * minute / 1440.0)
    work["sin_week"] = np.sin(2 * np.pi * (target_ts.dt.dayofweek * 1440 + minute) / (7 * 1440.0))
    work["cos_week"] = np.cos(2 * np.pi * (target_ts.dt.dayofweek * 1440 + minute) / (7 * 1440.0))
    work["target"] = work[target].shift(-horizon_step)
    return work


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column.startswith("lag_")
        or column.startswith("rolling_")
        or column in {"sin_day", "cos_day", "sin_week", "cos_week"}
    ]


def causal_grouped_feature_frame(
    frame: pd.DataFrame,
    target: str,
    group_column: str,
    horizon_step: int,
    slot_minutes: int,
    lags: tuple[int, ...] = DEFAULT_LAGS,
) -> pd.DataFrame:
    """Build a pooled direct-horizon table without mixing group histories.

    Lag and rolling features are constructed independently inside each logical
    microgrid (or other grouping unit).  The long-format rows are then pooled
    with deterministic one-hot group indicators.  This permits a shared model
    while preventing observations from one group from entering another
    group's causal history.
    """
    required = {"timestamp", target, group_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"grouped feature frame is missing columns: {missing}")
    if frame.empty:
        raise ValueError("grouped feature frame cannot be empty")
    work = frame[["timestamp", group_column, target]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    if work["timestamp"].isna().any() or work[group_column].isna().any():
        raise ValueError("grouped feature timestamps and group identifiers are required")
    group_values = tuple(sorted(work[group_column].astype(str).unique()))
    if not group_values:
        raise ValueError("at least one group is required")
    parts: list[pd.DataFrame] = []
    for group in group_values:
        group_frame = work.loc[work[group_column].astype(str).eq(group), ["timestamp", target]].copy()
        supervised = causal_feature_frame(
            group_frame,
            target,
            horizon_step,
            slot_minutes,
            lags=lags,
        )
        supervised[group_column] = group
        parts.append(supervised)
    pooled = pd.concat(parts, ignore_index=True, sort=False)
    for group in group_values:
        # Stable explicit names are preferable to get_dummies because model
        # feature schemas must be identical across train/validation/test runs.
        pooled[f"group__{group}"] = (
            pooled[group_column].astype(str).eq(group).astype(float)
        )
    return pooled.sort_values(
        ["forecast_origin", group_column], kind="stable"
    ).reset_index(drop=True)


def grouped_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return causal temporal features plus deterministic group indicators."""
    columns = feature_columns(frame)
    group_columns = sorted(
        column for column in frame.columns if column.startswith("group__")
    )
    if not group_columns:
        raise AssertionError("grouped feature frame lacks group indicator columns")
    return [*columns, *group_columns]


def assert_causal_schema(frame: pd.DataFrame) -> None:
    if not (pd.to_datetime(frame["target_timestamp"]) > pd.to_datetime(frame["forecast_origin"])).all():
        raise AssertionError("Every target must occur strictly after its forecast origin")
    forbidden = [column for column in frame if "lead" in column.lower() or "future_actual" in column.lower()]
    if forbidden:
        raise AssertionError(f"Future-information feature columns are forbidden: {forbidden}")
    feature_names = feature_columns(frame)
    if not feature_names:
        raise AssertionError("No forecasting features were constructed")
    if any(column.startswith("lag_") and int(column.split("_", 1)[1]) < 0 for column in feature_names):
        raise AssertionError("Negative lags reveal future observations")
