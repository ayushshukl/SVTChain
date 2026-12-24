"""Load NREL NSRDB irradiance/weather CSVs without changing their resolution."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


NSRDB_STANDARD_TIMEZONE = "Etc/GMT+8"  # fixed UTC-08:00; NSRDB local standard time
NSRDB_REQUIRED_TIME_COLUMNS = ("Year", "Month", "Day", "Hour", "Minute")
NSRDB_COLUMN_MAP = {
    "GHI": "ghi_w_m2",
    "DNI": "dni_w_m2",
    "DHI": "dhi_w_m2",
    "Temperature": "air_temperature_c",
    "Wind Speed": "wind_speed_m_s",
    "Solar Zenith Angle": "solar_zenith_deg",
}


def _first_rows(path: Path, count: int = 2) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        reader = csv.reader(handle)
        return [row for _, row in zip(range(count), reader)]


def _read_metadata(path: Path) -> tuple[int, dict[str, str]]:
    rows = _first_rows(path)
    if not rows or "Year" in rows[0]:
        return 0, {}
    if len(rows) >= 2 and rows[0] and rows[0][0].strip() == "Source":
        values = rows[1]
        return 2, {
            str(key).strip(): str(values[index]).strip() if index < len(values) else ""
            for index, key in enumerate(rows[0])
        }
    return 0, {}


def infer_resolution_seconds(timestamps: pd.Series | pd.DatetimeIndex) -> int | None:
    """Return the modal positive spacing between unique timestamps."""

    index = pd.DatetimeIndex(pd.to_datetime(timestamps, errors="coerce")).dropna().unique().sort_values()
    if len(index) < 2:
        return None
    delta = pd.Series(index[1:] - index[:-1]).dt.total_seconds()
    delta = delta[delta > 0]
    if delta.empty:
        return None
    modes = delta.mode()
    return int(modes.iloc[0] if not modes.empty else delta.median())


def read_nsrdb_csv(
    path: str | Path,
    *,
    timezone: str = NSRDB_STANDARD_TIMEZONE,
    reject_duplicates: bool = True,
) -> pd.DataFrame:
    """Read an NSRDB CSV into canonical columns.

    Both plain derived CSVs and official two-line NSRDB CSV exports are
    supported.  Timestamps remain at their native cadence and are localized to
    NSRDB fixed local-standard time; they are not interpolated.
    """

    source = Path(path)
    skiprows, metadata = _read_metadata(source)
    frame = pd.read_csv(source, skiprows=skiprows, low_memory=False)
    missing = [column for column in NSRDB_REQUIRED_TIME_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"{source}: missing NSRDB time columns {missing}")

    timestamp_naive = pd.to_datetime(
        {
            "year": pd.to_numeric(frame["Year"], errors="coerce"),
            "month": pd.to_numeric(frame["Month"], errors="coerce"),
            "day": pd.to_numeric(frame["Day"], errors="coerce"),
            "hour": pd.to_numeric(frame["Hour"], errors="coerce"),
            "minute": pd.to_numeric(frame["Minute"], errors="coerce"),
        },
        errors="coerce",
    )
    invalid_timestamp_rows = int(timestamp_naive.isna().sum())
    timestamp = timestamp_naive.dt.tz_localize(timezone, ambiguous="raise", nonexistent="raise")

    canonical = pd.DataFrame({"timestamp": timestamp})
    for original, renamed in NSRDB_COLUMN_MAP.items():
        canonical[renamed] = pd.to_numeric(frame[original], errors="coerce") if original in frame else np.nan
    canonical = canonical.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    duplicate_count = int(canonical["timestamp"].duplicated().sum())
    if reject_duplicates and duplicate_count:
        raise ValueError(f"{source}: {duplicate_count} duplicate NSRDB timestamps")
    canonical = canonical.reset_index(drop=True)
    resolution = infer_resolution_seconds(canonical["timestamp"])
    location = {
        "latitude": metadata.get("Latitude"),
        "longitude": metadata.get("Longitude"),
        "location_id": metadata.get("Location ID"),
        "elevation_m": metadata.get("Elevation"),
    }
    canonical.attrs.update(
        {
            "source_file": source.as_posix(),
            "source": metadata.get("Source", "NSRDB (metadata not embedded in derived file)"),
            "location": location,
            "timezone": timezone,
            "native_resolution_seconds": resolution,
            "invalid_timestamp_rows": invalid_timestamp_rows,
            "duplicate_timestamps": duplicate_count,
            "provenance": "measured_or_satellite_derived_nsrdb_irradiance_weather",
            "interpolated": False,
            "raw_metadata": metadata,
        }
    )
    return canonical


def _resolve_nsrdb_root(root: str | Path) -> Path:
    path = Path(root).expanduser().resolve()
    nested = path / "NREL_NSRDB"
    return nested if nested.is_dir() else path


def load_nsrdb(
    root: str | Path,
    *,
    filename: str | None = None,
    mode: str = "prototype_15min",
) -> pd.DataFrame:
    """Load the configured primary NSRDB source.

    ``prototype_15min`` selects the repository's 2017--2019 15-minute file.
    ``verified_pasadena`` selects the official 2020 export whose embedded
    metadata identifies the Pasadena/Caltech coordinate; its native resolution
    is 30 minutes.  The loader never labels upsampled values as measurements.
    """

    base = _resolve_nsrdb_root(root)
    if filename:
        source = base / filename
    elif mode == "prototype_15min":
        source = base / "nsrdb_2017_2019_15min.csv"
    elif mode == "verified_pasadena":
        matches = sorted(base.glob("nsrdb-GOES-aggregated-*_30min.csv"))
        if not matches:
            matches = sorted(base.glob("nsrdb-GOES-*.csv"))
        if not matches:
            raise FileNotFoundError(f"no official Pasadena NSRDB CSV below {base}")
        source = matches[0]
    elif mode == "combined":
        source = base / "nsrdb_2017_2020_common_columns.csv"
    else:
        raise ValueError(f"unknown NSRDB mode: {mode!r}")
    if not source.is_file():
        raise FileNotFoundError(source)
    frame = read_nsrdb_csv(source)
    frame.attrs["selection_mode"] = mode
    if mode == "prototype_15min":
        frame.attrs["location_provenance"] = (
            "Pasadena/Caltech per repository provenance; coordinates are not embedded in this derived CSV"
        )
    elif mode == "verified_pasadena":
        frame.attrs["location_provenance"] = "embedded official NSRDB metadata"
    else:
        frame.attrs["location_provenance"] = "mixed derived repository file; inspect component provenance"
    return frame


def estimate_pv_available_kw(
    frame: pd.DataFrame,
    capacity_kw: float,
    *,
    performance_ratio: float = 1.0,
) -> pd.Series:
    """Derive a capacity-scaled PV-availability proxy from measured GHI.

    This output is explicitly derived, not a measured PV power series.  A
    performance ratio other than one is an assumption that callers must persist
    in scenario configuration.
    """

    if capacity_kw <= 0:
        raise ValueError("capacity_kw must be positive")
    if not 0 < performance_ratio <= 1:
        raise ValueError("performance_ratio must be in (0, 1]")
    if "ghi_w_m2" not in frame:
        raise ValueError("canonical NSRDB frame has no ghi_w_m2 column")
    ghi = pd.to_numeric(frame["ghi_w_m2"], errors="coerce").clip(lower=0)
    return (capacity_kw * performance_ratio * ghi / 1000.0).clip(lower=0, upper=capacity_kw)


def nsrdb_units() -> Mapping[str, str]:
    return {
        "ghi_w_m2": "W/m^2",
        "dni_w_m2": "W/m^2",
        "dhi_w_m2": "W/m^2",
        "air_temperature_c": "degree_C",
        "wind_speed_m_s": "m/s",
        "solar_zenith_deg": "degree",
    }
