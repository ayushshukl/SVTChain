"""Robust loader for the static ACN charging-session traces.

ACN telemetry is measured EV behavior.  The files do not contain a separate
user-requested energy field, so the canonical ``requested_energy_kwh`` is a
documented *derived comparison proxy* equal to the observed delivered energy.
It must not be described as a directly measured user request.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, overload

import numpy as np
import pandas as pd


ACN_TIMEZONE = "America/Los_Angeles"
CANONICAL_SESSION_COLUMNS = (
    "session_id",
    "source_site",
    "arrival",
    "departure",
    "requested_energy_kwh",
    "observed_delivered_energy_kwh",
    "max_charging_kw",
    "timezone",
    "source_file",
)


class ACNSessionParseError(ValueError):
    """Raised when an ACN trace cannot yield a scientifically usable session."""


@dataclass(frozen=True)
class ACNLoadIssue:
    source_file: str
    reason: str


def _normalise_root(root: str | Path) -> Path:
    path = Path(root).expanduser().resolve()
    if path.is_file():
        return path.parent
    candidates = (
        path / "ACN-Data-Static" / "time series data" / "caltech",
        path / "time series data" / "caltech",
        path / "caltech",
        path,
    )
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.rglob("*.csv.gz")):
            return candidate
    return path


def discover_acn_files(root: str | Path) -> list[Path]:
    """Return all ACN ``.csv.gz`` traces in stable path order."""

    base = _normalise_root(root)
    return sorted(
        (path for path in base.rglob("*.csv.gz") if path.is_file()),
        key=lambda path: path.as_posix().casefold(),
    )


def _numeric(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[name], errors="coerce").astype("float64")


def _find_time_column(frame: pd.DataFrame) -> str:
    aliases = {
        "timestamp",
        "time",
        "datetime",
        "date_time",
        "unnamed: 0",
    }
    for column in frame.columns:
        if str(column).strip().casefold() in aliases:
            return str(column)
    if len(frame.columns):
        return str(frame.columns[0])
    raise ACNSessionParseError("trace has no columns")


def _relative_source(path: Path, root: str | Path | None) -> str:
    if root is not None:
        root_path = Path(root).expanduser().resolve()
        try:
            return path.resolve().relative_to(root_path).as_posix()
        except ValueError:
            pass
    parts = path.resolve().parts
    if "datasets" in parts:
        index = parts.index("datasets")
        return Path(*parts[index:]).as_posix()
    return path.name


def load_acn_trace(path: str | Path) -> pd.DataFrame:
    """Load one trace and expose measured and derived power separately.

    ``power_kw`` uses the reported power first, then measured current/voltage,
    and finally the positive change in the cumulative energy meter.  No
    interpolation or arbitrary power clipping is performed.
    """

    source = Path(path)
    try:
        raw = pd.read_csv(source, compression="gzip", low_memory=False)
    except (OSError, EOFError, pd.errors.EmptyDataError) as exc:
        raise ACNSessionParseError(f"unreadable gzip/CSV: {exc}") from exc
    if raw.empty:
        raise ACNSessionParseError("trace contains no rows")

    time_column = _find_time_column(raw)
    timestamp = pd.to_datetime(raw[time_column], errors="coerce", utc=True)
    invalid_timestamps = int(timestamp.isna().sum())
    frame = pd.DataFrame(
        {
            "timestamp_utc": timestamp,
            "charging_current_a": _numeric(raw, "Charging Current (A)"),
            "actual_pilot_a": _numeric(raw, "Actual Pilot (A)"),
            "voltage_v": _numeric(raw, "Voltage (V)"),
            "charging_state": raw.get(
                "Charging State", pd.Series(pd.NA, index=raw.index, dtype="string")
            ).astype("string"),
            "cumulative_energy_kwh": _numeric(raw, "Energy Delivered (kWh)"),
            "measured_power_kw": _numeric(raw, "Power (kW)"),
        }
    )
    frame = (
        frame.dropna(subset=["timestamp_utc"])
        .sort_values("timestamp_utc", kind="stable")
        .drop_duplicates("timestamp_utc", keep="last")
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ACNSessionParseError("trace has no valid timestamps")
    if frame["cumulative_energy_kwh"].notna().sum() == 0:
        raise ACNSessionParseError("Energy Delivered (kWh) is absent or entirely null")

    electrical = frame["charging_current_a"] * frame["voltage_v"] / 1000.0
    elapsed_hours = frame["timestamp_utc"].diff().dt.total_seconds() / 3600.0
    energy_delta = frame["cumulative_energy_kwh"].diff()
    meter_delta_power = energy_delta.where(energy_delta >= 0) / elapsed_hours.where(
        elapsed_hours > 0
    )
    electrical = electrical.where(electrical >= 0)
    measured = frame["measured_power_kw"].where(frame["measured_power_kw"] >= 0)
    meter_delta_power = meter_delta_power.where(meter_delta_power >= 0)

    frame["electrical_power_kw"] = electrical
    frame["energy_delta_power_kw"] = meter_delta_power
    frame["power_kw"] = measured.combine_first(electrical).combine_first(meter_delta_power)
    frame["power_source"] = np.select(
        [measured.notna(), measured.isna() & electrical.notna(), frame["power_kw"].notna()],
        ["measured_power", "derived_current_voltage", "derived_energy_delta"],
        default="unavailable",
    )
    frame["timestamp"] = frame["timestamp_utc"].dt.tz_convert(ACN_TIMEZONE)
    frame.attrs.update(
        {
            "source_file": source.as_posix(),
            "invalid_timestamp_rows": invalid_timestamps,
            "provenance": "measured_acn_telemetry",
            "power_priority": "reported, current*voltage, cumulative-energy delta",
        }
    )
    return frame


def _canonical_session(path: Path, trace: pd.DataFrame, root: str | Path | None) -> dict:
    arrival = trace["timestamp"].min()
    departure = trace["timestamp"].max()
    if pd.isna(arrival) or pd.isna(departure) or departure <= arrival:
        raise ACNSessionParseError("departure is not later than arrival")

    energy = trace["cumulative_energy_kwh"].dropna()
    energy = energy[np.isfinite(energy)]
    if energy.empty:
        raise ACNSessionParseError("no finite delivered-energy measurement")
    # ACN defines this column as cumulative energy delivered within the session.
    # Some traces reset to zero in their final UNPLUGGED record, hence max rather
    # than last is the measured delivered-energy statistic.
    delivered = float(energy.max())
    if delivered <= 0:
        raise ACNSessionParseError("non-positive delivered energy")

    positive_power = trace.loc[trace["power_kw"] > 0, "power_kw"].dropna()
    duration_hours = (departure.tz_convert("UTC") - arrival.tz_convert("UTC")).total_seconds() / 3600
    average_required_kw = delivered / duration_hours if duration_hours > 0 else np.nan
    if positive_power.empty and not np.isfinite(average_required_kw):
        raise ACNSessionParseError("charging-power limit cannot be derived")
    # The high quantile is resistant to isolated meter-delta spikes.  The mean
    # required power is a lower physical bound for delivering the observed energy
    # within the measured connection duration.
    observed_high_kw = float(positive_power.quantile(0.99)) if not positive_power.empty else 0.0
    max_charging_kw = float(max(observed_high_kw, average_required_kw))
    if not np.isfinite(max_charging_kw) or max_charging_kw <= 0:
        raise ACNSessionParseError("derived max charging power is non-positive")

    site = path.parent.name
    stem = path.name[: -len(".csv.gz")] if path.name.endswith(".csv.gz") else path.stem
    return {
        "session_id": f"{site}:{stem}",
        "source_site": site,
        "arrival": arrival,
        "departure": departure,
        # No separate requested-energy field exists in ACN-Data Static.  Equality
        # makes a reproducible canonical denominator without inventing demand.
        "requested_energy_kwh": delivered,
        "observed_delivered_energy_kwh": delivered,
        "max_charging_kw": max_charging_kw,
        "timezone": ACN_TIMEZONE,
        "source_file": _relative_source(path, root),
    }


@overload
def load_acn_sessions(
    root: str | Path, *, strict: bool = False, return_issues: bool = False
) -> pd.DataFrame: ...


@overload
def load_acn_sessions(
    root: str | Path, *, strict: bool = False, return_issues: bool = True
) -> tuple[pd.DataFrame, list[ACNLoadIssue]]: ...


def load_acn_sessions(
    root: str | Path, *, strict: bool = False, return_issues: bool = False
) -> pd.DataFrame | tuple[pd.DataFrame, list[ACNLoadIssue]]:
    """Build the canonical table from every discovered ACN trace.

    The default behavior records unusable files and continues.  ``strict=True``
    instead raises on the first unusable trace.  Load issues and provenance are
    also stored in ``DataFrame.attrs``.
    """

    files = discover_acn_files(root)
    if not files:
        raise FileNotFoundError(f"no ACN .csv.gz traces found below {Path(root)}")

    records: list[dict] = []
    issues: list[ACNLoadIssue] = []
    for path in files:
        try:
            records.append(_canonical_session(path, load_acn_trace(path), root))
        except (ACNSessionParseError, ValueError, TypeError) as exc:
            issue = ACNLoadIssue(_relative_source(path, root), str(exc))
            issues.append(issue)
            if strict:
                raise ACNSessionParseError(f"{issue.source_file}: {issue.reason}") from exc

    frame = pd.DataFrame.from_records(records, columns=CANONICAL_SESSION_COLUMNS)
    if frame.empty:
        raise ACNSessionParseError("none of the discovered ACN traces produced a valid session")
    frame = frame.sort_values(["arrival", "source_site", "session_id"], kind="stable").reset_index(
        drop=True
    )
    if frame["session_id"].duplicated().any():
        duplicates = frame.loc[frame["session_id"].duplicated(), "session_id"].tolist()
        raise ACNSessionParseError(f"duplicate canonical session IDs: {duplicates[:3]}")
    frame.attrs.update(
        {
            "provenance": "measured_acn_behavior_pool",
            "requested_energy_basis": "derived_proxy_equal_to_observed_delivered_energy",
            "physical_synchronization": "not_assumed",
            "discovered_file_count": len(files),
            "valid_session_count": len(frame),
            "load_issues": [issue.__dict__ for issue in issues],
        }
    )
    if return_issues:
        return frame, issues
    return frame


def iter_acn_traces(root: str | Path) -> Iterable[tuple[Path, pd.DataFrame]]:
    """Yield valid traces without silently swallowing parse failures."""

    for path in discover_acn_files(root):
        yield path, load_acn_trace(path)
