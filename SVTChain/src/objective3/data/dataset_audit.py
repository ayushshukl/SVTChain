"""Exhaustive, hash-backed audit of every locally supplied dataset file."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .acn_loader import discover_acn_files, load_acn_sessions
from .floating_pv_loader import (
    FLOATING_PV_ACQUIRED_STATUS,
    FLOATING_PV_DOI,
    FLOATING_PV_LANDING_PAGE,
    OFFICIAL_SCHEMAS,
    load_floating_pv,
)


INVENTORY_COLUMNS = (
    "dataset",
    "path",
    "file_count",
    "dataset_file_count",
    "size_bytes",
    "format",
    "row_count",
    "columns",
    "units",
    "start_date",
    "end_date",
    "native_resolution_seconds",
    "missing_values",
    "missing_pct",
    "invalid_timestamps",
    "duplicate_timestamps",
    "data_gaps",
    "missing_intervals",
    "timezone",
    "source_location",
    "use_in_research",
    "provenance_label",
    "sha256",
    "status",
    "quality_notes",
)


@dataclass
class InventoryRecord:
    dataset: str
    path: str
    file_count: int
    dataset_file_count: int
    size_bytes: int
    format: str
    row_count: int | None = None
    columns: str = "[]"
    units: str = "{}"
    start_date: str = ""
    end_date: str = ""
    native_resolution_seconds: int | None = None
    missing_values: int | None = None
    missing_pct: float | None = None
    invalid_timestamps: int | None = None
    duplicate_timestamps: int | None = None
    data_gaps: int | None = None
    missing_intervals: int | None = None
    timezone: str = "unavailable"
    source_location: str = "unavailable"
    use_in_research: str = "support/provenance only"
    provenance_label: str = "provided_local_file"
    sha256: str = ""
    status: str = "ok"
    quality_notes: str = ""


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_name(relative: Path) -> str:
    first = relative.parts[0] if relative.parts else "unknown"
    return {
        "ACN-Data-Static": "ACN-Data Static",
        "NREL_NSRDB": "NREL NSRDB",
        "India_SolarPowerGeneration": "India Solar Power Generation",
        "Floating_Solar_PV": "Floating Solar PV",
    }.get(first, first)


def _source_fields(dataset: str, path: Path) -> tuple[str, str, str, str]:
    if dataset == "ACN-Data Static":
        site = path.parent.name if path.name.endswith(".csv.gz") else "Caltech collection"
        return (
            f"Caltech, California; behavior pool {site}",
            "canonical EV behavior/session pool",
            "measured_ev_charging_telemetry",
            "America/Los_Angeles (source timestamps carry UTC offsets)",
        )
    if dataset == "NREL NSRDB":
        if path.name.startswith("nsrdb-GOES-"):
            location = "Pasadena/Caltech, 34.13 N, 118.14 W (embedded metadata)"
        elif path.suffix.casefold() in {".csv", ".xls"}:
            location = "repository-labelled Pasadena/Caltech; coordinates absent from derived file"
        else:
            location = "Pasadena/Caltech query/support metadata"
        return (
            location,
            "primary prototype PV/weather source" if path.suffix.casefold() in {".csv", ".xls"} else "provenance/support",
            "nsrdb_satellite_irradiance_weather_or_derived_local_copy",
            "fixed local standard time UTC-08:00 for tabular NSRDB files",
        )
    if dataset == "India Solar Power Generation":
        return (
            "two solar plants in India; exact coordinates unavailable in local documentation",
            "external PV forecasting/generalization validation only",
            "measured_plant_data_with_source_engineered_features",
            "Asia/Kolkata assumed from source country; CSV has naive timestamps",
        )
    if dataset == "Floating Solar PV":
        if path.name.casefold() in OFFICIAL_SCHEMAS:
            schema = OFFICIAL_SCHEMAS[path.name.casefold()]
            return (
                f"{schema.location}; publisher site {schema.site_id}",
                "official site-file acquisition and usable-power cadence audit only; not used in the scored control run",
                "official_oedi_one_minute_timestamped_site_file_ac_power_cadence_negative_result",
                f"{schema.timezone}; publisher-local wall clock, UTC offset absent from raw fields",
            )
        return (
            "OEDI DOI 10.25984/2441306 publisher support metadata",
            "provenance/support only",
            "official_oedi_publisher_metadata",
            "not applicable",
        )
    return ("unavailable", "support/provenance only", "provided_local_file", "unavailable")


def _unit_map(columns: Iterable[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in columns:
        column = str(value)
        lower = column.casefold()
        unit = None
        if "(kwh)" in lower or "yield" in lower:
            unit = "kWh/source cumulative-yield unit"
        elif "(kw)" in lower or lower in {"dc_power", "ac_power", "powergeneration"}:
            unit = "kW/source power unit"
        elif "(a)" in lower:
            unit = "A"
        elif "(v)" in lower:
            unit = "V"
        elif lower in {"ghi", "dni", "dhi"} or "irradiation" in lower:
            unit = "W/m^2 or source irradiation unit"
        elif "temperature" in lower or lower == "dew point":
            unit = "degree C"
        elif "wind speed" in lower:
            unit = "m/s"
        elif "zenith" in lower:
            unit = "degree"
        elif lower == "pressure":
            unit = "mbar"
        elif "humidity" in lower:
            unit = "%"
        if unit:
            result[column] = unit
    return result


def _timestamp_from_frame(frame: pd.DataFrame, dataset: str) -> pd.Series | None:
    if frame.empty:
        return None
    if dataset == "ACN-Data Static":
        return pd.to_datetime(frame.iloc[:, 0], errors="coerce", utc=True)
    if dataset == "NREL NSRDB" and {"Year", "Month", "Day", "Hour", "Minute"}.issubset(frame):
        return pd.to_datetime(
            {
                "year": pd.to_numeric(frame["Year"], errors="coerce"),
                "month": pd.to_numeric(frame["Month"], errors="coerce"),
                "day": pd.to_numeric(frame["Day"], errors="coerce"),
                "hour": pd.to_numeric(frame["Hour"], errors="coerce"),
                "minute": pd.to_numeric(frame["Minute"], errors="coerce"),
            },
            errors="coerce",
        )
    for candidate in ("timestamp", "Timestamp", "Time", "DATE_TIME", "DateTime"):
        if candidate in frame:
            return pd.to_datetime(
                frame[candidate],
                errors="coerce",
                dayfirst=dataset == "India Solar Power Generation",
            )
    return None


def _resolution_and_gaps(timestamps: pd.Series | None) -> tuple[int | None, int | None, int | None]:
    if timestamps is None:
        return None, None, None
    valid = pd.DatetimeIndex(timestamps.dropna()).unique().sort_values()
    if len(valid) < 2:
        return None, 0, 0
    deltas = pd.Series(valid[1:] - valid[:-1]).dt.total_seconds()
    deltas = deltas[deltas > 0]
    if deltas.empty:
        return None, 0, 0
    mode = deltas.mode()
    native = int(mode.iloc[0] if not mode.empty else deltas.median())
    if native <= 0:
        return None, 0, 0
    gap_mask = deltas > native * 1.5
    gaps = int(gap_mask.sum())
    missing = int(sum(max(0, round(float(delta) / native) - 1) for delta in deltas[gap_mask]))
    return native, gaps, missing


def _frame_metrics(frame: pd.DataFrame, dataset: str) -> dict[str, Any]:
    timestamps = _timestamp_from_frame(frame, dataset)
    valid_timestamps = timestamps.dropna() if timestamps is not None else None
    native, gaps, missing_intervals = _resolution_and_gaps(timestamps)
    missing_values = int(frame.isna().sum().sum())
    cells = int(frame.shape[0] * frame.shape[1])
    return {
        "row_count": int(len(frame)),
        "columns": json.dumps([str(column) for column in frame.columns], ensure_ascii=False),
        "units": json.dumps(_unit_map(frame.columns), sort_keys=True),
        "start_date": "" if valid_timestamps is None or valid_timestamps.empty else pd.Timestamp(valid_timestamps.min()).isoformat(),
        "end_date": "" if valid_timestamps is None or valid_timestamps.empty else pd.Timestamp(valid_timestamps.max()).isoformat(),
        "native_resolution_seconds": native,
        "missing_values": missing_values,
        "missing_pct": round(100.0 * missing_values / cells, 8) if cells else None,
        "invalid_timestamps": int(timestamps.isna().sum()) if timestamps is not None else None,
        "duplicate_timestamps": int(timestamps.dropna().duplicated().sum()) if timestamps is not None else None,
        "data_gaps": gaps,
        "missing_intervals": missing_intervals,
    }


def _read_csv(path: Path, dataset: str) -> pd.DataFrame:
    if dataset == "NREL NSRDB":
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            first = handle.readline().strip().split(",")
        skiprows = 2 if first and first[0] == "Source" else 0
        return pd.read_csv(path, skiprows=skiprows, low_memory=False)
    return pd.read_csv(path, compression="infer", low_memory=False)


def _audit_file(path: Path, datasets_root: Path, dataset_file_count: int) -> InventoryRecord:
    relative = path.relative_to(datasets_root)
    dataset = _dataset_name(relative)
    location, use, provenance, timezone = _source_fields(dataset, path)
    suffixes = "".join(path.suffixes).casefold()
    file_format = suffixes.lstrip(".") or "no_extension"
    record = InventoryRecord(
        dataset=dataset,
        path=relative.as_posix(),
        file_count=1,
        dataset_file_count=dataset_file_count,
        size_bytes=path.stat().st_size,
        format=file_format,
        source_location=location,
        use_in_research=use,
        provenance_label=provenance,
        timezone=timezone,
        sha256=sha256_file(path),
    )
    try:
        if path.name.startswith("._") or "__MACOSX" in relative.parts:
            data = path.read_bytes()
            record.row_count = data.count(b"\n") + int(bool(data))
            record.status = "non_data_os_metadata"
            record.quality_notes = "macOS resource-fork artifact; excluded from research data"
        elif path.stat().st_size == 0:
            record.status = "unavailable_empty"
            record.row_count = 0
            record.quality_notes = "empty file; not usable as data"
        elif dataset == "Floating Solar PV" and path.name.casefold() in OFFICIAL_SCHEMAS:
            # Audit the official source even when it does not satisfy the
            # stricter usable-one-minute-AC-power requirement.
            frame = load_floating_pv(path, require_one_minute=False)
            schema = OFFICIAL_SCHEMAS[path.name.casefold()]
            quality = frame.attrs["source_quality"][path.name]
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                raw_columns = next(csv.reader(handle))
            record.row_count = int(quality["input_rows"])
            record.columns = json.dumps(raw_columns, ensure_ascii=False)
            record.units = json.dumps(
                {
                    schema.day_column: "YYYYDDD publisher-local calendar day",
                    schema.hour_column: "HH:MM:SS publisher-local wall time",
                    schema.ac_power_column: schema.ac_power_unit,
                },
                sort_keys=True,
            )
            record.start_date = str(quality["raw_start_local_wall_time"])
            record.end_date = str(quality["raw_end_local_wall_time"])
            record.native_resolution_seconds = int(
                quality["native_wall_clock_resolution_seconds"]
            )
            record.missing_values = int(quality["parse_failure_or_na_rows_dropped"])
            record.missing_pct = round(
                100.0 * record.missing_values / record.row_count, 8
            )
            record.invalid_timestamps = int(quality["invalid_timestamp_rows"])
            record.duplicate_timestamps = int(
                quality["identical_duplicate_timestamp_rows_dropped"]
            )
            record.data_gaps = int(quality["raw_data_gaps"])
            record.missing_intervals = int(quality["raw_missing_intervals"])
            record.status = FLOATING_PV_ACQUIRED_STATUS
            valid_resolution = frame.attrs["valid_ac_power_resolution_seconds"][
                schema.site_id
            ]
            record.quality_notes = (
                f"strict DAY+HOUR/{schema.ac_power_column} adapter; raw wide CSV read in "
                f"selected-column chunks; identical duplicate rows removed="
                f"{quality['identical_duplicate_timestamp_rows_dropped']}; "
                f"outside publisher AC-rating envelope [0,{schema.ac_rating_kw:g}] kW="
                f"{quality['outside_publisher_ac_rating_envelope_rows_dropped']}; "
                f"usable AC-power modal cadence={valid_resolution}s, so measured one-minute "
                "AC-power validation remains PENDING_EXTERNAL; publisher defines no sentinel "
                "codes; raw UTC offset is absent; no one-minute scheduling run claimed"
            )
        elif suffixes.endswith(".csv.gz") or path.suffix.casefold() in {".csv", ".xls"}:
            frame = _read_csv(path, dataset)
            for key, value in _frame_metrics(frame, dataset).items():
                setattr(record, key, value)
            if dataset == "ACN-Data Static":
                energy_column = "Energy Delivered (kWh)"
                usable_energy = (
                    pd.to_numeric(frame[energy_column], errors="coerce").dropna()
                    if energy_column in frame
                    else pd.Series(dtype=float)
                )
                if usable_energy.empty or float(usable_energy.max()) <= 0:
                    record.status = "excluded_data_quality"
                    record.quality_notes = (
                        "no positive delivered-energy value; structurally readable but excluded from canonical sessions"
                    )
                else:
                    record.quality_notes = (
                        "irregular event telemetry; null pilot/voltage/power fields are common and audited, not imputed"
                    )
            elif dataset == "India Solar Power Generation":
                record.quality_notes = (
                    "duplicate timestamps represent simultaneous inverter rows; aggregate by plant before forecasting"
                )
            elif dataset == "NREL NSRDB" and path.name == "nsrdb_2017_2020_common_columns.csv":
                record.quality_notes = "derived combined file contains mixed 15- and 30-minute native components"
        elif path.suffix.casefold() == ".zip":
            member_frames: list[pd.DataFrame] = []
            with zipfile.ZipFile(path) as archive:
                members = sorted(
                    member
                    for member in archive.namelist()
                    if member.casefold().endswith(".csv")
                    and "__macosx/" not in member.casefold()
                    and not Path(member).name.startswith("._")
                )
                for member in members:
                    with archive.open(member) as handle:
                        member_frames.append(pd.read_csv(handle, low_memory=False))
            if not member_frames:
                raise ValueError("ZIP contains no CSV member")
            frame = pd.concat(member_frames, ignore_index=True)
            for key, value in _frame_metrics(frame, dataset).items():
                setattr(record, key, value)
            record.format = "zip(csv)"
            record.quality_notes = f"archive members audited: {len(member_frames)}"
        elif path.suffix.casefold() == ".json":
            with path.open("r", encoding="utf-8-sig") as handle:
                value = json.load(handle)
            if isinstance(value, list):
                record.row_count = len(value)
            elif isinstance(value, dict):
                record.row_count = len(value.get("outputs", value))
                record.columns = json.dumps(sorted(value.keys()))
            else:
                record.row_count = 1
            record.status = "support_metadata"
        elif path.suffix.casefold() in {".md", ".txt", ".py", ".xlsx"}:
            data = path.read_bytes()
            record.row_count = data.count(b"\n") + int(bool(data))
            record.status = "support_documentation" if path.suffix.casefold() != ".py" else "support_code"
        else:
            record.status = "unrecognized_support_file"
    except (OSError, EOFError, UnicodeError, ValueError, pd.errors.ParserError, zipfile.BadZipFile) as exc:
        record.status = "unusable"
        record.quality_notes = f"{type(exc).__name__}: {exc}"
    return record


def audit_datasets(repository_root: str | Path) -> pd.DataFrame:
    """Audit every file below each supplied dataset directory."""

    repository = Path(repository_root).expanduser().resolve()
    datasets_root = repository / "datasets"
    if not datasets_root.is_dir():
        raise FileNotFoundError(datasets_root)
    files = sorted(
        (
            path
            for path in datasets_root.rglob("*")
            if path.is_file() and path.name != "DATASET_MANIFEST.md"
        ),
        key=lambda path: path.relative_to(datasets_root).as_posix().casefold(),
    )
    counts: dict[str, int] = {}
    for path in files:
        dataset = _dataset_name(path.relative_to(datasets_root))
        counts[dataset] = counts.get(dataset, 0) + 1
    records = [_audit_file(path, datasets_root, counts[_dataset_name(path.relative_to(datasets_root))]) for path in files]
    inventory = pd.DataFrame([asdict(record) for record in records], columns=INVENTORY_COLUMNS)
    for column in (
        "file_count",
        "dataset_file_count",
        "size_bytes",
        "row_count",
        "native_resolution_seconds",
        "missing_values",
        "invalid_timestamps",
        "duplicate_timestamps",
        "data_gaps",
        "missing_intervals",
    ):
        inventory[column] = pd.array(inventory[column], dtype="Int64")
    inventory = inventory.sort_values(["dataset", "path"], kind="stable").reset_index(drop=True)
    return inventory


def _fmt_int(value: Any) -> str:
    return "unavailable" if pd.isna(value) else f"{int(value):,}"


def _summary_temporal_bound(
    group: pd.DataFrame,
    column: str,
    *,
    earliest: bool,
) -> str:
    """Summarize a bound without inventing UTC offsets for naive source time."""

    parsed: list[tuple[Any, pd.Timestamp]] = []
    for index, raw in group[column].items():
        text = str(raw).strip()
        if not text or text.casefold() in {"nan", "nat", "none"}:
            continue
        try:
            timestamp = pd.Timestamp(text)
        except (TypeError, ValueError, OverflowError):
            continue
        if pd.isna(timestamp):
            continue
        parsed.append((index, timestamp))
    if not parsed:
        return "unavailable"

    awareness = [
        timestamp.tzinfo is not None and timestamp.utcoffset() is not None
        for _, timestamp in parsed
    ]
    if all(awareness):
        comparable = [timestamp.tz_convert("UTC") for _, timestamp in parsed]
        bound = min(comparable) if earliest else max(comparable)
        return bound.isoformat()
    if any(awareness):
        return "not comparable (mixed offset-aware and naive local timestamps)"

    comparable = [timestamp for _, timestamp in parsed]
    bound = min(comparable) if earliest else max(comparable)
    timezone_labels = sorted(
        {
            str(group.at[index, "timezone"]).strip()
            for index, _ in parsed
            if str(group.at[index, "timezone"]).strip().casefold()
            not in {"", "nan", "none", "unavailable", "not applicable"}
        }
    )
    timezone_note = (
        "; timezone metadata: " + " | ".join(timezone_labels)
        if timezone_labels
        else "; timezone metadata unavailable"
    )
    return f"{bound.isoformat()} (naive local wall time{timezone_note})"


def render_dataset_audit(repository_root: str | Path, inventory: pd.DataFrame) -> str:
    repository = Path(repository_root).resolve()
    acn_root = repository / "datasets" / "ACN-Data-Static"
    sessions, issues = load_acn_sessions(acn_root, return_issues=True)
    trace_files = discover_acn_files(acn_root)
    table_lines = [
        "| Dataset | Files | Tabular rows (archives included) | Earliest | Latest | Unusable |",
        "|---|---:|---:|---|---|---:|",
    ]
    for dataset, group in inventory.groupby("dataset", sort=True):
        rows = pd.to_numeric(group["row_count"], errors="coerce").fillna(0).sum()
        earliest = _summary_temporal_bound(group, "start_date", earliest=True)
        latest = _summary_temporal_bound(group, "end_date", earliest=False)
        unusable = int(
            group["status"].isin(["unusable", "unavailable_empty", "excluded_data_quality"]).sum()
        )
        table_lines.append(
            f"| {dataset} | {len(group):,} | {int(rows):,} | {earliest} | {latest} | {unusable} |"
        )

    issue_lines = (
        [f"- `{issue.source_file}` — {issue.reason}" for issue in issues]
        if issues
        else ["- None."]
    )
    floating_inventory = inventory.loc[
        inventory["dataset"].astype(str).eq("Floating Solar PV")
    ]
    audited_floating = floating_inventory.loc[
        floating_inventory["status"].astype(str).eq(
            FLOATING_PV_ACQUIRED_STATUS
        )
    ]
    provenance_path = repository / "datasets" / "Floating_Solar_PV" / "PROVENANCE.json"
    provenance_payload: dict[str, Any] = {}
    if provenance_path.is_file():
        try:
            provenance_payload = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            provenance_payload = {}
    if not audited_floating.empty:
        validation = provenance_payload.get("validation", {})
        raw = audited_floating.iloc[0]
        floating_status = (
            "Official one-minute-row Windsor site file acquired unchanged, but usable "
            "in-envelope INVACP has a five-minute modal cadence. Measured one-minute "
            "AC-power validation remains PENDING_EXTERNAL, and no one-minute scheduling "
            "experiment was run."
        )
        floating_detail = f"""
- Official raw file: `{raw['path']}` ({_fmt_int(raw['size_bytes'])} bytes; SHA-256 `{raw['sha256']}`).
- Raw publisher-local coverage: `{raw['start_date']}` through `{raw['end_date']}`; timezone metadata `America/Los_Angeles`. DAY/HOUR do not encode a UTC offset, so timestamps remain naive local wall clock and DST offset ambiguity is not guessed.
- Raw file-row timestamp cadence: **{_fmt_int(raw['native_resolution_seconds'])} seconds**. Strict canonical AC-power rows after parse, duplicate, and publisher-rating-envelope checks: **{_fmt_int(validation.get('canonical_ac_power_rows'))}**; their modal cadence is **{_fmt_int(validation.get('canonical_valid_ac_power_modal_resolution_seconds'))} seconds**. Thus the nominal one-minute file resolution does not establish usable measured one-minute AC power.
- Exact identical duplicate timestamp rows removed: **{_fmt_int(validation.get('identical_duplicate_timestamp_rows_dropped'))}**. Conflicting duplicate power values fail validation.
- The publisher metadata defines no numeric sentinel codes. No code is invented. Values outside the publisher-backed `[0, 1500] kW` Windsor AC-rating envelope are excluded from the canonical frame and counted (**{_fmt_int(validation.get('outside_publisher_ac_rating_envelope_rows_dropped'))}**), while the raw CSV remains byte-for-byte unchanged.
- Candidate screening: official metadata/range samples for Orlando, Altamonte, and Oakville are recorded in `datasets/Floating_Solar_PV/PROVENANCE.json`; none supplied enough publisher-backed evidence to justify another multi-hundred-megabyte acquisition or a strict usable-60-second mapping.
- Research scope: acquisition/schema/cadence audit only. All scored scheduling/control evidence remains the configured native **15-minute NSRDB** experiment; no one-minute scheduling result or validation is claimed.
"""
    else:
        floating_status = "Absent. Usable native one-minute floating-PV AC-power acquisition remains pending data."
        floating_detail = f"""
Acquisition procedure:

1. Open {FLOATING_PV_LANDING_PAGE} and review the publisher's current license and metadata.
2. Download the original native-resolution files without transforming them.
3. Store unchanged files under `datasets/Floating_Solar_PV/raw/` and record retrieval date/license.
4. Re-run the audit and validation scripts; verify the usable in-envelope AC-power channel itself has a modal cadence of exactly 60 seconds. Raw row cadence alone is insufficient.
5. Keep any 15/30-minute-to-one-minute interpolation labelled `interpolated_interface_test_only_not_measured`; never use it as final one-minute evidence.
"""
    return f"""# Objective 3 Dataset Audit

This audit is generated from local files by `python scripts/00_audit_repository.py`. Each inventory row contains the exact file SHA-256, byte size, parse status, row/column information where applicable, timestamp quality, units where discoverable, source/location, and research use. No dataset value is synthesized by the audit.

## Inventory summary

{chr(10).join(table_lines)}

The machine-readable exhaustive inventory is `results/final/dataset_inventory.csv`. It has one row per supplied file; `dataset_file_count` repeats the group count to make group completeness checkable.

## ACN-Data Static

- Discovered compressed traces: **{len(trace_files):,}** (five Caltech location folders, 60 each).
- Canonical usable sessions: **{len(sessions):,}**.
- Unusable session traces: **{len(issues):,}**.
- Canonical fields: `{', '.join(sessions.columns)}`.
- Provenance: measured EV charging behavior. The five folders are behavior pools, **not** five synchronized or electrically connected microgrids.
- Energy limitation: the static traces do not expose a separate user-requested energy field. `requested_energy_kwh` is therefore a derived matched-comparison proxy equal to `observed_delivered_energy_kwh`; it is not a measured user request.
- Power limitation: reported power, voltage, and pilot fields are frequently null. The loader preserves them, then derives power from measured current/voltage or positive cumulative-meter increments only when needed. It does not interpolate telemetry.

Unusable session details:

{chr(10).join(issue_lines)}

## NREL NSRDB

- `nsrdb_2017_2019_15min.csv` is the native 15-minute prototype input used by the configurable 15-minute path.
- The official 2020 `nsrdb-GOES-...30min.csv` embeds location metadata for 34.13 N, 118.14 W (Pasadena/Caltech) and fixed UTC-08:00 local-standard time.
- The derived 2017–2019 file does not embed coordinates; its Pasadena/Caltech identity depends on repository provenance and should not be presented as independently verified from that CSV alone.
- `nsrdb_2017_2020_common_columns.csv` combines 15-minute and 30-minute components. It is not uniformly native 15-minute data.
- NSRDB irradiance/weather may be converted to a **derived** capacity-scaled PV availability series. It is not direct PV power measurement.

## India Solar Power Generation

- Training and test rows represent simultaneous inverter observations, so duplicate timestamps are expected. Plant-level forecasting must aggregate by timestamp and plant.
- Local timestamps are naive. The loader localizes them to `Asia/Kolkata` based on the documented country; exact plant coordinates are unavailable locally.
- This source is restricted to external PV forecasting/generalization analysis. It is not physically aligned with ACN and is not the operational microgrid PV trace.

## Floating Solar PV DOI {FLOATING_PV_DOI}

Status: **{floating_status}**

{floating_detail}

## Quality interpretation

- `missing_values` counts all null cells. ACN null sensor channels are common and do not alone invalidate a session if timestamps and cumulative delivered energy are usable.
- `duplicate_timestamps` is computed within each file after parsing the time field. India duplicates reflect parallel inverters; other duplicates require review.
- `data_gaps` counts timestamp deltas greater than 1.5 times the modal native cadence, and `missing_intervals` estimates skipped modal intervals. For event-driven ACN telemetry, these describe irregular sampling rather than automatically proving data loss.
- A SHA-256 identifies local bytes only. It is not an IPFS CID and is never labelled as one.

## Strict comparison rule

Only sessions with arrival and departure completely inside the scored window are eligible for matched C0–C6 comparison. Every case must use an identical canonical session table and must satisfy `requested_energy = served_energy + unmet_energy` within configured tolerance.
"""


def write_dataset_audit(
    repository_root: str | Path,
    *,
    inventory_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> tuple[Path, Path, pd.DataFrame]:
    repository = Path(repository_root).expanduser().resolve()
    inventory_output = Path(inventory_path) if inventory_path else repository / "results" / "final" / "dataset_inventory.csv"
    report_output = Path(report_path) if report_path else repository / "docs" / "DATASET_AUDIT.md"
    inventory = audit_datasets(repository)
    inventory_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(inventory_output, index=False, lineterminator="\n")
    report_output.write_text(render_dataset_audit(repository, inventory), encoding="utf-8", newline="\n")
    return inventory_output, report_output, inventory
