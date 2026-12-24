"""Strict adapter for official OEDI one-minute-timestamped floating-PV data.

The raw files are intentionally preserved unchanged.  Only the documented
``DAY``/``HOUR`` timestamp fields and site-specific AC-power channel are read,
in bounded chunks, into a compact canonical frame.  Numeric logger values are
not guessed to be sentinels: the publisher workbook defines no sentinel codes.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FLOATING_PV_DOI = "10.25984/2441306"
FLOATING_PV_LANDING_PAGE = "https://doi.org/10.25984/2441306"
FLOATING_PV_SUBMISSION_PAGE = "https://data.openei.org/submissions/6179"
FLOATING_PV_LICENSE = "CC BY 4.0"
FLOATING_PV_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
FLOATING_PV_PROVENANCE_FILENAME = "PROVENANCE.json"
FLOATING_PV_ACQUIRED_STATUS = (
    "official_one_minute_site_file_acquired_but_usable_ac_power_is_five_minute"
)
FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS = "PENDING_EXTERNAL"


@dataclass(frozen=True)
class OfficialFloatingPVSchema:
    """Publisher-defined schema fields needed for a canonical PV-power trace."""

    publisher_filename: str
    site_id: str
    day_column: str
    hour_column: str
    ac_power_column: str
    ac_power_unit: str
    timezone: str
    location: str
    dc_rating_kw: float
    ac_rating_kw: float


WINDSOR_SCHEMA = OfficialFloatingPVSchema(
    publisher_filename="FPV_Windsor_CA_data.csv",
    site_id="FPV_Windsor_CA",
    day_column="DAY",
    hour_column="HOUR",
    ac_power_column="INVACP",
    ac_power_unit="kW",
    timezone="America/Los_Angeles",
    location="Windsor, California, USA",
    dc_rating_kw=1785.24,
    ac_rating_kw=1500.0,
)

OFFICIAL_SCHEMAS = {
    WINDSOR_SCHEMA.publisher_filename.casefold(): WINDSOR_SCHEMA,
}


class FloatingPVUnavailableError(FileNotFoundError):
    """Raised when a genuine local floating-PV data file is required but absent."""


def acquisition_instructions(repository_root: str | Path) -> str:
    destination = Path(repository_root).resolve() / "datasets" / "Floating_Solar_PV" / "raw"
    return f"""Usable native one-minute floating-PV AC-power data are not present in this repository.

1. Open {FLOATING_PV_SUBMISSION_PAGE} (DOI {FLOATING_PV_DOI}).
2. Review the publisher's {FLOATING_PV_LICENSE} terms and metadata workbook.
3. Download an original native-resolution site CSV without transforming it.
4. Preserve the downloaded bytes under: {destination}
5. Record the official URL, retrieval date, byte size, license, and SHA-256 in
   datasets/Floating_Solar_PV/{FLOATING_PV_PROVENANCE_FILENAME}.
6. Run `python scripts/00_audit_repository.py` and
   `python scripts/02_validate_datasets.py --require-floating-pv`.

The publisher's nominal file resolution is not enough: validation requires the
usable, in-rating AC-power channel itself to have a 60-second modal cadence.
Acquisition does not itself constitute a one-minute scheduling experiment.  The
scored control run remains separately configured.
"""


def discover_floating_pv_files(root: str | Path) -> list[Path]:
    """Return only locally present raw files with a verified schema mapping."""

    base = Path(root).expanduser().resolve()
    search_roots = (
        base / "datasets" / "Floating_Solar_PV" / "raw",
        base / "Floating_Solar_PV" / "raw",
        base,
    )
    candidates: list[Path] = []
    seen: set[Path] = set()
    for search_root in search_roots:
        if not search_root.is_dir():
            continue
        for path in search_root.rglob("*.csv"):
            resolved = path.resolve()
            if (
                resolved not in seen
                and path.name.casefold() in OFFICIAL_SCHEMAS
            ):
                candidates.append(resolved)
                seen.add(resolved)
    return sorted(candidates, key=lambda path: path.as_posix().casefold())


def _raw_header(path: Path) -> tuple[str, ...]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        try:
            header = next(csv.reader(handle))
        except StopIteration as exc:
            raise ValueError(f"{path}: floating-PV file is empty") from exc
    if len(header) != len(set(header)):
        raise ValueError(f"{path}: duplicate raw column names are not permitted")
    return tuple(header)


def _parse_timestamp(day: pd.Series, hour: pd.Series) -> pd.Series:
    day_text = day.astype("string").str.strip()
    hour_text = hour.astype("string").str.strip()
    valid_day = day_text.str.fullmatch(r"\d{7}", na=False)
    valid_hour = hour_text.str.fullmatch(
        r"(?:(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d|24:00:00)",
        na=False,
    )
    dates = pd.to_datetime(day_text.where(valid_day), format="%Y%j", errors="coerce")
    times = pd.to_timedelta(hour_text.where(valid_hour), errors="coerce")
    return dates + times


def _load_official_source(
    source: Path,
    schema: OfficialFloatingPVSchema,
    *,
    chunk_rows: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    header = _raw_header(source)
    required = {schema.day_column, schema.hour_column, schema.ac_power_column}
    missing = required - set(header)
    if missing:
        raise ValueError(
            f"{source}: official {schema.site_id} schema is missing {sorted(missing)}"
        )

    parts: list[pd.DataFrame] = []
    input_rows = 0
    rejected_rows = 0
    invalid_timestamp_rows = 0
    invalid_ac_power_rows = 0
    selected = [schema.day_column, schema.hour_column, schema.ac_power_column]
    for raw in pd.read_csv(
        source,
        usecols=selected,
        dtype={column: "string" for column in selected},
        chunksize=chunk_rows,
        low_memory=False,
    ):
        input_rows += len(raw)
        timestamp = _parse_timestamp(raw[schema.day_column], raw[schema.hour_column])
        power = pd.to_numeric(raw[schema.ac_power_column], errors="coerce")
        timestamp_valid = timestamp.notna()
        power_valid = power.notna() & np.isfinite(power)
        invalid_timestamp_rows += int((~timestamp_valid).sum())
        invalid_ac_power_rows += int((~power_valid).sum())
        parseable = timestamp_valid & power_valid
        rejected_rows += int((~parseable).sum())
        if parseable.any():
            parts.append(
                pd.DataFrame(
                    {
                        "timestamp": timestamp.loc[parseable].reset_index(drop=True),
                        "pv_power_kw": power.loc[parseable].astype(float).reset_index(drop=True),
                    }
                )
            )
    if not parts:
        raise ValueError(f"{source}: no parseable DAY/HOUR/{schema.ac_power_column} rows")

    current = pd.concat(parts, ignore_index=True)
    # DAY/HOUR encode publisher-local wall time but no UTC offset.  The raw
    # fall-back transition contains only one 01:00 hour, so attaching either
    # PDT or PST would invent information.  Preserve naive wall time and carry
    # the publisher timezone explicitly in frame metadata.
    duplicates = current.duplicated("timestamp", keep=False)
    if duplicates.any():
        distinct = current.loc[duplicates].groupby("timestamp", sort=False)[
            "pv_power_kw"
        ].nunique(dropna=False)
        conflicts = distinct[distinct > 1]
        if len(conflicts):
            examples = ", ".join(str(value) for value in conflicts.index[:3])
            raise ValueError(
                f"{source}: conflicting AC-power values at duplicate timestamps: {examples}"
            )
    before_deduplication = len(current)
    current = current.drop_duplicates("timestamp", keep="first")
    identical_duplicates = before_deduplication - len(current)
    raw_deltas = current["timestamp"].sort_values().diff().dt.total_seconds().dropna()
    raw_positive = raw_deltas[raw_deltas > 0]
    raw_resolution_seconds = (
        int(raw_positive.mode().iloc[0]) if not raw_positive.empty else None
    )
    raw_gap_mask = raw_positive > 90
    raw_data_gaps = int(raw_gap_mask.sum())
    raw_missing_intervals = int(
        sum(
            max(0, round(float(delta) / 60.0) - 1)
            for delta in raw_positive.loc[raw_gap_mask]
        )
    )
    if not current["timestamp"].dt.second.eq(0).all():
        raise ValueError(f"{source}: publisher minute timestamps contain nonzero seconds")
    raw_start_local_wall_time = current["timestamp"].min().isoformat()
    raw_end_local_wall_time = current["timestamp"].max().isoformat()
    within_ac_rating = current["pv_power_kw"].between(0.0, schema.ac_rating_kw)
    outside_ac_rating = int((~within_ac_rating).sum())
    current = current.loc[within_ac_rating].copy()
    if current.empty:
        raise ValueError(
            f"{source}: no AC-power rows remain inside the publisher rating envelope "
            f"[0, {schema.ac_rating_kw:g}] kW"
        )
    current.insert(
        1,
        "site_id",
        pd.Series(schema.site_id, index=current.index, dtype="category"),
    )
    current = current.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return current, {
        "input_rows": input_rows,
        "parse_failure_or_na_rows_dropped": rejected_rows,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "invalid_ac_power_rows": invalid_ac_power_rows,
        "identical_duplicate_timestamp_rows_dropped": identical_duplicates,
        "outside_publisher_ac_rating_envelope_rows_dropped": outside_ac_rating,
        "native_wall_clock_resolution_seconds": raw_resolution_seconds,
        "raw_start_local_wall_time": raw_start_local_wall_time,
        "raw_end_local_wall_time": raw_end_local_wall_time,
        "raw_data_gaps": raw_data_gaps,
        "raw_missing_intervals": raw_missing_intervals,
    }


def load_floating_pv(
    path_or_root: str | Path,
    *,
    require_one_minute: bool = True,
    timezone: str | None = None,
    chunk_rows: int = 100_000,
) -> pd.DataFrame:
    """Load official OEDI raw data into ``timestamp/site_id/pv_power_kw``.

    The wide source is never materialized.  Exact identical timestamp/power
    duplicates are collapsed; conflicting duplicates fail closed.  Only
    parse-failure/NA rows are removed.  The publisher metadata defines no
    sentinel codes, so none are assumed; finite values outside the documented
    site AC-rating envelope are excluded under that physical rule instead.
    """

    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    supplied = Path(path_or_root).expanduser().resolve()
    if supplied.is_file():
        sources = [supplied]
    else:
        sources = discover_floating_pv_files(supplied)
        if not sources:
            raise FloatingPVUnavailableError(acquisition_instructions(supplied))

    parts: list[pd.DataFrame] = []
    source_resolutions: dict[str, int | None] = {}
    valid_power_resolutions: dict[str, int | None] = {}
    source_quality: dict[str, dict[str, object]] = {}
    schemas: list[OfficialFloatingPVSchema] = []
    for source in sources:
        schema = OFFICIAL_SCHEMAS.get(source.name.casefold())
        if schema is None:
            raise ValueError(
                f"{source}: no publisher-verified floating-PV schema mapping exists"
            )
        if timezone is not None and timezone != schema.timezone:
            raise ValueError(
                f"{source}: publisher timezone is {schema.timezone}, not {timezone}"
            )
        current, quality = _load_official_source(
            source,
            schema,
            chunk_rows=chunk_rows,
        )
        resolution_seconds = quality["native_wall_clock_resolution_seconds"]
        deltas = current["timestamp"].diff().dt.total_seconds().dropna()
        positive = deltas[deltas > 0]
        valid_power_resolution = int(positive.mode().iloc[0]) if not positive.empty else None
        quality["usable_ac_power_modal_resolution_seconds"] = valid_power_resolution
        if require_one_minute and valid_power_resolution != 60:
            raise ValueError(
                f"{source} site {schema.site_id!r}: usable in-rating AC-power modal "
                f"resolution is {valid_power_resolution!r} seconds, not one minute "
                f"(raw publisher-local row cadence is {resolution_seconds!r} seconds)"
            )
        source_resolutions[schema.site_id] = resolution_seconds
        valid_power_resolutions[schema.site_id] = valid_power_resolution
        source_quality[source.name] = quality
        schemas.append(schema)
        parts.append(current)

    result = pd.concat(parts, ignore_index=True)
    duplicate_keys = result.duplicated(["site_id", "timestamp"], keep=False)
    if duplicate_keys.any():
        raise ValueError("duplicate site/timestamp records occur across floating-PV files")
    result = result.sort_values(["site_id", "timestamp"], kind="stable").reset_index(drop=True)
    unique_resolutions = {value for value in source_resolutions.values() if value is not None}
    native_resolution = next(iter(unique_resolutions)) if len(unique_resolutions) == 1 else None
    usable_one_minute_ac_power = bool(
        valid_power_resolutions
        and all(value == 60 for value in valid_power_resolutions.values())
    )
    result.attrs.update(
        {
            "source_files": [source.as_posix() for source in sources],
            "source_doi": FLOATING_PV_DOI,
            "source_submission_page": FLOATING_PV_SUBMISSION_PAGE,
            "publisher_schema_validated": True,
            # ``native_resolution_seconds`` is retained for compatibility and
            # means raw publisher-local row cadence.  It is deliberately not
            # used to certify measured one-minute AC power.
            "native_resolution_seconds": native_resolution,
            "raw_row_resolution_seconds": native_resolution,
            "site_resolution_seconds": source_resolutions,
            "valid_ac_power_resolution_seconds": valid_power_resolutions,
            "usable_native_one_minute_ac_power_validated": usable_one_minute_ac_power,
            "one_minute_validation_status": (
                "DATASET_VALIDATED_NOT_SCHEDULING_EXPERIMENT"
                if usable_one_minute_ac_power
                else FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS
            ),
            "site_ids": sorted(result["site_id"].astype(str).unique()),
            "power_channels": {
                schema.site_id: schema.ac_power_column for schema in schemas
            },
            "power_unit": "kW",
            "publisher_ac_rating_envelope_kw": {
                schema.site_id: [0.0, schema.ac_rating_kw] for schema in schemas
            },
            "source_quality": source_quality,
            "provenance": (
                "official_oedi_one_minute_timestamped_site_file_with_"
                "publisher_envelope_filtered_ac_power"
            ),
            "research_use": (
                "dataset_acquisition_and_usable_power_cadence_audit_only_"
                "not_scored_control_run"
            ),
            "scored_control_run": False,
            "interpolated": False,
            "timezone": schemas[0].timezone if len({s.timezone for s in schemas}) == 1 else None,
            "timestamp_is_timezone_aware": False,
            "utc_offset_not_encoded_in_raw": True,
            "dst_ambiguity_policy": "publisher_local_wall_clock_preserved_without_invented_utc_offset",
            "publisher_sentinel_definition": "not_provided_no_sentinel_codes_assumed",
        }
    )
    return result
