"""Validate local raw datasets and any prepared scenario artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from objective3.data.acn_loader import (  # noqa: E402
    CANONICAL_SESSION_COLUMNS,
    discover_acn_files,
    load_acn_sessions,
)
from objective3.data.floating_pv_loader import (  # noqa: E402
    FLOATING_PV_ACQUIRED_STATUS,
    FLOATING_PV_DOI,
    FLOATING_PV_LICENSE,
    FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS,
    FLOATING_PV_PROVENANCE_FILENAME,
    discover_floating_pv_files,
    load_floating_pv,
)
from objective3.data.india_pv_loader import load_india_pv  # noqa: E402
from objective3.data.nsrdb_loader import load_nsrdb  # noqa: E402
from objective3.data.scenario_builder import MICROGRID_IDS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=ROOT)
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "results" / "intermediate" / "prepared")
    parser.add_argument("--require-floating-pv", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_inventory_hashes(repository: Path) -> int:
    path = repository / "results" / "final" / "dataset_inventory.csv"
    if not path.is_file():
        return 0
    inventory = pd.read_csv(path)
    checked = 0
    for row in inventory.itertuples(index=False):
        source = repository / "datasets" / row.path
        digest = _sha256_file(source)
        if digest != row.sha256:
            raise AssertionError(f"dataset hash changed: {row.path}")
        checked += 1
    return checked


def _validate_floating_pv(repository: Path, sources: list[Path]) -> dict[str, object]:
    provenance_path = (
        repository
        / "datasets"
        / "Floating_Solar_PV"
        / FLOATING_PV_PROVENANCE_FILENAME
    )
    if not provenance_path.is_file():
        raise AssertionError(f"floating-PV provenance metadata is missing: {provenance_path}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("doi") != FLOATING_PV_DOI:
        raise AssertionError("floating-PV provenance DOI mismatch")
    if provenance.get("license") != (
        "Creative Commons Attribution 4.0 International (CC BY 4.0)"
    ):
        raise AssertionError("floating-PV provenance license mismatch")
    listed_resources = provenance.get("resources", [])
    if not isinstance(listed_resources, list) or not listed_resources:
        raise AssertionError("floating-PV provenance resource list is missing")
    resources: dict[str, dict[str, object]] = {}
    for raw_resource in listed_resources:
        if not isinstance(raw_resource, dict):
            raise AssertionError("floating-PV provenance contains an invalid resource entry")
        relative = str(raw_resource.get("local_path", ""))
        if not relative or relative in resources:
            raise AssertionError("floating-PV provenance resource paths are missing or duplicated")
        resolved = (repository / relative).resolve()
        try:
            resolved.relative_to(repository)
        except ValueError as exc:
            raise AssertionError(
                f"floating-PV provenance resource escapes repository: {relative}"
            ) from exc
        if not resolved.is_file():
            raise AssertionError(f"floating-PV provenance resource is missing: {relative}")
        if raw_resource.get("modified") is not False:
            raise AssertionError(f"floating-PV resource is not marked unchanged: {relative}")
        if int(raw_resource.get("size_bytes", -1)) != resolved.stat().st_size:
            raise AssertionError(f"floating-PV provenance byte size mismatch: {relative}")
        if str(raw_resource.get("sha256", "")) != _sha256_file(resolved):
            raise AssertionError(f"floating-PV provenance SHA-256 mismatch: {relative}")
        resources[relative] = raw_resource
    for source in sources:
        relative = source.relative_to(repository).as_posix()
        resource = resources.get(relative)
        if resource is None:
            raise AssertionError(f"floating-PV provenance lacks {relative}")

    frame = load_floating_pv(repository, require_one_minute=False)
    if frame.attrs.get("publisher_schema_validated") is not True:
        raise AssertionError("floating-PV publisher schema was not validated")
    if frame.attrs.get("native_resolution_seconds") != 60:
        raise AssertionError("floating-PV raw wall-clock cadence is not one minute")
    usable_resolutions = frame.attrs.get("valid_ac_power_resolution_seconds")
    if not isinstance(usable_resolutions, dict) or not usable_resolutions:
        raise AssertionError("floating-PV usable AC-power cadence metadata is missing")
    if frame.attrs.get("interpolated") is not False:
        raise AssertionError("floating-PV data were marked interpolated")
    if frame.attrs.get("scored_control_run") is not False:
        raise AssertionError("floating-PV acquisition was mislabeled as a scored control run")
    if frame.attrs.get("utc_offset_not_encoded_in_raw") is not True:
        raise AssertionError("floating-PV raw UTC-offset limitation is not explicit")
    if frame.duplicated(["site_id", "timestamp"]).any():
        raise AssertionError("floating-PV canonical frame contains duplicate timestamps")
    if frame.empty or not frame["pv_power_kw"].between(0.0, 1500.0).all():
        raise AssertionError("floating-PV canonical power violates publisher AC rating")

    validation = provenance.get("validation", {})
    source_quality = frame.attrs["source_quality"][sources[0].name]
    expected = {
        "raw_data_rows": source_quality["input_rows"],
        "parse_failure_or_na_rows_dropped": source_quality[
            "parse_failure_or_na_rows_dropped"
        ],
        "identical_duplicate_timestamp_rows_dropped": source_quality[
            "identical_duplicate_timestamp_rows_dropped"
        ],
        "outside_publisher_ac_rating_envelope_rows_dropped": source_quality[
            "outside_publisher_ac_rating_envelope_rows_dropped"
        ],
        "canonical_ac_power_rows": len(frame),
        "native_wall_clock_modal_resolution_seconds": frame.attrs[
            "native_resolution_seconds"
        ],
        "canonical_valid_ac_power_modal_resolution_seconds": frame.attrs[
            "valid_ac_power_resolution_seconds"
        ]["FPV_Windsor_CA"],
    }
    for key, value in expected.items():
        if validation.get(key) != value:
            raise AssertionError(
                f"floating-PV provenance validation mismatch for {key}: "
                f"{validation.get(key)!r} != {value!r}"
            )
    if validation.get("used_in_scored_control_run") is not False:
        raise AssertionError("provenance must state that Windsor was not scored")
    if validation.get("one_minute_scheduling_experiment_run") is not False:
        raise AssertionError("provenance must not claim a one-minute scheduling run")
    if validation.get("status") != FLOATING_PV_ACQUIRED_STATUS:
        raise AssertionError("provenance overstates one-minute AC-power validation")
    if validation.get("one_minute_validation_status") != (
        FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS
    ):
        raise AssertionError("provenance must keep measured one-minute validation pending")
    usable_one_minute = bool(
        all(value == 60 for value in usable_resolutions.values())
    )
    if usable_one_minute:
        raise AssertionError(
            "provenance classifies this acquisition as a five-minute usable-power "
            "negative result, but the canonical cadence is now one minute"
        )
    return {
        "status": FLOATING_PV_ACQUIRED_STATUS,
        "one_minute_validation_status": FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS,
        "doi": FLOATING_PV_DOI,
        "license": FLOATING_PV_LICENSE,
        "source_files": [source.relative_to(repository).as_posix() for source in sources],
        "raw_size_bytes": sum(source.stat().st_size for source in sources),
        "raw_sha256": [
            resources[source.relative_to(repository).as_posix()]["sha256"]
            for source in sources
        ],
        "native_wall_clock_resolution_seconds": 60,
        "valid_ac_power_resolution_seconds": usable_resolutions,
        "usable_native_one_minute_ac_power_validated": False,
        "canonical_ac_power_rows": len(frame),
        "timezone": frame.attrs["timezone"],
        "utc_offset_not_encoded_in_raw": True,
        "used_in_scored_control_run": False,
        "one_minute_scheduling_experiment_run": False,
    }


def _validate_prepared(path: Path) -> int:
    sessions_path = path / "scenario_sessions.csv"
    ev_path = path / "scenario_ev.csv"
    pv_path = path / "scenario_pv.csv"
    metadata_path = path / "scenario_metadata.json"
    manifest_path = path / "prepared_artifact_manifest.json"
    if not sessions_path.is_file() and not ev_path.is_file() and not pv_path.is_file():
        return 0
    if any(
        not item.is_file()
        for item in (sessions_path, ev_path, pv_path, metadata_path, manifest_path)
    ):
        raise AssertionError("prepared scenario is incomplete")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("scenario_fingerprint_sha256") != metadata.get("fingerprint_sha256"):
        raise AssertionError("prepared manifest/scenario fingerprint mismatch")
    for name, expected in manifest.get("files_sha256", {}).items():
        source = path / str(name)
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise AssertionError(f"prepared artifact hash changed: {name}")
    sessions = pd.read_csv(sessions_path, parse_dates=["arrival", "departure"])
    ev = pd.read_csv(ev_path, parse_dates=["timestamp"])
    pv = pd.read_csv(pv_path, parse_dates=["timestamp"])
    missing = set(CANONICAL_SESSION_COLUMNS).union({"microgrid_id"}) - set(sessions)
    if missing:
        raise AssertionError(f"scenario sessions missing {sorted(missing)}")
    if set(ev) != {"timestamp", *MICROGRID_IDS}:
        raise AssertionError(f"scenario EV schema is {list(ev)}")
    if set(pv) != {"timestamp", *MICROGRID_IDS}:
        raise AssertionError(f"scenario PV schema is {list(pv)}")
    if not set(sessions["microgrid_id"]) <= set(MICROGRID_IDS):
        raise AssertionError("unknown microgrid ID in prepared sessions")
    if len(sessions) != int(metadata.get("included_session_count", -1)):
        raise AssertionError("prepared included-session count differs from scenario metadata")
    requested = float(pd.to_numeric(sessions["requested_energy_kwh"], errors="raise").sum())
    if not np.isclose(requested, float(metadata.get("requested_energy_kwh", np.nan)), atol=1e-8, rtol=0):
        raise AssertionError("prepared requested-energy denominator differs from scenario metadata")
    if metadata.get("forecast_training_target_realization_reuse") is not False:
        raise AssertionError("prepared scenario lacks the no-target-reuse causal audit flag")
    values = pv[list(MICROGRID_IDS)].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or (values < 0).any().any():
        raise AssertionError("scenario PV contains null/negative values")
    ev_values = ev[list(MICROGRID_IDS)].apply(pd.to_numeric, errors="coerce")
    if ev_values.isna().any().any() or (ev_values < 0).any().any():
        raise AssertionError("scenario EV contains null/negative values")
    return len(sessions)


def main() -> int:
    args = parse_args()
    repository = args.repository_root.resolve()
    datasets = repository / "datasets"

    discovered = discover_acn_files(datasets)
    sessions, issues = load_acn_sessions(datasets, return_issues=True)
    if len(discovered) != 300:
        raise AssertionError(f"expected 300 local ACN traces, found {len(discovered)}")
    if list(sessions.columns) != list(CANONICAL_SESSION_COLUMNS):
        raise AssertionError(f"canonical schema mismatch: {list(sessions.columns)}")
    if sessions["session_id"].duplicated().any():
        raise AssertionError("duplicate canonical session ID")
    numeric = sessions[["requested_energy_kwh", "observed_delivered_energy_kwh", "max_charging_kw"]]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all() or (numeric <= 0).any().any():
        raise AssertionError("canonical energy/power values must be finite and positive")
    if not np.allclose(
        sessions["requested_energy_kwh"], sessions["observed_delivered_energy_kwh"], atol=0, rtol=0
    ):
        raise AssertionError("ACN requested-energy proxy changed from measured delivered energy")
    if not (sessions["departure"] > sessions["arrival"]).all():
        raise AssertionError("canonical session with non-positive connection duration")

    nsrdb = load_nsrdb(datasets, mode="prototype_15min")
    if nsrdb.attrs["native_resolution_seconds"] != 900:
        raise AssertionError("prototype NSRDB file is not native 15-minute data")
    if nsrdb["timestamp"].duplicated().any() or nsrdb["ghi_w_m2"].isna().any():
        raise AssertionError("prototype NSRDB timestamp/GHI integrity failed")

    india = load_india_pv(datasets, split="both")
    if india.empty or india["timestamp"].isna().any():
        raise AssertionError("India external-validation data failed to load")
    if india.attrs.get("research_use") != "external_pv_forecasting_validation_only":
        raise AssertionError("India dataset research-use restriction missing")

    floating = discover_floating_pv_files(repository)
    if args.require_floating_pv and not floating:
        raise AssertionError("usable native one-minute floating-PV AC power is required but absent")
    floating_validation = (
        _validate_floating_pv(repository, floating)
        if floating
        else {
            "status": "official_floating_pv_file_absent",
            "one_minute_validation_status": FLOATING_PV_ONE_MINUTE_VALIDATION_STATUS,
            "usable_native_one_minute_ac_power_validated": False,
            "used_in_scored_control_run": False,
            "one_minute_scheduling_experiment_run": False,
        }
    )
    if args.require_floating_pv and not floating_validation.get(
        "usable_native_one_minute_ac_power_validated"
    ):
        usable = floating_validation.get("valid_ac_power_resolution_seconds", {})
        raise AssertionError(
            "usable native one-minute floating-PV AC power is required, but the "
            f"official acquired file has usable-power cadence {usable}; raw 60-second "
            "row timestamps alone do not satisfy this requirement"
        )
    hash_count = _validate_inventory_hashes(repository)
    prepared_count = _validate_prepared(args.prepared_dir.resolve())
    output = (
        args.output.resolve()
        if args.output
        else repository / "results" / "audit" / "dataset_validation.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema_version": "objective3.dataset-validation.v2",
                "status": "PASS_WITH_EXTERNAL_ONE_MINUTE_AC_POWER_PENDING",
                "scored_control_source": "NREL NSRDB native 15-minute prototype input",
                "scored_control_resolution_seconds": 900,
                "floating_pv": floating_validation,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"acn_discovered={len(discovered)}")
    print(f"acn_valid={len(sessions)}")
    print(f"acn_unusable={len(issues)}")
    print(f"nsrdb_rows={len(nsrdb)}")
    print(f"india_rows={len(india)}")
    print(f"floating_pv_status={floating_validation['status']}")
    print(
        "one_minute_validation_status="
        f"{floating_validation['one_minute_validation_status']}"
    )
    print(f"inventory_hashes_checked={hash_count}")
    print(f"prepared_sessions_checked={prepared_count}")
    print(f"validation_output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
