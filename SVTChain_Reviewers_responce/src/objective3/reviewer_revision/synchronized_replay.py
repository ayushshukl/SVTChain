"""Exploratory pairing of ACN session timestamps and an irradiance proxy.

Only observations ending before evaluation are eligible for training. ACN
sessions are aligned to full control slots in both periods. The solar CSV
has neither verified coordinates nor a verified clock. Its fixed UTC-8
interpretation is an assumption. This is a software replay on five logical
zones, with no claim of physical synchronization or co-location.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
import gzip
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import config_hash, load_config
from ..data.acn_loader import load_acn_sessions
from ..data.nsrdb_loader import load_nsrdb
from ..data.scenario_builder import MICROGRID_IDS, Scenario, scenario_fingerprint
from ..experiments import (
    CaseRunArtifacts,
    PreparedExperiment,
    run_matched_cases,
    train_forecasts,
)
from ..novelty_experiments import run_novelty_cases, train_probabilistic_forecasts
from ..paths import DATASETS, ROOT
from ..reproducibility import seed_everything
from ..scheduling.baselines import uncontrolled_profile
from ..scheduling.state import align_sessions_to_control_grid, sessions_from_frame


SCHEMA_VERSION = "objective3.reviewer.synchronized-replay.v2"


@dataclass
class NativeReplay(PreparedExperiment):
    native_history_sessions: pd.DataFrame
    native_history_excluded: pd.DataFrame
    scenario_trace: list = field(default_factory=list)



@dataclass(frozen=True)
class SynchronizedReplayArtifacts:
    prepared: NativeReplay
    c4: CaseRunArtifacts
    c10: CaseRunArtifacts
    forecast_coverage: pd.DataFrame
    probabilistic_coverage: pd.DataFrame
    point_selection: pd.DataFrame
    probabilistic_selection: pd.DataFrame
    conformal_calibration: pd.DataFrame


def _timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    result = pd.Timestamp(value)
    return (
        result.tz_localize("America/Los_Angeles")
        if result.tzinfo is None
        else result.tz_convert("America/Los_Angeles")
    )


def assign_logical_zones(sessions: pd.DataFrame) -> pd.DataFrame:
    """Assign native sessions to five deterministic logical charger zones.

    Round-robin assignment after stable arrival/session sorting avoids using
    future energy or duration as a grouping feature and guarantees that each
    zone is represented when at least five sessions are available.
    """

    required = {"session_id", "arrival", "departure"}
    missing = required.difference(sessions.columns)
    if missing:
        raise ValueError(f"session table lacks {sorted(missing)}")
    ordered = sessions.copy()
    ordered["arrival"] = pd.to_datetime(ordered["arrival"], errors="raise")
    ordered["departure"] = pd.to_datetime(ordered["departure"], errors="raise")
    ordered = ordered.sort_values(["arrival", "session_id"], kind="stable").reset_index(drop=True)
    if len(ordered) < len(MICROGRID_IDS):
        raise ValueError("at least five native sessions are required for five logical zones")
    ordered["microgrid_id"] = [MICROGRID_IDS[index % len(MICROGRID_IDS)] for index in range(len(ordered))]
    ordered["native_session_timestamp_preserved"] = True
    ordered["logical_zone_policy"] = "arrival_order_round_robin_without_energy_features"
    return ordered


def _native_pv_frame(
    nsrdb: pd.DataFrame,
    timeline: pd.DatetimeIndex,
    capacities: dict[str, float],
) -> pd.DataFrame:
    source = nsrdb.copy()
    source["timestamp"] = pd.to_datetime(source["timestamp"], errors="raise")
    local_index = pd.DatetimeIndex(source["timestamp"]).tz_convert("America/Los_Angeles")
    source = source.assign(timestamp=local_index).set_index("timestamp")
    selected = source.reindex(timeline)
    if selected["ghi_w_m2"].isna().any():
        missing = int(selected["ghi_w_m2"].isna().sum())
        raise ValueError(f"NSRDB lacks {missing} native timestamps in the synchronized window")
    result = pd.DataFrame({"timestamp": timeline})
    normalized = pd.to_numeric(selected["ghi_w_m2"], errors="raise").clip(lower=0.0, upper=1000.0) / 1000.0
    for microgrid in MICROGRID_IDS:
        result[microgrid] = normalized.to_numpy(float) * float(capacities[microgrid])
    result.attrs.update(
        {
            "provenance": "assumed_clock_unverified_location_ghi_capacity_scaled",
            "interpolated": False,
            "pv_power_classification": "derived_proxy_not_measured_ac_power",
            "native_timestamp_alignment": True,
        }
    )
    return result


def build_synchronized_prepared_experiment(
    *,
    seed: int | None = None,
    config: dict[str, object] | None = None,
) -> NativeReplay:
    """Build the native-timestamp reviewer replay without calendar rebasing."""

    cfg = dict(config or load_config("reviewer_revision_synchronized"))
    base = load_config("base")
    scenario_cfg = load_config("scenarios")
    resolved_seed = int(seed if seed is not None else base["project_seed"])
    start = _timestamp(str(cfg["window_start"]))
    end = _timestamp(str(cfg["window_end"]))
    slot_minutes = int(base["slot_minutes"])
    if end <= start:
        raise ValueError("synchronized replay end must be later than start")

    seed_everything(resolved_seed)
    canonical = load_acn_sessions(DATASETS)
    if not canonical["session_id"].is_unique:
        raise ValueError("duplicate ACN source session IDs")
    source_site = str(cfg["source_site"])
    arrivals = pd.to_datetime(canonical["arrival"], errors="raise")
    departures = pd.to_datetime(canonical["departure"], errors="raise")
    native = canonical.loc[
        canonical["source_site"].astype(str).eq(source_site)
        & arrivals.ge(start)
        & departures.le(end)
    ].copy()
    native = assign_logical_zones(native)
    aligned, excluded = align_sessions_to_control_grid(native, slot_minutes)
    if aligned.empty:
        raise ValueError("no control-grid-eligible native sessions in synchronized window")
    represented = set(aligned["microgrid_id"].astype(str))
    if represented != set(MICROGRID_IDS):
        raise ValueError(f"aligned native sessions do not represent every logical zone: {represented}")

    timeline = pd.date_range(start, end, freq=f"{slot_minutes}min", inclusive="left")
    nsrdb = load_nsrdb(DATASETS, mode="prototype_15min")
    capacities = {key: float(value) for key, value in scenario_cfg["pv_capacity_kw"].items()}
    pv = _native_pv_frame(nsrdb, timeline, capacities)
    actual_ev = uncontrolled_profile(
        sessions_from_frame(aligned), timeline, list(MICROGRID_IDS), slot_minutes
    )

    # A session must have ended before scoring, including its raw departure
    # time. The selection is based on the actual source calendar.
    history_days = int(load_config("forecasting")["ev_history_days"])
    history_start = start - pd.Timedelta(days=history_days)
    history_pool = canonical.loc[
        arrivals.ge(history_start) & departures.lt(start)
        & ~canonical["session_id"].isin(native["session_id"])
    ].copy()
    history, history_excluded = align_sessions_to_control_grid(
        assign_logical_zones(history_pool), slot_minutes
    )
    if history.empty or set(history_pool.session_id).intersection(native.session_id):
        raise ValueError("empty or overlapping historical ACN sources")
    history_times = pd.date_range(
        history_start, start, freq=f"{slot_minutes}min", inclusive="left"
    )
    historical_ev = uncontrolled_profile(
        sessions_from_frame(history), history_times, list(MICROGRID_IDS), slot_minutes
    )
    historical_pv = _native_pv_frame(
        nsrdb,
        pd.date_range(
            pd.Timestamp(nsrdb["timestamp"].min()).tz_convert("America/Los_Angeles"),
            start, freq=f"{slot_minutes}min", inclusive="left"
        ),
        capacities,
    )
    metadata = {
        "native_history_required": True,
        "history": {
            "rule": "raw arrival within history and raw departure strictly before window start",
            "control_grid_alignment": "arrival_ceiling_departure_floor",
            "ev_coverage_assumption": "unrecorded sessions contribute zero to the trace-defined load",
            "history_start": history_start.isoformat(),
            "history_end_exclusive": start.isoformat(),
            "latest_ev_departure": history["source_departure"].max().isoformat(),
            "latest_solar_timestamp": historical_pv["timestamp"].max().isoformat(),
            "solar_file_sha256": _sha256(DATASETS / "NREL_NSRDB/nsrdb_2017_2019_15min.csv"),
            "candidate_sessions": len(history_pool),
            "excluded_sessions": len(history_excluded),
            "included_sessions": len(history),
            "included_by_source": history.groupby("source_site").size().to_dict(),
            "days_with_included_arrivals": int(history["source_arrival"].dt.date.nunique()),
            "scored_id_overlap": len(set(history_pool.session_id).intersection(native.session_id)),
            "forecast_inputs": "same aligned EV sessions for point, quantile and structured forecasts",
            "history_source_ids_sha256": hashlib.sha256(
                json.dumps(sorted(history.session_id)).encode()
            ).hexdigest(),
        },
        "solar_clock_assumption": "UTC-08:00 fixed local standard time, unverified",
        "solar_location_verified": False,
        "source_timing_verified": False,
        "schema_version": SCHEMA_VERSION,
        "scenario_id": str(cfg["scenario_id"]),
        "seed": resolved_seed,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "resolution_minutes": slot_minutes,
        "source_site": source_site,
        "native_acn_session_timestamps_preserved": True,
        "native_nsrdb_timestamps_preserved": True,
        "calendar_bootstrap_used": False,
        "physical_colocation_claim": False,
        "hardware_in_the_loop_claim": False,
        "synchronization_scope": "exploratory timestamp pairing under an assumed solar clock",
        "logical_microgrid_scope": "scored sessions from one garage in five logical zones, prior ACN garages pooled for history",
        "pv_measurement_scope": "PV AC power is a capacity-scaled irradiance proxy",
        "requested_energy_basis": "ACN observed-delivery proxy",
        "included_session_count": int(len(aligned)),
        "excluded_session_count": int(len(excluded)),
        "requested_energy_kwh": float(aligned["requested_energy_kwh"].sum()),
        "pv_capacity_kw_by_mg": capacities,
    }
    metadata["fingerprint_sha256"] = scenario_fingerprint(aligned, pv, metadata, actual_ev)
    scenario = Scenario(
        scenario_id=str(cfg["scenario_id"]),
        seed=resolved_seed,
        start=start,
        end=end,
        resolution_minutes=slot_minutes,
        sessions=aligned.copy(),
        ev=actual_ev.copy(),
        pv=pv.copy(),
        metadata=metadata,
    )

    return NativeReplay(
        scenario, aligned, excluded, timeline, actual_ev, historical_pv,
        historical_ev, history, history_excluded
    )


def run_synchronized_replay(
    *,
    seed: int | None = None,
    config: dict[str, object] | None = None,
) -> SynchronizedReplayArtifacts:
    prepared = build_synchronized_prepared_experiment(seed=seed, config=config)
    print("R06 input audit", prepared.scenario.metadata["history"], flush=True)
    print("Training point forecasts", flush=True)
    point = train_forecasts(prepared, retain_bundles=False, isolated_workers=False)
    print("Training probabilistic forecasts", flush=True)
    probabilistic = train_probabilistic_forecasts(prepared)
    print("Running C4", flush=True)
    c4 = run_matched_cases(prepared, point, cases=("C4_PROPOSED",))
    print("Running C10", flush=True)
    c10 = run_novelty_cases(prepared, probabilistic, cases=("C10_DC_JOINT_RISK_P2P",))
    return SynchronizedReplayArtifacts(
        prepared=prepared,
        c4=c4,
        c10=c10,
        forecast_coverage=point.coverage,
        probabilistic_coverage=probabilistic.coverage,
        point_selection=point.selection,
        probabilistic_selection=probabilistic.selection,
        conformal_calibration=probabilistic.conformal_calibration,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_figure(intervals: pd.DataFrame, path: Path, title: str | None = None) -> None:
    frame = intervals.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["day"] = frame["timestamp"].dt.tz_convert("America/Los_Angeles").dt.tz_localize(None).dt.normalize()
    daily = frame.groupby(["case", "day"], as_index=False).agg(
        grid_import_kwh=("grid_import_kwh", "sum"),
        delivered_p2p_kwh=("p2p_delivered_kwh", "sum"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.8), sharex=True)
    for case, group in daily.groupby("case", sort=True):
        axes[0].plot(group["day"], group["grid_import_kwh"], marker="o", linewidth=1.4, label=case.split("_")[0])
        axes[1].plot(group["day"], group["delivered_p2p_kwh"], marker="o", linewidth=1.4, label=case.split("_")[0])
    axes[0].set_ylabel("Grid import (kWh/day)")
    axes[1].set_ylabel("Delivered P2P (kWh/day)")
    axes[1].set_xlabel("Pacific calendar date")
    axes[0].legend(frameon=False, ncol=2)
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle(title or "Exploratory ACN and solar pairing under an assumed solar clock")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    daily.to_csv(path.parent / "daily_local.csv", index=False)


def write_synchronized_replay_outputs(
    artifacts: SynchronizedReplayArtifacts,
    output_dir: str | Path | None = None,
) -> Path:
    target = Path(output_dir or ROOT / "results_reviewer_revision" / "synchronized_replay").resolve()
    target.mkdir(parents=True, exist_ok=True)
    intervals = pd.concat([artifacts.c4.intervals, artifacts.c10.intervals], ignore_index=True)
    sessions = pd.concat([artifacts.c4.sessions, artifacts.c10.sessions], ignore_index=True)
    metrics = pd.concat([artifacts.c4.metrics, artifacts.c10.metrics], ignore_index=True)
    network = pd.concat([artifacts.c4.network, artifacts.c10.network], ignore_index=True)
    settlement = pd.concat([artifacts.c4.settlement, artifacts.c10.settlement], ignore_index=True)
    runtime = pd.concat([artifacts.c4.runtime, artifacts.c10.runtime], ignore_index=True)

    files: dict[str, pd.DataFrame] = {
        "native_sessions.csv": artifacts.prepared.sessions,
        "scored_excluded.csv": artifacts.prepared.excluded_sessions,
        "history_sessions.csv": artifacts.prepared.native_history_sessions,
        "history_excluded.csv": artifacts.prepared.native_history_excluded,
        "history_ev_kw.csv.gz": artifacts.prepared.historical_ev_kw,
        "history_pv_kw.csv.gz": artifacts.prepared.historical_pv_kw,
        "native_ev_kw.csv": artifacts.prepared.actual_ev_kw,
        "point_selection.csv": artifacts.point_selection,
        "probabilistic_selection.csv": artifacts.probabilistic_selection,
        "conformal_calibration.csv": artifacts.conformal_calibration,
        "native_pv.csv": artifacts.prepared.scenario.pv,
        "case_interval_results.csv": intervals,
        "case_session_results.csv": sessions,
        "case_metrics.csv": metrics,
        "network_results.csv": network,
        "settlement_results.csv": settlement,
        "runtime.csv": runtime,
        "point_forecast_coverage.csv": artifacts.forecast_coverage,
        "probabilistic_coverage.csv": artifacts.probabilistic_coverage,
    }
    for name, frame in files.items():
        compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        frame.to_csv(target / name, index=False, compression=compression)
    # Save exactly the raw and aligned arrays used by the controller. The
    # metadata participates in the original hashes and must be kept as well.
    if not artifacts.prepared.scenario_trace:
        raise ValueError("R06 scenario trace was not captured")
    with gzip.GzipFile(target / "c10_scenario_inputs.jsonl.gz", "wb", mtime=0) as output:
        for origin, raw, aligned in artifacts.prepared.scenario_trace:
            record = {"timestamp": pd.Timestamp(origin).isoformat()}
            for label, scenarios in (("parent", raw), ("joint", aligned)):
                record[label] = {
                    "pv_kw": scenarios.pv_kw.tolist(),
                    "ev_kw": scenarios.ev_kw.tolist(),
                    "probabilities": scenarios.probabilities.tolist(),
                    "metadata": scenarios.metadata,
                    "sha256": scenarios.scenario_hash,
                }
            output.write((json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode())
    print(metrics[['case', 'grid_import_kwh', 'grid_energy_cost', 'peak_grid_kw', 'p2p_delivered_kwh']].to_string(index=False), flush=True)

    table_columns = [
        "case",
        "requested_kwh",
        "served_kwh",
        "reliability",
        "deadline_completion_rate",
        "grid_import_kwh",
        "grid_energy_cost",
        "peak_grid_kw",
        "p2p_delivered_kwh",
        "post_screen_violations",
        "interval_energy_balance_error_kwh",
    ]
    table = metrics.loc[:, [column for column in table_columns if column in metrics]].copy()
    table.to_csv(target / "Table_R06_Synchronized_Replay.csv", index=False)
    attributes = artifacts.prepared.scenario.metadata
    _write_figure(intervals, target / "Figure_R06_Synchronized_Replay.png", attributes.get("figure_title"))

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "scenario": artifacts.prepared.scenario.metadata,
        "config_sha256": config_hash(attributes.get("settings_file", "reviewer_revision_synchronized")),
        "claims": {
            "native_timestamp_alignment": True,
            "calendar_bootstrap_used": False,
            "hardware_in_the_loop": False,
            "co_metered_ev_and_pv": False,
            "verified_solar_location": bool(attributes.get("solar_location_verified")),
            "verified_solar_clock": bool(attributes.get("source_timing_verified")),
            "experimental_status": attributes.get("experimental_status", "exploratory_calendar_pairing"),
        },
    }
    (target / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )

    manifest_rows = []
    for path in sorted(target.iterdir(), key=lambda item: item.name.casefold()):
        if path.is_file() and path.name != "manifest.csv":
            manifest_rows.append(
                {"relative_path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
            )
    pd.DataFrame(manifest_rows).to_csv(target / "manifest.csv", index=False)
    return target


__all__ = [
    "SCHEMA_VERSION",
    "NativeReplay",
    "SynchronizedReplayArtifacts",
    "assign_logical_zones",
    "build_synchronized_prepared_experiment",
    "run_synchronized_replay",
    "write_synchronized_replay_outputs",
]

