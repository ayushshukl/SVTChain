#!/usr/bin/env python3
"""Compute multi-seed matched-day statistics for primary C1 versus C4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_hash, load_config
from objective3.evaluation.statistics import paired_comparison
from objective3.paths import INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import sha256_file, tree_hash, write_json


CASE_A = "C1_REACTIVE_P2P"
CASE_B = "C4_PROPOSED"
PAIRED_METRICS = (
    "grid_import_kwh",
    "grid_energy_cost",
    "pv_utilization",
    "curtailment_kwh",
    "peak_grid_kw",
    "p2p_delivered_kwh",
    "reliability",
    "deadline_completion_rate",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INTERMEDIATE)
    parser.add_argument(
        "--stress-dir",
        type=Path,
        default=INTERMEDIATE / "stress",
        help="multi-seed stress root; the unperturbed normal run from each seed is required",
    )
    parser.add_argument("--output", type=Path, default=INTERMEDIATE / "statistical_comparison.csv")
    parser.add_argument("--units-output", type=Path, default=INTERMEDIATE / "paired_daily_units.csv")
    parser.add_argument("--force", action="store_true")
    return parser


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"required result file is empty: {path}") from exc


def _as_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().casefold() in {"true", "1", "yes", "pass"}


def _daily_units(intervals: pd.DataFrame, sessions: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    base = load_config("base")
    timezone = str(base["timezone"])
    slot_hours = float(base["slot_minutes"]) / 60.0
    cases = {CASE_A, CASE_B}
    intervals = intervals.loc[intervals["case"].isin(cases)].copy()
    sessions = sessions.loc[sessions["case"].isin(cases)].copy()
    metrics = metrics.loc[metrics["case"].isin(cases)].copy()
    if set(intervals["case"]) != cases or set(sessions["case"]) != cases:
        raise ValueError("Both C1 and C4 interval/session outputs are required")
    for frame in (intervals, sessions, metrics):
        if "seed" not in frame:
            raise ValueError("paired statistical inputs require a seed column")
        if "scenario_id" not in frame:
            raise ValueError("paired statistical inputs require a scenario_id column")

    timestamp = pd.to_datetime(intervals["timestamp"], utc=True).dt.tz_convert(timezone)
    intervals["matched_day"] = timestamp.dt.strftime("%Y-%m-%d")
    hours = timestamp.dt.hour.to_numpy()
    tariff = np.where((hours >= 16) & (hours < 21), 0.28, np.where((hours >= 8) & (hours < 16), 0.18, 0.12))
    intervals["grid_energy_cost"] = pd.to_numeric(intervals["grid_import_kwh"]) * tariff
    group_columns = ["seed", "scenario_id", "case", "matched_day"]
    sum_columns = [
        column
        for column in (
            "scheduled_kwh", "pv_available_kwh", "pv_used_kwh", "pv_curtailment_kwh",
            "grid_import_kwh", "p2p_sent_kwh", "p2p_delivered_kwh", "grid_energy_cost",
        )
        if column in intervals
    ]
    energy = intervals.groupby(group_columns, as_index=False)[sum_columns].sum()
    if "pv_curtailment_kwh" in energy:
        energy["curtailment_kwh"] = energy["pv_curtailment_kwh"]
    per_timestamp = intervals.groupby(group_columns + ["timestamp"], as_index=False)["grid_import_kwh"].sum()
    peaks = per_timestamp.groupby(group_columns, as_index=False)["grid_import_kwh"].max()
    peaks["peak_grid_kw"] = peaks.pop("grid_import_kwh") / slot_hours
    energy = energy.merge(peaks, on=group_columns, validate="one_to_one")
    energy["pv_utilization"] = pd.to_numeric(energy.get("pv_used_kwh", 0.0)) / np.maximum(
        pd.to_numeric(energy.get("pv_available_kwh", 0.0)), 1e-12
    )

    departure = pd.to_datetime(sessions["departure"], utc=True).dt.tz_convert(timezone)
    sessions["matched_day"] = departure.dt.strftime("%Y-%m-%d")
    service = sessions.groupby(group_columns, as_index=False).agg(
        requested_kwh=("requested_energy_kwh", "sum"),
        served_kwh=("served_energy_kwh", "sum"),
        unmet_kwh=("unmet_energy_kwh", "sum"),
        deadline_completion_rate=("deadline_complete", "mean"),
        session_count=("session_id", "count"),
    )
    service["reliability"] = service["served_kwh"] / np.maximum(service["requested_kwh"], 1e-12)
    daily = energy.merge(service, on=group_columns, how="left", validate="one_to_one")
    for column in ("requested_kwh", "served_kwh", "unmet_kwh", "session_count"):
        daily[column] = daily[column].fillna(0.0)
    daily.loc[daily["requested_kwh"] <= 1e-12, ["reliability", "deadline_completion_rate"]] = np.nan

    feasibility = metrics[["seed", "scenario_id", "case", "feasible_gate"]].copy()
    feasibility["case_feasible_gate"] = feasibility.pop("feasible_gate").map(_as_bool)
    daily = daily.merge(feasibility, on=["seed", "scenario_id", "case"], how="left", validate="many_to_one")
    daily["data_classification"] = "derived_matched_day_statistical_unit"

    demand = daily.pivot_table(
        index=["seed", "scenario_id", "matched_day"], columns="case", values="requested_kwh", aggfunc="sum"
    )
    paired_demand = demand.dropna(subset=[CASE_A, CASE_B])
    if not paired_demand.empty and float((paired_demand[CASE_A] - paired_demand[CASE_B]).abs().max()) > 1e-8:
        raise AssertionError("C1 and C4 daily requested EV energy differ")
    return daily.sort_values(group_columns, kind="stable").reset_index(drop=True)


def _ci95(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    sem = stats.sem(values)
    if not np.isfinite(sem) or sem == 0:
        mean = float(np.mean(values))
        return mean, mean
    low, high = stats.t.interval(0.95, len(values) - 1, loc=np.mean(values), scale=sem)
    return float(low), float(high)


def _add_descriptives(comparison: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    units = ["seed", "scenario_id", "matched_day"]
    configured_seeds = {int(seed) for seed in load_config("base")["scenario_seeds"]}
    for index, row in comparison.iterrows():
        metric = str(row["metric"])
        a = daily.loc[daily["case"] == CASE_A, units + [metric]].rename(columns={metric: "a"})
        b = daily.loc[daily["case"] == CASE_B, units + [metric]].rename(columns={metric: "b"})
        paired = a.merge(b, on=units, how="inner").dropna(subset=["a", "b"])
        paired_seeds = set(pd.to_numeric(paired["seed"], errors="raise").astype(int))
        comparison.at[index, "distinct_seed_count"] = len(paired_seeds)
        comparison.at[index, "distinct_scenario_count"] = int(
            paired["scenario_id"].nunique()
        )
        comparison.at[index, "configured_seed_count"] = len(configured_seeds)
        comparison.at[index, "configured_seed_coverage_complete"] = (
            paired_seeds == configured_seeds
        )
        for label in ("a", "b"):
            values = paired[label].to_numpy(float)
            low, high = _ci95(values)
            comparison.at[index, f"{label}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            comparison.at[index, f"{label}_median"] = float(np.median(values)) if len(values) else np.nan
            comparison.at[index, f"{label}_ci95_low"] = low
            comparison.at[index, f"{label}_ci95_high"] = high
    valid = comparison.loc[comparison["wilcoxon_p"].notna()].sort_values("wilcoxon_p")
    adjusted_running = 0.0
    adjusted: dict[int, float] = {}
    count = len(valid)
    for rank, (index, row) in enumerate(valid.iterrows()):
        candidate = min(1.0, float(row["wilcoxon_p"]) * (count - rank))
        adjusted_running = max(adjusted_running, candidate)
        adjusted[index] = adjusted_running
    comparison["holm_adjusted_p"] = [adjusted.get(index, np.nan) for index in comparison.index]
    comparison["significant_after_holm"] = comparison["holm_adjusted_p"] <= 0.05
    feasibility = daily.groupby("case")["case_feasible_gate"].all().to_dict()
    eligible = bool(feasibility.get(CASE_A, False) and feasibility.get(CASE_B, False))
    comparison["comparison_feasibility_gate"] = eligible
    comparison["claim_eligibility"] = "ELIGIBLE" if eligible else "INELIGIBLE_ONE_OR_MORE_CASE_GATES_FAILED"
    comparison["statistical_unit"] = "matched_day_within_scenario_and_seed"
    comparison["data_classification"] = "derived_paired_statistical_result"
    comparison["replicate_scope"] = "unperturbed_normal_stress_scenario_across_configured_seeds"
    return comparison


def _normal_replicate_directories(stress_dir: Path) -> list[Path]:
    directories = sorted(
        path.parent
        for path in stress_dir.glob("seed_*/normal/case_interval_results.csv")
    )
    if not directories:
        raise FileNotFoundError(
            f"no multi-seed unperturbed normal stress runs were found under {stress_dir}"
        )
    return directories


def _replicate_inputs(
    stress_dir: Path,
    *,
    expected_seeds: set[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]]:
    if expected_seeds is None:
        expected_seeds = {int(seed) for seed in load_config("base")["scenario_seeds"]}
    if len(expected_seeds) < 2:
        raise ValueError("the configured matched-seed design requires at least two seeds")
    directories = _normal_replicate_directories(stress_dir)
    interval_parts: list[pd.DataFrame] = []
    session_parts: list[pd.DataFrame] = []
    metric_parts: list[pd.DataFrame] = []
    observed_directories: dict[int, Path] = {}
    expected_config_hash = config_hash(
        "base", "scenarios", "forecasting", "scheduler", "market", "network"
    )
    expected_source_hash = tree_hash((ROOT / "src" / "objective3").rglob("*.py"))
    expected_entrypoint_hash = sha256_file(ROOT / "scripts" / "11_run_stress_tests.py")
    scheduler_config = load_config("scheduler")
    expected_stress_parameters = {
        "name": "normal",
        "pv_scale": 1.0,
        "ev_scale": 1.0,
        "cloud_drop": False,
        "arrival_burst": False,
        "early_departure_minutes": 0,
        "grid_limit_scale": 1.0,
        "exchange_limit_scale": 1.0,
        "branch_limit_scale": 1.0,
        "line_outage": False,
        "outage_branch_id": "L23",
        "rapid_ramp": False,
    }
    expected_run_config = {
        "scheduler_grid_limit_kw_per_mg": float(
            scheduler_config["grid_limit_kw_per_mg"]
        ),
        "scheduler_exchange_limit_kw_per_mg": float(
            scheduler_config["exchange_limit_kw_per_mg"]
        ),
        "reference_branch_limit_scale": 1.0,
        "reference_outaged_branch_ids": [],
    }
    expected_days: int | None = None
    for directory in directories:
        metadata_path = directory / "stress_run_metadata.json"
        if not metadata_path.is_file():
            raise ValueError(f"normal replicate lacks stress metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        required_metadata = {
            "schema_version",
            "seed",
            "stress_name",
            "evaluation_days",
            "cases",
            "config_sha256",
            "source_tree_sha256",
            "entrypoint_sha256",
            "stress_parameters",
            "matched_case_run_config",
            "scenario_id",
            "scenario_fingerprint_sha256",
            "data_classification",
        }
        missing_metadata = required_metadata - set(metadata)
        if missing_metadata:
            raise ValueError(
                f"{metadata_path} lacks fields: {sorted(missing_metadata)}"
            )
        seed_from_directory = int(directory.parent.name.removeprefix("seed_"))
        if (
            metadata["schema_version"] != "objective3.stress-run.v2"
            or int(metadata["seed"]) != seed_from_directory
            or metadata["stress_name"] != "normal"
            or set(metadata["cases"]) != {CASE_A, CASE_B}
            or metadata["stress_parameters"] != expected_stress_parameters
            or metadata["matched_case_run_config"] != expected_run_config
            or metadata["config_sha256"] != expected_config_hash
            or metadata["source_tree_sha256"] != expected_source_hash
            or metadata["entrypoint_sha256"] != expected_entrypoint_hash
            or metadata["data_classification"]
            != "deterministic simulated stress experiment"
        ):
            raise ValueError(f"{metadata_path} does not describe a valid normal C1/C4 run")
        if expected_days is None:
            expected_days = int(metadata["evaluation_days"])
        elif int(metadata["evaluation_days"]) != expected_days:
            raise ValueError("normal replicates use inconsistent evaluation-day windows")
        if int(metadata["evaluation_days"]) < 1:
            raise ValueError("normal replicate evaluation_days must be positive")
        interval_part = _read(directory / "case_interval_results.csv")
        session_part = _read(directory / "case_session_results.csv")
        metric_part = _read(directory / "case_metrics.csv")
        for name, frame in (
            ("interval", interval_part),
            ("session", session_part),
            ("metric", metric_part),
        ):
            if "seed" not in frame or "case" not in frame:
                raise ValueError(f"{directory} {name} rows require seed and case columns")
            frame_seeds = set(pd.to_numeric(frame["seed"], errors="raise").astype(int))
            frame_cases = set(frame["case"].astype(str))
            if len(frame_seeds) != 1:
                raise ValueError(f"{directory} {name} rows must contain exactly one seed")
            if frame_cases != {CASE_A, CASE_B}:
                raise ValueError(
                    f"{directory} {name} rows must contain exactly C1 and C4"
                )
            if "scenario_id" not in frame or set(frame["scenario_id"].astype(str)) != {
                str(metadata["scenario_id"])
            }:
                raise ValueError(f"{directory} {name} scenario_id differs from metadata")
            if "stress_name" not in frame or set(frame["stress_name"].astype(str)) != {
                "normal"
            }:
                raise ValueError(f"{directory} {name} rows are not tagged normal")
            if "evaluation_days" not in frame or set(
                pd.to_numeric(frame["evaluation_days"], errors="raise").astype(int)
            ) != {int(metadata["evaluation_days"])}:
                raise ValueError(f"{directory} {name} evaluation_days differ from metadata")
            if "stress_status" not in frame or set(frame["stress_status"].astype(str)) != {
                "COMPLETED_SIMULATION"
            }:
                raise ValueError(f"{directory} {name} rows are not completed simulations")
        seed = int(pd.to_numeric(metric_part["seed"], errors="raise").iloc[0])
        if any(
            set(pd.to_numeric(frame["seed"], errors="raise").astype(int)) != {seed}
            for frame in (interval_part, session_part)
        ):
            raise ValueError(f"{directory} contains inconsistent seed identities")
        if seed in observed_directories:
            raise ValueError(
                f"duplicate normal replicate for seed {seed}: "
                f"{observed_directories[seed]} and {directory}"
            )
        observed_directories[seed] = directory
        interval_parts.append(interval_part)
        session_parts.append(session_part)
        metric_parts.append(metric_part)
    intervals = pd.concat(interval_parts, ignore_index=True, sort=False)
    sessions = pd.concat(session_parts, ignore_index=True, sort=False)
    metrics = pd.concat(metric_parts, ignore_index=True, sort=False)
    seeds = set(pd.to_numeric(metrics.get("seed"), errors="raise").astype(int))
    if len(seeds) < 2:
        raise ValueError(
            "primary statistical inference requires at least two deterministic matched seeds"
        )
    if seeds != expected_seeds:
        raise ValueError(
            "normal replicates must exactly cover the configured matched seeds; "
            f"expected={sorted(expected_seeds)} observed={sorted(seeds)}"
        )
    return intervals, sessions, metrics, directories


def _cache_key(input_dir: Path, replicate_directories: list[Path]) -> dict[str, object]:
    replicate_hashes = {
        str(path.relative_to(INTERMEDIATE)): {
            name: sha256_file(path / name)
            for name in (
                "case_interval_results.csv",
                "case_session_results.csv",
                "case_metrics.csv",
            )
        }
        for path in replicate_directories
    }
    return {
        "schema_version": "objective3.statistics-run.v2",
        "primary_input_scope": "unperturbed_normal_stress_scenario_across_configured_seeds",
        "replicate_file_hashes": replicate_hashes,
        "config_sha256": config_hash("base"),
        "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
        "entrypoint_sha256": sha256_file(Path(__file__)),
        "case_a": CASE_A,
        "case_b": CASE_B,
    }


def main() -> int:
    args = _parser().parse_args()
    ensure_result_dirs()
    input_dir = args.input_dir.resolve()
    stress_dir = args.stress_dir.resolve()
    output = args.output.resolve()
    units_output = args.units_output.resolve()
    expected_seeds = {int(seed) for seed in load_config("base")["scenario_seeds"]}
    intervals, sessions, metrics, replicate_directories = _replicate_inputs(
        stress_dir,
        expected_seeds=expected_seeds,
    )
    key = _cache_key(input_dir, replicate_directories)
    metadata_path = output.with_suffix(".metadata.json")
    if not args.force and output.is_file() and units_output.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(metadata.get(field) == value for field, value in key.items()):
            print(f"cache_hit=true output={output}")
            return 0

    daily = _daily_units(intervals, sessions, metrics)
    comparison = paired_comparison(
        daily,
        CASE_A,
        CASE_B,
        list(PAIRED_METRICS),
        ["seed", "scenario_id", "matched_day"],
    )
    comparison = _add_descriptives(comparison, daily)
    output.parent.mkdir(parents=True, exist_ok=True)
    units_output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output, index=False)
    daily.to_csv(units_output, index=False)
    write_json(
        metadata_path,
        {
            **key,
            "paired_metrics": list(PAIRED_METRICS),
            "daily_unit_rows": len(daily),
            "comparison_rows": len(comparison),
            "multiple_comparison_correction": "Holm step-down adjusted p-values",
            "primary_hypothesis": "C1_REACTIVE_P2P versus C4_PROPOSED",
            "distinct_seed_count": int(daily["seed"].nunique()),
            "distinct_scenario_count": int(daily["scenario_id"].nunique()),
            "configured_seeds": sorted(expected_seeds),
            "configured_seed_coverage_complete": set(daily["seed"].astype(int))
            == expected_seeds,
            "replicate_directories": [str(path) for path in replicate_directories],
        },
    )
    print(f"cache_hit=false output={output}")
    print(comparison[["metric", "matched_units", "paired_difference_mean_b_minus_a", "wilcoxon_p", "holm_adjusted_p", "claim_eligibility"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
