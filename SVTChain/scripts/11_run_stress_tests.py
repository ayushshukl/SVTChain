#!/usr/bin/env python3
"""Run bounded, deterministic matched C1/C4 stress experiments."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_hash, load_config
from objective3.data.scenario_builder import MICROGRID_IDS
from objective3.evaluation.stress import StressScenario, apply_stress, standard_stress_scenarios
from objective3.experiments import (
    CaseRunArtifacts,
    FORECAST_HISTORY_POLICY,
    ForecastArtifacts,
    MatchedCaseRunConfig,
    PreparedExperiment,
    prepare_experiment,
    run_matched_cases,
    train_forecasts,
    write_case_outputs,
    write_forecast_outputs,
)
from objective3.paths import INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import sha256_file, tree_hash, write_json
from objective3.scheduling.baselines import uncontrolled_profile
from objective3.scheduling.state import sessions_from_frame


STRESS_CASES = ("C1_REACTIVE_P2P", "C4_PROPOSED")


def _parser() -> argparse.ArgumentParser:
    base = load_config("base")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in base["scenario_seeds"]),
        help="comma-separated deterministic scenario seeds",
    )
    parser.add_argument("--days", type=int, default=2, help="bounded scored duration (1..configured days)")
    parser.add_argument(
        "--max-scenarios",
        type=int,
        default=None,
        help="run only the first N declared stress scenarios",
    )
    parser.add_argument("--output-dir", type=Path, default=INTERMEDIATE / "stress")
    parser.add_argument("--summary-output", type=Path, default=INTERMEDIATE / "stress_test_metrics.csv")
    parser.add_argument("--force", action="store_true")
    return parser


def _parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError("--seeds must contain comma-separated integers") from exc
    if not seeds:
        raise ValueError("at least one stress seed is required")
    return list(dict.fromkeys(seeds))


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _load_scheduler_forecasts(directory: Path) -> ForecastArtifacts:
    path = directory / "rolling_origin_forecasts.csv"
    required = [
        "forecast_origin", "horizon_step", "target", "prediction",
        "safe_prediction", "microgrid_id",
    ]
    predictions = pd.read_csv(
        path,
        usecols=required,
        dtype={
            "horizon_step": "int16",
            "target": "category",
            "prediction": "float64",
            "safe_prediction": "float64",
            "microgrid_id": "category",
        },
    )
    predictions["forecast_origin"] = pd.to_datetime(predictions["forecast_origin"], utc=True)
    return ForecastArtifacts({}, {}, predictions, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())


def _forecast_cache(base: PreparedExperiment, seed: int, root: Path, force: bool):
    main_seed = int(load_config("base")["project_seed"])
    if seed == main_seed:
        main_metadata = INTERMEDIATE / "forecast_run_metadata.json"
        if main_metadata.is_file():
            metadata = json.loads(main_metadata.read_text(encoding="utf-8"))
            expected_hash = config_hash("base", "scenarios", "forecasting")
            if (
                int(metadata.get("seed", -1)) == seed
                and metadata.get("config_sha256") == expected_hash
                and metadata.get("history_policy") == FORECAST_HISTORY_POLICY
                and metadata.get("scenario_fingerprint_sha256")
                == base.scenario.metadata.get("fingerprint_sha256")
            ):
                try:
                    return _load_scheduler_forecasts(INTERMEDIATE), "main_forecast_cache"
                except (FileNotFoundError, ValueError):
                    pass
    cache = root / "forecast_cache" / f"seed_{seed}"
    metadata_path = cache / "forecast_run_metadata.json"
    key = {
        "schema_version": "objective3.stress-forecast-cache.v2",
        "seed": seed,
        "history_policy": FORECAST_HISTORY_POLICY,
        "scenario_id": base.scenario.scenario_id,
        "config_sha256": config_hash("base", "scenarios", "forecasting"),
        "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
    }
    if not force and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(metadata.get(field) == value for field, value in key.items()):
            try:
                return _load_scheduler_forecasts(cache), "stress_forecast_cache"
            except (FileNotFoundError, ValueError):
                pass
    forecasts = train_forecasts(base)
    write_forecast_outputs(forecasts, cache)
    write_json(metadata_path, key)
    scheduler_forecasts = ForecastArtifacts(
        {}, {}, forecasts.predictions, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    )
    return scheduler_forecasts, "trained_for_stress_seed"


def _bounded_prepared(base: PreparedExperiment, scenario: StressScenario, days: int) -> tuple[PreparedExperiment, int]:
    start = base.timeline.min()
    end = start + pd.Timedelta(days=days)
    timeline = base.timeline[(base.timeline >= start) & (base.timeline < end)]
    arrivals = pd.to_datetime(base.sessions["arrival"], utc=True)
    departures = pd.to_datetime(base.sessions["departure"], utc=True)
    start_utc = start.tz_convert("UTC")
    end_utc = end.tz_convert("UTC")
    sessions = base.sessions.loc[(arrivals >= start_utc) & (departures <= end_utc)].copy()
    pv = base.scenario.pv.copy()
    pv["timestamp"] = base.timeline
    pv = pv.loc[(pv["timestamp"] >= start) & (pv["timestamp"] < end)].reset_index(drop=True)
    stressed_sessions, stressed_pv = apply_stress(scenario, sessions, pv)
    stressed_arrival = pd.to_datetime(stressed_sessions["arrival"], utc=True)
    stressed_departure = pd.to_datetime(stressed_sessions["departure"], utc=True)
    valid = (
        (stressed_arrival >= start_utc)
        & (stressed_departure <= end_utc)
        & (stressed_departure > stressed_arrival)
    )
    excluded_by_perturbation = int((~valid).sum())
    stressed_sessions = stressed_sessions.loc[valid].reset_index(drop=True)
    if stressed_sessions.empty:
        raise ValueError("stress perturbation left no complete sessions in the bounded window")
    actual_ev = uncontrolled_profile(
        sessions_from_frame(stressed_sessions), timeline, list(MICROGRID_IDS),
        int(load_config("base")["slot_minutes"]),
        require_complete=False,
    )
    scenario_id = f"{base.scenario.scenario_id}__stress_{_slug(scenario.name)}__{days}d"
    metadata = dict(base.scenario.metadata)
    base_fingerprint = metadata.pop("fingerprint_sha256", None)
    stress_digest = hashlib.sha256()
    stress_digest.update(stressed_sessions.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    stress_digest.update(stressed_pv.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    metadata.update({
        "stress_name": scenario.name,
        "stress_parameters": scenario.__dict__,
        "bounded_evaluation_days": days,
        "base_scenario_fingerprint_sha256": base_fingerprint,
        "fingerprint_sha256": stress_digest.hexdigest(),
        "stress_data_classification": "deterministic simulated perturbation",
    })
    stressed_scenario = replace(
        base.scenario,
        scenario_id=scenario_id,
        start=start,
        end=end,
        sessions=stressed_sessions,
        ev=actual_ev,
        pv=stressed_pv,
        metadata=metadata,
    )
    return PreparedExperiment(
        scenario=stressed_scenario,
        sessions=stressed_sessions,
        excluded_sessions=base.excluded_sessions,
        timeline=timeline,
        actual_ev_kw=actual_ev,
        historical_pv_kw=base.historical_pv_kw,
        historical_ev_kw=base.historical_ev_kw,
    ), excluded_by_perturbation


def _read_cached_metrics(directory: Path) -> pd.DataFrame:
    path = directory / "case_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _tag_artifacts(artifacts: CaseRunArtifacts, stress_name: str, days: int) -> None:
    for frame in (
        artifacts.intervals,
        artifacts.sessions,
        artifacts.metrics,
        artifacts.network,
        artifacts.settlement,
        artifacts.runtime,
    ):
        if not frame.empty:
            frame["stress_name"] = stress_name
            frame["evaluation_days"] = days
            frame["stress_status"] = "COMPLETED_SIMULATION"


def _matched_case_run_config(scenario: StressScenario) -> MatchedCaseRunConfig:
    scheduler = load_config("scheduler")
    return MatchedCaseRunConfig(
        scheduler_grid_limit_kw_per_mg=(
            float(scheduler["grid_limit_kw_per_mg"]) * scenario.grid_limit_scale
        ),
        scheduler_exchange_limit_kw_per_mg=(
            float(scheduler["exchange_limit_kw_per_mg"])
            * scenario.exchange_limit_scale
        ),
        reference_branch_limit_scale=scenario.branch_limit_scale,
        reference_outaged_branch_ids=(
            (scenario.outage_branch_id,) if scenario.line_outage else ()
        ),
    )


def _merge_summary(path: Path, current: pd.DataFrame) -> pd.DataFrame:
    if not path.is_file():
        return current
    try:
        previous = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return current
    keys = ["seed", "stress_name", "evaluation_days", "case"]
    if not set(keys).issubset(previous.columns) or not set(keys).issubset(current.columns):
        return current
    marker = current[keys].drop_duplicates().assign(_replace=True)
    retained = previous.merge(marker, on=keys, how="left")
    retained = retained.loc[retained["_replace"].isna()].drop(columns="_replace")
    return pd.concat([retained, current], ignore_index=True, sort=False)


def main() -> int:
    args = _parser().parse_args()
    ensure_result_dirs()
    base_config = load_config("base")
    if not 1 <= args.days <= int(base_config["evaluation_days"]):
        raise SystemExit(f"--days must be between 1 and {base_config['evaluation_days']}")
    seeds = _parse_seeds(args.seeds)
    scenarios = list(standard_stress_scenarios())
    scenario_by_name = {scenario.name: scenario for scenario in scenarios}
    configured_names = list(load_config("scenarios")["stress"]["named"])
    if len(configured_names) != len(set(configured_names)):
        raise ValueError("configured stress scenario names must be unique")
    missing = [name for name in configured_names if name not in scenario_by_name]
    if missing:
        raise ValueError(f"configured stress scenarios are not implemented: {missing}")
    scenario_names = configured_names
    if args.max_scenarios is not None:
        if args.max_scenarios < 1:
            raise SystemExit("--max-scenarios must be positive")
        scenario_names = scenario_names[: args.max_scenarios]
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    result_frames: list[pd.DataFrame] = []
    error_count = 0

    for seed in seeds:
        prepared = prepare_experiment(seed)
        forecasts, forecast_source = _forecast_cache(prepared, seed, output_root, args.force)
        for name in scenario_names:
            scenario = scenario_by_name[name]
            run_config = _matched_case_run_config(scenario)
            run_dir = output_root / f"seed_{seed}" / _slug(name)
            metadata_path = run_dir / "stress_run_metadata.json"
            key = {
                "schema_version": "objective3.stress-run.v2",
                "seed": seed,
                "stress_name": name,
                "evaluation_days": args.days,
                "cases": list(STRESS_CASES),
                "stress_parameters": scenario.__dict__,
                "matched_case_run_config": run_config.as_dict(),
                "config_sha256": config_hash(
                    "base", "scenarios", "forecasting", "scheduler", "market", "network"
                ),
                "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
                "entrypoint_sha256": sha256_file(Path(__file__)),
            }
            if not args.force and metadata_path.is_file():
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if all(metadata.get(field) == value for field, value in key.items()):
                        cached = _read_cached_metrics(run_dir)
                        result_frames.append(cached)
                        print(f"seed={seed} stress={name} cache_hit=true")
                        continue
                except (OSError, ValueError, pd.errors.EmptyDataError):
                    pass
            try:
                stressed, excluded = _bounded_prepared(prepared, scenario, args.days)
                artifacts = run_matched_cases(
                    stressed,
                    forecasts,
                    cases=STRESS_CASES,
                    run_config=run_config,
                )
                _tag_artifacts(artifacts, name, args.days)
                write_case_outputs(artifacts, run_dir)
                write_json(
                    metadata_path,
                    {
                        **key,
                        "scenario_id": stressed.scenario.scenario_id,
                        "scenario_fingerprint_sha256": stressed.scenario.metadata["fingerprint_sha256"],
                        "stress_parameters": scenario.__dict__,
                        "forecast_source": forecast_source,
                        "perturbation_excluded_session_count": excluded,
                        "data_classification": "deterministic simulated stress experiment",
                    },
                )
                result_frames.append(artifacts.metrics)
                print(f"seed={seed} stress={name} cache_hit=false status=completed")
            except Exception as exc:  # preserve independent stress runs and record the exact failure
                error_count += 1
                failure = pd.DataFrame(
                    [
                        {
                            "seed": seed,
                            "stress_name": name,
                            "evaluation_days": args.days,
                            "case": case,
                            "stress_status": "ERROR",
                            "reason": f"{type(exc).__name__}: {exc}",
                            "data_classification": "unavailable_not_fabricated",
                        }
                        for case in STRESS_CASES
                    ]
                )
                run_dir.mkdir(parents=True, exist_ok=True)
                write_json(run_dir / "stress_error.json", {**key, "error": f"{type(exc).__name__}: {exc}"})
                result_frames.append(failure)
                print(f"seed={seed} stress={name} status=error reason={type(exc).__name__}: {exc}")

    current = pd.concat(result_frames, ignore_index=True, sort=False)
    summary_path = args.summary_output.resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = _merge_summary(summary_path, current)
    summary.sort_values(
        [column for column in ("seed", "stress_name", "case") if column in summary],
        kind="stable",
    ).to_csv(summary_path, index=False)
    write_json(
        output_root / "stress_summary_metadata.json",
        {
            "schema_version": "objective3.stress-summary.v2",
            "requested_seeds": seeds,
            "evaluation_days": args.days,
            "requested_stresses": scenario_names,
            "completed_metric_rows": int((current.get("stress_status") == "COMPLETED_SIMULATION").sum()),
            "pending_rows": int(current.get("stress_status", pd.Series(dtype=str)).astype(str).str.startswith("PENDING").sum()),
            "error_rows": int((current.get("stress_status") == "ERROR").sum()),
            "unsupported_policy": "all configured stresses execute; runtime failures are recorded as ERROR without fabricated substitutes",
        },
    )
    print(f"summary_output={summary_path} current_rows={len(current)} error_scenarios={error_count}")
    return 1 if error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
