#!/usr/bin/env python3
"""Run deterministic matched C4/C10 novelty stress experiments."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re

from _bootstrap import ROOT

import pandas as pd

from objective3.config import load_config
from objective3.evaluation.stress import standard_stress_scenarios
from objective3.experiments import (
    CaseRunArtifacts,
    prepare_experiment,
    run_matched_cases,
    train_forecasts,
)
from objective3.novelty_experiments import (
    run_novelty_cases,
    train_probabilistic_forecasts,
)
from objective3.paths import INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import write_json

CASES = ("C4_PROPOSED", "C10_DC_JOINT_RISK_P2P")


def _baseline_stress_module():
    path = ROOT / "scripts" / "11_run_stress_tests.py"
    spec = importlib.util.spec_from_file_location("objective3_baseline_stress_entrypoint", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import baseline stress entrypoint: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = _baseline_stress_module()


def parser() -> argparse.ArgumentParser:
    base = load_config("base")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default=",".join(str(x) for x in base["scenario_seeds"]))
    p.add_argument("--days", type=int, default=3)
    p.add_argument("--max-scenarios", type=int)
    p.add_argument("--output-dir", type=Path, default=INTERMEDIATE / "novelty_stress")
    p.add_argument(
        "--summary-output", type=Path,
        default=INTERMEDIATE / "novelty_stress_test_metrics.csv",
    )
    p.add_argument("--force", action="store_true")
    return p


def _parse_seeds(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not result:
        raise ValueError("at least one seed is required")
    return list(dict.fromkeys(result))


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _tag(artifacts: CaseRunArtifacts, stress_name: str, days: int) -> None:
    for frame in (
        artifacts.intervals, artifacts.sessions, artifacts.metrics,
        artifacts.network, artifacts.settlement, artifacts.runtime,
    ):
        if not frame.empty:
            frame["stress_name"] = stress_name
            frame["evaluation_days"] = int(days)
            frame["stress_status"] = "COMPLETED_SIMULATION"


def _combine(a: CaseRunArtifacts, b: CaseRunArtifacts) -> CaseRunArtifacts:
    def cat(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
        parts = [frame for frame in (x, y) if not frame.empty]
        return pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
    return CaseRunArtifacts(
        intervals=cat(a.intervals, b.intervals),
        sessions=cat(a.sessions, b.sessions),
        metrics=cat(a.metrics, b.metrics),
        network=cat(a.network, b.network),
        settlement=cat(a.settlement, b.settlement),
        runtime=cat(a.runtime, b.runtime),
    )


def _write_run(artifacts: CaseRunArtifacts, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    artifacts.intervals.to_csv(directory / "case_interval_results.csv", index=False)
    artifacts.sessions.to_csv(directory / "case_session_results.csv", index=False)
    artifacts.metrics.to_csv(directory / "case_metrics.csv", index=False)
    artifacts.network.to_csv(directory / "network_validated_trades.csv", index=False)
    artifacts.settlement.to_csv(directory / "settlement.csv", index=False)
    artifacts.runtime.to_csv(directory / "runtime.csv", index=False)


def cache_matches_limits(cached: pd.DataFrame, scenario, days: int, seed: int) -> bool:
    """Invalidate pre-correction summaries and any mismatched stress settings."""
    config = BASELINE._matched_case_run_config(scenario)
    expected = {
        "scheduler_grid_limit_kw_per_mg": config.scheduler_grid_limit_kw_per_mg,
        "scheduler_exchange_limit_kw_per_mg": config.scheduler_exchange_limit_kw_per_mg,
        "reference_branch_limit_scale": config.reference_branch_limit_scale,
        "reference_outaged_branch_ids_json": json.dumps(
            config.reference_outaged_branch_ids, separators=(",", ":")
        ),
        "reference_line_outage_active": bool(config.reference_outaged_branch_ids),
        "seed": seed, "evaluation_days": days, "stress_name": scenario.name,
        "stress_status": "COMPLETED_SIMULATION",
    }
    return (
        len(cached) == 2 and "case" in cached and set(cached["case"]) == set(CASES)
        and all(k in cached and cached[k].notna().all() and cached[k].eq(v).all()
                for k, v in expected.items())
    )


def main() -> int:
    args = parser().parse_args()
    ensure_result_dirs()
    base = load_config("base")
    if not 1 <= args.days <= int(base["evaluation_days"]):
        raise SystemExit("--days is outside the configured evaluation window")
    seeds = _parse_seeds(args.seeds)
    implemented = {scenario.name: scenario for scenario in standard_stress_scenarios()}
    names = list(load_config("scenarios")["stress"]["named"])
    missing = [name for name in names if name not in implemented]
    if missing:
        raise ValueError(f"unimplemented stress scenarios: {missing}")
    if args.max_scenarios is not None:
        if args.max_scenarios < 1:
            raise ValueError("--max-scenarios must be positive")
        names = names[: args.max_scenarios]
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    metric_parts: list[pd.DataFrame] = []
    errors = 0
    for seed in seeds:
        prepared = prepare_experiment(seed)
        point = train_forecasts(prepared)
        probabilistic = train_probabilistic_forecasts(prepared)
        for name in names:
            run_dir = root / f"seed_{seed}" / _slug(name)
            metrics_path = run_dir / "case_metrics.csv"
            if not args.force and metrics_path.is_file():
                cached = pd.read_csv(metrics_path)
                if cache_matches_limits(cached, implemented[name], args.days, seed):
                    metric_parts.append(cached)
                    print(f"seed={seed} stress={name} cache_hit=true")
                    continue
            scenario = implemented[name]
            try:
                stressed, excluded = BASELINE._bounded_prepared(
                    prepared, scenario, args.days
                )
                run_config = BASELINE._matched_case_run_config(scenario)
                c4 = run_matched_cases(
                    stressed, point, cases=("C4_PROPOSED",), run_config=run_config
                )
                c10 = run_novelty_cases(
                    stressed, probabilistic,
                    cases=("C10_DC_JOINT_RISK_P2P",),
                    run_config=run_config,
                )
                _tag(c4, name, args.days)
                _tag(c10, name, args.days)
                combined = _combine(c4, c10)
                _write_run(combined, run_dir)
                write_json(
                    run_dir / "stress_run_metadata.json",
                    {
                        "schema_version": "objective3.novelty-stress-run.v1",
                        "seed": int(seed),
                        "stress_name": name,
                        "evaluation_days": int(args.days),
                        "cases": list(CASES),
                        "scenario_id": stressed.scenario.scenario_id,
                        "scenario_fingerprint_sha256": stressed.scenario.metadata.get(
                            "fingerprint_sha256"
                        ),
                        "stress_parameters": scenario.__dict__,
                        "matched_case_run_config": run_config.as_dict(),
                        "perturbation_excluded_session_count": int(excluded),
                        "data_classification": "deterministic_simulated_novelty_stress_experiment",
                    },
                )
                metric_parts.append(combined.metrics)
                print(f"seed={seed} stress={name} cache_hit=false status=completed")
            except Exception as exc:
                errors += 1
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
                        for case in CASES
                    ]
                )
                run_dir.mkdir(parents=True, exist_ok=True)
                write_json(
                    run_dir / "stress_error.json",
                    {
                        "seed": seed,
                        "stress_name": name,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                metric_parts.append(failure)
                print(
                    f"seed={seed} stress={name} status=error "
                    f"reason={type(exc).__name__}: {exc}"
                )
    summary = pd.concat(metric_parts, ignore_index=True, sort=False)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary.sort_values(["seed", "stress_name", "case"], kind="stable").to_csv(
        args.summary_output, index=False
    )
    write_json(
        root / "novelty_stress_summary_metadata.json",
        {
            "schema_version": "objective3.novelty-stress-summary.v1",
            "requested_seeds": seeds,
            "requested_stresses": names,
            "expected_rows": len(seeds) * len(names) * len(CASES),
            "observed_rows": len(summary),
            "error_scenarios": errors,
        },
    )
    print(
        f"summary_output={args.summary_output} current_rows={len(summary)} "
        f"error_scenarios={errors}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
