#!/usr/bin/env python3
"""Run matched C0/C1 baselines and keep their artifacts isolated."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_hash, load_config
from objective3.experiments import (
    CASE_NAMES,
    FORECAST_HISTORY_POLICY,
    ForecastArtifacts,
    prepare_experiment,
    run_matched_cases,
    write_case_outputs,
)
from objective3.paths import FINAL, INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import sha256_file, tree_hash, write_json
from objective3.scheduling import optimizer_state_metadata


BASELINE_CASES = CASE_NAMES[:2]
CASE_FILES = (
    "case_interval_results.csv",
    "case_session_results.csv",
    "case_metrics.csv",
    "network_validated_trades.csv",
    "settlement.csv",
    "runtime.csv",
)


def _parser() -> argparse.ArgumentParser:
    base = load_config("base")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=int(base["project_seed"]))
    parser.add_argument("--output-dir", type=Path, default=INTERMEDIATE / "baselines")
    parser.add_argument("--force", action="store_true")
    return parser


def _cache_key(seed: int, scenario_fingerprint: str | None) -> dict[str, object]:
    inventory = FINAL / "dataset_inventory.csv"
    return {
        "schema_version": "objective3.baseline-run.v1",
        "seed": int(seed),
        "history_policy": FORECAST_HISTORY_POLICY,
        "cases": list(BASELINE_CASES),
        "config_sha256": config_hash("base", "scenarios", "scheduler", "market", "network"),
        "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
        "entrypoint_sha256": sha256_file(Path(__file__)),
        "dataset_inventory_sha256": sha256_file(inventory) if inventory.is_file() else None,
        "scenario_fingerprint_sha256": scenario_fingerprint,
        **optimizer_state_metadata(),
    }


def _matching_cache(output: Path, key: dict[str, object]) -> bool:
    metadata_path = output / "baseline_run_metadata.json"
    if not metadata_path.is_file() or any(not (output / name).is_file() for name in CASE_FILES):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metrics = pd.read_csv(output / "case_metrics.csv")
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return False
    return (
        all(metadata.get(field) == value for field, value in key.items())
        and set(metrics.get("case", pd.Series(dtype=str))) == set(BASELINE_CASES)
        and set(pd.to_numeric(metrics.get("seed", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
        == {int(key["seed"])}
    )


def main() -> int:
    args = _parser().parse_args()
    ensure_result_dirs()
    output = args.output_dir.resolve()
    prepared = prepare_experiment(args.seed)
    key = _cache_key(args.seed, prepared.scenario.metadata.get("fingerprint_sha256"))
    if not args.force and _matching_cache(output, key):
        metrics = pd.read_csv(output / "case_metrics.csv")
        print(f"cache_hit=true output_dir={output}")
        print(metrics[["case", "requested_kwh", "served_kwh", "feasible_gate"]].to_string(index=False))
        return 0

    empty_forecasts = ForecastArtifacts({}, {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    artifacts = run_matched_cases(prepared, empty_forecasts, cases=BASELINE_CASES)
    write_case_outputs(artifacts, output)
    prepared.excluded_sessions.to_csv(output / "excluded_control_grid_sessions.csv", index=False)
    write_json(
        output / "baseline_run_metadata.json",
        {
            **key,
            "scenario_id": prepared.scenario.scenario_id,
            "scenario_fingerprint_sha256": prepared.scenario.metadata.get("fingerprint_sha256"),
            "included_session_count": len(prepared.sessions),
            "excluded_session_count": len(prepared.excluded_sessions),
            "requested_energy_policy": "identical aligned canonical session set for both cases",
            "data_classification": "derived closed-loop simulation on audited measured-source scenarios",
        },
    )
    print(f"cache_hit=false output_dir={output}")
    print(artifacts.metrics[["case", "requested_kwh", "served_kwh", "feasible_gate"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
