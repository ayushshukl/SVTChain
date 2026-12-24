#!/usr/bin/env python3
"""Run matched C8-C11 probabilistic/risk-aware scheduling cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_hash, load_config
from objective3.experiments import prepare_experiment
from objective3.novelty_experiments import (
    NOVELTY_CASE_NAMES,
    read_novelty_forecast_outputs,
    restrict_prepared_experiment,
    run_novelty_cases,
    write_novelty_case_outputs,
)
from objective3.paths import AUDIT, INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import sha256_file, tree_hash, write_json

OFFLINE_CASES = NOVELTY_CASE_NAMES[:4]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=INTERMEDIATE)
    p.add_argument("--output-dir", type=Path, default=INTERMEDIATE)
    p.add_argument("--seed", type=int, default=int(load_config("base")["project_seed"]))
    p.add_argument("--force", action="store_true")
    return p


def main() -> int:
    args = parser().parse_args()
    ensure_result_dirs()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "novelty_scheduler_run_metadata.json"
    key = {
        "schema_version": "objective3.novelty-scheduler-run.v1",
        "seed": int(args.seed),
        "cases": list(OFFLINE_CASES),
        "config_sha256": config_hash(
            "base", "scenarios", "scheduler", "market", "network",
            "probabilistic_forecasting", "risk_scheduler", "risk_market",
        ),
        "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
        "entrypoint_sha256": sha256_file(Path(__file__)),
        "first_stage_nonanticipativity": bool(
            load_config("risk_scheduler").get("first_stage_nonanticipativity", False)
        ),
        "oracle_same_optimizer": True,
    }
    required = [
        output / "novelty_case_metrics.csv",
        output / "novelty_case_interval_results.csv",
        output / "novelty_network_validated_trades.csv",
        output / "novelty_settlement.csv",
    ]
    if not args.force and metadata_path.is_file() and all(path.is_file() for path in required):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(metadata.get(field) == value for field, value in key.items()):
            print(f"cache_hit=true output_dir={output}")
            return 0
    prepared = prepare_experiment(int(args.seed))
    novelty_cfg = load_config("novelty")
    prepared = restrict_prepared_experiment(
        prepared,
        max_control_intervals=novelty_cfg.get("max_control_intervals"),
        window_start_hour=novelty_cfg.get("window_start_hour"),
    )
    probabilistic = read_novelty_forecast_outputs(args.input_dir.resolve())
    artifacts = run_novelty_cases(prepared, probabilistic, cases=OFFLINE_CASES)
    write_novelty_case_outputs(artifacts, output)
    write_json(
        metadata_path,
        {
            **key,
            "scenario_id": prepared.scenario.scenario_id,
            "scenario_fingerprint_sha256": prepared.scenario.metadata.get(
                "fingerprint_sha256"
            ),
            "interval_rows": int(len(artifacts.intervals)),
            "network_rows": int(len(artifacts.network)),
            "settlement_rows": int(len(artifacts.settlement)),
            "classification": "matched_offline_novelty_research_cases",
        },
    )
    print(
        f"cases={','.join(OFFLINE_CASES)} interval_rows={len(artifacts.intervals)} "
        f"network_rows={len(artifacts.network)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
