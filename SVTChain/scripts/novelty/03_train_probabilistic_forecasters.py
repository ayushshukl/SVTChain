#!/usr/bin/env python3
"""Train causal probabilistic PV/EV and structured EV forecasts for C8-C12."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_hash, load_config
from objective3.experiments import prepare_experiment
from objective3.novelty_experiments import (
    train_probabilistic_forecasts,
    write_novelty_forecast_outputs,
)
from objective3.paths import INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import sha256_file, tree_hash, write_json


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=INTERMEDIATE)
    p.add_argument("--seed", type=int, default=int(load_config("base")["project_seed"]))
    p.add_argument("--force", action="store_true")
    return p


def main() -> int:
    args = parser().parse_args()
    ensure_result_dirs()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "novelty_forecast_run_metadata.json"
    key = {
        "schema_version": "objective3.novelty-forecast-run.v1",
        "seed": int(args.seed),
        "config_sha256": config_hash(
            "base", "scenarios", "forecasting", "probabilistic_forecasting"
        ),
        "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
        "entrypoint_sha256": sha256_file(Path(__file__)),
    }
    required = [
        output / "probabilistic_quantile_forecasts.csv",
        output / "probabilistic_calibrated_forecasts.csv",
        output / "structured_ev_arrival_probability.csv",
        output / "novelty_audit_forecasts.csv",
    ]
    if not args.force and metadata_path.is_file() and all(path.is_file() for path in required):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(metadata.get(field) == value for field, value in key.items()):
            print(f"cache_hit=true output_dir={output}")
            return 0
    prepared = prepare_experiment(int(args.seed))
    artifacts = train_probabilistic_forecasts(prepared)
    write_novelty_forecast_outputs(artifacts, output)
    write_json(
        metadata_path,
        {
            **key,
            "scenario_id": prepared.scenario.scenario_id,
            "scenario_fingerprint_sha256": prepared.scenario.metadata.get(
                "fingerprint_sha256"
            ),
            "quantile_rows": int(len(artifacts.quantile_predictions)),
            "calibrated_rows": int(len(artifacts.calibrated_predictions)),
            "structured_event_rows": int(len(artifacts.structured_ev.arrival_probability)),
            "classification": "causal_probabilistic_forecast_research_artifact",
        },
    )
    print(
        f"output_dir={output} quantile_rows={len(artifacts.quantile_predictions)} "
        f"calibrated_rows={len(artifacts.calibrated_predictions)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
