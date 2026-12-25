#!/usr/bin/env python3
"""Train causal rolling-origin PV/EV forecasters and persist their evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_hash, load_config
from objective3.experiments import (
    FORECAST_HISTORY_POLICY,
    load_forecast_outputs,
    prepare_experiment,
    train_forecasts,
    write_forecast_outputs,
)
from objective3.paths import FINAL, INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import sha256_file, tree_hash, write_json


EXPECTED_FILES = (
    "rolling_origin_forecasts.csv",
    "forecast_validation_predictions.csv",
    "forecast_model_selection.csv",
    "uncertainty_coverage.csv",
    "pv_forecast_metrics.csv",
    "ev_forecast_metrics.csv",
)


def _parser() -> argparse.ArgumentParser:
    base = load_config("base")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=int(base["project_seed"]))
    parser.add_argument("--output-dir", type=Path, default=INTERMEDIATE)
    parser.add_argument(
        "--force",
        action="store_true",
        help="retrain even when a matching, readable cache is present",
    )
    return parser


def _cache_key(seed: int, scenario_fingerprint: str | None) -> dict[str, object]:
    inventory = FINAL / "dataset_inventory.csv"
    return {
        "schema_version": "objective3.forecast-run.v2",
        "seed": int(seed),
        "history_policy": FORECAST_HISTORY_POLICY,
        "config_sha256": config_hash("base", "scenarios", "forecasting"),
        "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
        "entrypoint_sha256": sha256_file(Path(__file__)),
        "dataset_inventory_sha256": sha256_file(inventory) if inventory.is_file() else None,
        "scenario_fingerprint_sha256": scenario_fingerprint,
    }


def _matching_cache(output: Path, key: dict[str, object]) -> bool:
    metadata_path = output / "forecast_run_metadata.json"
    if not metadata_path.is_file() or any(not (output / name).is_file() for name in EXPECTED_FILES):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        artifacts = load_forecast_outputs(output)
    except (OSError, ValueError, KeyError):
        return False
    return (
        all(metadata.get(field) == value for field, value in key.items())
        and not artifacts.predictions.empty
        and not artifacts.validation.empty
        and not artifacts.selection.empty
    )


def main() -> int:
    args = _parser().parse_args()
    ensure_result_dirs()
    output = args.output_dir.resolve()
    prepared = prepare_experiment(args.seed)
    key = _cache_key(args.seed, prepared.scenario.metadata.get("fingerprint_sha256"))
    if not args.force and _matching_cache(output, key):
        cached = load_forecast_outputs(output)
        print(f"cache_hit=true output_dir={output}")
        print(f"forecast_rows={len(cached.predictions)} validation_rows={len(cached.validation)}")
        return 0

    artifacts = train_forecasts(prepared)
    write_forecast_outputs(artifacts, output)
    write_json(
        output / "forecast_run_metadata.json",
        {
            **key,
            "scenario_id": prepared.scenario.scenario_id,
            "scenario_fingerprint_sha256": prepared.scenario.metadata.get("fingerprint_sha256"),
            "prediction_rows": len(artifacts.predictions),
            "validation_rows": len(artifacts.validation),
            "selection_rows": len(artifacts.selection),
            "data_classification": (
                "derived causal rolling-origin predictions from audited measured-source histories "
                "and deterministic simulated microgrid scenarios"
            ),
        },
    )
    print(f"cache_hit=false output_dir={output}")
    print(f"scenario_id={prepared.scenario.scenario_id} seed={prepared.scenario.seed}")
    print(f"forecast_rows={len(artifacts.predictions)} validation_rows={len(artifacts.validation)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
