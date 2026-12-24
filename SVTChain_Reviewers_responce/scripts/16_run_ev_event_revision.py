#!/usr/bin/env python3
"""Run the Reviewer 2 leakage-safe rare-event EV-arrival benchmark."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import csv
import sys

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_path, load_config
from objective3.experiments import prepare_experiment
from objective3.data.acn_loader import discover_acn_files
from objective3.paths import DATASETS
from objective3.reproducibility import sha256_file, tree_hash, write_json
from objective3.reviewer_revision.ev_event_benchmarks import (
    build_revision_event_frame,
    canonical_json_hash,
    run_event_benchmarks,
    write_results,
)


DEFAULT_OUTPUT = ROOT / "results_reviewer_revision" / "ev_forecasting"


def parser() -> argparse.ArgumentParser:
    parsed = argparse.ArgumentParser(description=__doc__)
    parsed.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parsed.add_argument("--config", default="reviewer_revision_ev")
    parsed.add_argument("--force", action="store_true")
    return parsed


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def main() -> int:
    args = parser().parse_args()
    config = load_config(args.config)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / "run_metadata.json"
    source_path = ROOT / "src" / "objective3" / "reviewer_revision" / "ev_event_benchmarks.py"
    cache_key = {
        "runner_schema_version": "objective3.reviewer-revision-ev-run.v2",
        "acn_inputs_sha256": tree_hash(discover_acn_files(DATASETS)),
        "dependencies_sha256": tree_hash([
            ROOT / "src" / "objective3" / name for name in (
                "data/acn_loader.py", "data/scenario_builder.py", "experiments.py",
                "forecasting/features.py", "forecasting/structured_ev.py", "scheduling/state.py"
            )
        ] + [config_path(name) for name in ("base", "forecasting", "scenarios")]),
        "config_sha256": sha256_file(config_path(args.config)),
        "implementation_sha256": sha256_file(source_path),
        "entrypoint_sha256": sha256_file(Path(__file__)),
        "config_canonical_sha256": canonical_json_hash(config),
    }
    required = [
        output / "ev_event_predictions.csv",
        output / "ev_event_metrics_aggregate.csv",
        output / "ev_event_metrics_per_mg_horizon.csv",
        output / "ev_event_paired_day_bootstrap.csv",
        output / "artifact_manifest.csv",
        output / "ev_event_source_pool.csv",
        output / "ev_event_session_lineage.csv",
        output / "ev_event_targets.csv",
    ]
    if not args.force and metadata_path.is_file() and all(path.is_file() for path in required):
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        manifest = output / "artifact_manifest.csv"
        if (
            all(existing.get(key) == value for key, value in cache_key.items())
            and existing.get("artifact_manifest_sha256") == sha256_file(manifest)
            and all(
                (output / row["path"]).is_file()
                and sha256_file(output / row["path"]) == row["sha256"]
                for row in csv.DictReader(manifest.read_text(encoding="utf-8").splitlines())
            )
        ):
            print(f"cache_hit=true output_dir={output}")
            return 0

    prepared = prepare_experiment(int(config["seed"]))
    lineage = {}
    event_frame = build_revision_event_frame(
        prepared,
        slot_minutes=int(config["slot_minutes"]),
        history_days=int(config["history_days"]),
        seed=int(config["seed"]),
        training_days=int(config["training_days"]),
        calibration_days=int(config["probability_calibration_days"]),
        threshold_days=int(config["threshold_tuning_days"]),
        source_outputs=lineage,
    )
    test_start = prepared.timeline.min()
    test_end = prepared.timeline.max()
    results = run_event_benchmarks(
        event_frame,
        config,
        test_start=test_start,
        test_end=test_end,
    )
    results.update(lineage)
    metadata = write_results(results, output, config=config)
    write_json(
        metadata_path,
        {
            **cache_key,
            **metadata,
            "scenario_id": prepared.scenario.scenario_id,
            "scenario_fingerprint_sha256": prepared.scenario.metadata.get(
                "fingerprint_sha256"
            ),
            "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
            "test_window_start": test_start.isoformat(),
            "test_window_end": test_end.isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "package_versions": {
                name: _package_version(name)
                for name in ("numpy", "pandas", "scikit-learn", "matplotlib")
            },
        },
    )
    print(
        "completed=true "
        f"output_dir={output} "
        f"prediction_rows={len(results['predictions'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
