#!/usr/bin/env python3
"""Evaluate probabilistic and structured EV forecasts without refitting."""
from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import ROOT  # noqa: F401

import pandas as pd

from objective3.evaluation.probabilistic_metrics import probabilistic_forecast_metrics
from objective3.novelty_experiments import read_novelty_forecast_outputs
from objective3.paths import INTERMEDIATE, ensure_result_dirs


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=INTERMEDIATE)
    p.add_argument("--output-dir", type=Path, default=INTERMEDIATE)
    return p


def main() -> int:
    args = parser().parse_args()
    ensure_result_dirs()
    artifacts = read_novelty_forecast_outputs(args.input_dir.resolve())
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics = probabilistic_forecast_metrics(artifacts.calibrated_predictions)
    metrics.to_csv(output / "probabilistic_forecast_metrics.csv", index=False)
    coverage = artifacts.coverage.copy()
    coverage.to_csv(output / "conformal_coverage_metrics.csv", index=False)
    structured = artifacts.structured_ev.arrival_metrics.copy()
    if structured.empty:
        structured = pd.DataFrame(
            columns=[
                "microgrid_id", "horizon_step", "brier_score", "precision",
                "recall", "f1", "threshold",
            ]
        )
    structured.to_csv(output / "structured_ev_forecast_metrics.csv", index=False)
    print(
        f"probabilistic_metric_rows={len(metrics)} coverage_rows={len(coverage)} "
        f"structured_rows={len(structured)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
