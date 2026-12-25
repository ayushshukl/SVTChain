#!/usr/bin/env python3
"""Evaluate persisted forecasts and run India PV external-only validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _bootstrap import ROOT  # noqa: F401

from objective3.config import config_hash, load_config
from objective3.data.india_pv_loader import aggregate_india_pv, load_india_pv
from objective3.experiments import load_forecast_outputs
from objective3.forecasting.ev_forecast import ev_metrics
from objective3.forecasting.pv_forecast import pv_metrics
from objective3.paths import DATASETS, INTERMEDIATE, ensure_result_dirs
from objective3.reproducibility import sha256_file, tree_hash, write_json


OUTPUT_NAMES = (
    "forecast_evaluation_summary.csv",
    "forecast_validation_summary.csv",
    "forecast_horizon_sensitivity.csv",
    "india_external_pv_validation.csv",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INTERMEDIATE)
    parser.add_argument("--output-dir", type=Path, default=INTERMEDIATE)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--skip-india",
        action="store_true",
        help="skip the explicitly external-only India persistence benchmark",
    )
    return parser


def _metric_frame(frame: pd.DataFrame, period: str) -> pd.DataFrame:
    base = load_config("base")
    output: list[pd.DataFrame] = []
    for target, metric_function in (("pv_kw", pv_metrics), ("ev_kw", ev_metrics)):
        target_frame = frame.loc[frame["target"] == target].copy()
        if target_frame.empty:
            continue
        groups: list[tuple[str, pd.DataFrame]] = [("ALL", target_frame)]
        if "microgrid_id" in target_frame:
            groups.extend((str(mg), group.copy()) for mg, group in target_frame.groupby("microgrid_id"))
        for microgrid, group in groups:
            if target == "ev_kw":
                metrics = metric_function(group, slot_minutes=int(base["slot_minutes"]))
            else:
                metrics = metric_function(group)
            metrics["microgrid_id"] = microgrid
            metrics["evaluation_period"] = period
            metrics["data_classification"] = "derived_from_actual_and_causal_prediction_pairs"
            output.append(metrics)
    if not output:
        raise ValueError(f"No forecast rows could be evaluated for period={period}")
    return pd.concat(output, ignore_index=True)


def _horizon_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (target, horizon), group in predictions.groupby(["target", "horizon_step"], sort=True):
        actual = pd.to_numeric(group["actual"], errors="coerce").to_numpy(float)
        predicted = pd.to_numeric(group["prediction"], errors="coerce").to_numpy(float)
        valid = np.isfinite(actual) & np.isfinite(predicted)
        actual, predicted = actual[valid], predicted[valid]
        if not len(actual):
            continue
        error = predicted - actual
        row: dict[str, object] = {
            "target": target,
            "horizon_step": int(horizon),
            "samples": len(actual),
            "MAE": float(np.mean(np.abs(error))),
            "RMSE": float(np.sqrt(np.mean(error**2))),
            "bias": float(np.mean(error)),
            "data_classification": "derived_test_window_horizon_sensitivity",
        }
        if {"lower_bound", "upper_bound"}.issubset(group.columns):
            lower = pd.to_numeric(group.loc[valid, "lower_bound"], errors="coerce").to_numpy(float)
            upper = pd.to_numeric(group.loc[valid, "upper_bound"], errors="coerce").to_numpy(float)
            bounded = np.isfinite(lower) & np.isfinite(upper)
            row["interval_coverage"] = (
                float(np.mean((actual[bounded] >= lower[bounded]) & (actual[bounded] <= upper[bounded])))
                if bounded.any()
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _india_external_validation() -> pd.DataFrame:
    """One-step walk-forward persistence on the untouched India test split.

    This benchmark establishes an external forecasting reference only. It is
    deliberately not joined to ACN demand or used by the microgrid scheduler.
    """

    train = aggregate_india_pv(load_india_pv(DATASETS, split="train"))
    test = aggregate_india_pv(load_india_pv(DATASETS, split="test"))
    target = "ac_power_kw_source_units"
    rows: list[dict[str, object]] = []
    for plant in sorted(set(train["plant_id"]).intersection(test["plant_id"])):
        history = pd.concat(
            [
                train.loc[train["plant_id"] == plant, ["timestamp", target]].assign(split="train"),
                test.loc[test["plant_id"] == plant, ["timestamp", target]].assign(split="test"),
            ],
            ignore_index=True,
        ).sort_values("timestamp", kind="stable")
        history["prediction"] = history[target].shift(1)
        history["previous_timestamp"] = history["timestamp"].shift(1)
        cadence = history["timestamp"] - history["previous_timestamp"]
        evaluated = history.loc[(history["split"] == "test") & (cadence == pd.Timedelta(minutes=15))].dropna(
            subset=[target, "prediction"]
        )
        actual = evaluated[target].to_numpy(float)
        predicted = evaluated["prediction"].to_numpy(float)
        error = predicted - actual
        rows.append(
            {
                "plant_id": int(plant),
                "target": target,
                "model": "causal_one_step_persistence",
                "horizon_minutes": 15,
                "samples": len(evaluated),
                "MAE": float(np.mean(np.abs(error))) if len(error) else np.nan,
                "RMSE": float(np.sqrt(np.mean(error**2))) if len(error) else np.nan,
                "nRMSE": float(np.sqrt(np.mean(error**2)) / max(np.mean(np.abs(actual)), 1e-12))
                if len(error)
                else np.nan,
                "bias": float(np.mean(error)) if len(error) else np.nan,
                "timezone": "Asia/Kolkata",
                "research_use": "external_pv_forecasting_validation_only",
                "physical_alignment_with_acn": False,
                "data_classification": "derived_from_measured_india_test_split",
            }
        )
    return pd.DataFrame(rows)


def _cache_key(input_dir: Path, skip_india: bool) -> dict[str, object]:
    forecast_path = input_dir / "rolling_origin_forecasts.csv"
    key: dict[str, object] = {
        "schema_version": "objective3.forecast-evaluation.v1",
        "forecast_sha256": sha256_file(forecast_path),
        "config_sha256": config_hash("base", "forecasting"),
        "source_tree_sha256": tree_hash((ROOT / "src" / "objective3").rglob("*.py")),
        "entrypoint_sha256": sha256_file(Path(__file__)),
        "india_requested": not skip_india,
    }
    india = DATASETS / "India_SolarPowerGeneration"
    if not skip_india:
        for label, filename in (("india_train_sha256", "Training_Data.csv"), ("india_test_sha256", "Test_Data.csv")):
            path = india / filename
            key[label] = sha256_file(path) if path.is_file() else None
    return key


def main() -> int:
    args = _parser().parse_args()
    ensure_result_dirs()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    artifacts = load_forecast_outputs(input_dir)
    key = _cache_key(input_dir, args.skip_india)
    metadata_path = output_dir / "forecast_evaluation_metadata.json"
    if not args.force and metadata_path.is_file() and all((output_dir / name).is_file() for name in OUTPUT_NAMES):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            metadata = {}
        if all(metadata.get(field) == value for field, value in key.items()):
            print(f"cache_hit=true output_dir={output_dir}")
            return 0

    test_metrics = _metric_frame(artifacts.predictions, "held_out_test")
    validation_metrics = _metric_frame(artifacts.validation, "model_selection_validation")
    horizon = _horizon_summary(artifacts.predictions)
    if args.skip_india:
        india = pd.DataFrame(
            [{"status": "NOT_REQUESTED", "research_use": "external_pv_forecasting_validation_only"}]
        )
    else:
        try:
            india = _india_external_validation()
        except FileNotFoundError as exc:
            india = pd.DataFrame(
                [{
                    "status": "PENDING_DATA",
                    "reason": str(exc),
                    "research_use": "external_pv_forecasting_validation_only",
                    "data_classification": "unavailable",
                }]
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    test_metrics.to_csv(output_dir / OUTPUT_NAMES[0], index=False)
    validation_metrics.to_csv(output_dir / OUTPUT_NAMES[1], index=False)
    horizon.to_csv(output_dir / OUTPUT_NAMES[2], index=False)
    india.to_csv(output_dir / OUTPUT_NAMES[3], index=False)
    write_json(
        metadata_path,
        {
            **key,
            "test_metric_rows": len(test_metrics),
            "validation_metric_rows": len(validation_metrics),
            "horizon_rows": len(horizon),
            "india_rows": len(india),
            "india_policy": "external forecasting validation only; never scheduler input",
        },
    )
    print(f"cache_hit=false output_dir={output_dir}")
    print(
        f"test_metric_rows={len(test_metrics)} validation_metric_rows={len(validation_metrics)} "
        f"india_rows={len(india)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
