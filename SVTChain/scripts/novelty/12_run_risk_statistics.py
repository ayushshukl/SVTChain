#!/usr/bin/env python3
"""Compute matched-day C4 versus C10 novelty statistics across configured seeds."""
from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import ROOT  # noqa: F401

import numpy as np
import pandas as pd

from objective3.config import load_config
from objective3.evaluation.statistics import paired_comparison
from objective3.paths import INTERMEDIATE, ensure_result_dirs

CASE_A = "C4_PROPOSED"
CASE_B = "C10_DC_JOINT_RISK_P2P"
METRICS = [
    "grid_import_kwh",
    "grid_energy_cost",
    "pv_utilization",
    "curtailment_kwh",
    "peak_grid_kw",
    "p2p_delivered_kwh",
    "reliability",
    "deadline_completion_rate",
]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stress-dir", type=Path, default=INTERMEDIATE / "novelty_stress")
    p.add_argument(
        "--output", type=Path,
        default=INTERMEDIATE / "novelty_statistical_comparison.csv",
    )
    p.add_argument(
        "--units-output", type=Path,
        default=INTERMEDIATE / "novelty_paired_daily_units.csv",
    )
    return p


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _daily(intervals: pd.DataFrame, sessions: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    base = load_config("base")
    timezone = str(base["timezone"])
    dt = float(base["slot_minutes"]) / 60.0
    cases = {CASE_A, CASE_B}
    intervals = intervals.loc[intervals["case"].astype(str).isin(cases)].copy()
    sessions = sessions.loc[sessions["case"].astype(str).isin(cases)].copy()
    metrics = metrics.loc[metrics["case"].astype(str).isin(cases)].copy()
    for frame in (intervals, sessions, metrics):
        if not {"seed", "scenario_id", "case"}.issubset(frame.columns):
            raise ValueError("novelty statistical inputs require seed/scenario_id/case")
    timestamp = pd.to_datetime(intervals["timestamp"], utc=True).dt.tz_convert(timezone)
    intervals["matched_day"] = timestamp.dt.strftime("%Y-%m-%d")
    hours = timestamp.dt.hour.to_numpy()
    tariff = np.where(
        (hours >= 16) & (hours < 21), 0.28,
        np.where((hours >= 8) & (hours < 16), 0.18, 0.12),
    )
    intervals["grid_energy_cost"] = pd.to_numeric(
        intervals["grid_import_kwh"], errors="raise"
    ) * tariff
    keys = ["seed", "scenario_id", "case", "matched_day"]
    energy = intervals.groupby(keys, as_index=False).agg(
        pv_available_kwh=("pv_available_kwh", "sum"),
        pv_used_kwh=("pv_used_kwh", "sum"),
        curtailment_kwh=("pv_curtailment_kwh", "sum"),
        grid_import_kwh=("grid_import_kwh", "sum"),
        p2p_delivered_kwh=("p2p_delivered_kwh", "sum"),
        grid_energy_cost=("grid_energy_cost", "sum"),
    )
    peak = (
        intervals.groupby(keys + ["timestamp"], as_index=False)["grid_import_kwh"].sum()
        .groupby(keys, as_index=False)["grid_import_kwh"].max()
        .rename(columns={"grid_import_kwh": "peak_grid_energy_kwh"})
    )
    peak["peak_grid_kw"] = peak["peak_grid_energy_kwh"] / dt
    energy = energy.merge(peak[keys + ["peak_grid_kw"]], on=keys, validate="one_to_one")
    energy["pv_utilization"] = energy["pv_used_kwh"] / np.maximum(
        energy["pv_available_kwh"], 1e-12
    )
    departure = pd.to_datetime(sessions["departure"], utc=True).dt.tz_convert(timezone)
    sessions["matched_day"] = departure.dt.strftime("%Y-%m-%d")
    service = sessions.groupby(keys, as_index=False).agg(
        requested_kwh=("requested_energy_kwh", "sum"),
        served_kwh=("served_energy_kwh", "sum"),
        unmet_kwh=("unmet_energy_kwh", "sum"),
        deadline_completion_rate=("deadline_complete", "mean"),
    )
    service["reliability"] = service["served_kwh"] / np.maximum(
        service["requested_kwh"], 1e-12
    )
    daily = energy.merge(service, on=keys, how="left", validate="one_to_one")
    daily[["requested_kwh", "served_kwh", "unmet_kwh"]] = daily[
        ["requested_kwh", "served_kwh", "unmet_kwh"]
    ].fillna(0.0)
    daily.loc[daily["requested_kwh"] <= 1e-12, ["reliability", "deadline_completion_rate"]] = np.nan
    feasibility = metrics[["seed", "scenario_id", "case", "feasible_gate"]].copy()
    feasibility["case_feasible_gate"] = feasibility["feasible_gate"].astype(str).str.casefold().isin(
        {"true", "1", "yes", "pass"}
    )
    daily = daily.merge(
        feasibility.drop(columns="feasible_gate"),
        on=["seed", "scenario_id", "case"],
        how="left",
        validate="many_to_one",
    )
    demand = daily.pivot_table(
        index=["seed", "scenario_id", "matched_day"],
        columns="case", values="requested_kwh", aggfunc="sum",
    ).dropna(subset=[CASE_A, CASE_B])
    if not demand.empty and float((demand[CASE_A] - demand[CASE_B]).abs().max()) > 1e-8:
        raise AssertionError("C4 and C10 daily requested EV energy differ")
    daily["data_classification"] = "derived_matched_day_novelty_statistical_unit"
    return daily


def _holm(frame: pd.DataFrame) -> pd.Series:
    valid = frame["wilcoxon_p"].dropna().sort_values()
    output = pd.Series(np.nan, index=frame.index, dtype=float)
    running = 0.0
    count = len(valid)
    for rank, (index, value) in enumerate(valid.items()):
        candidate = min(1.0, float(value) * (count - rank))
        running = max(running, candidate)
        output.loc[index] = running
    return output


def main() -> int:
    args = parser().parse_args()
    ensure_result_dirs()
    directories = sorted(args.stress_dir.glob("seed_*/normal"))
    if not directories:
        raise FileNotFoundError(f"no normal novelty stress runs under {args.stress_dir}")
    intervals = pd.concat([_read(d / "case_interval_results.csv") for d in directories], ignore_index=True)
    sessions = pd.concat([_read(d / "case_session_results.csv") for d in directories], ignore_index=True)
    metrics = pd.concat([_read(d / "case_metrics.csv") for d in directories], ignore_index=True)
    daily = _daily(intervals, sessions, metrics)
    units = ["seed", "scenario_id", "matched_day"]
    comparison = paired_comparison(daily, CASE_A, CASE_B, METRICS, units)
    comparison["holm_adjusted_p"] = _holm(comparison)
    comparison["significant_after_holm"] = comparison["holm_adjusted_p"] <= 0.05
    configured = {int(x) for x in load_config("base")["scenario_seeds"]}
    observed = set(pd.to_numeric(daily["seed"], errors="raise").astype(int))
    comparison["distinct_seed_count"] = len(observed)
    comparison["configured_seed_count"] = len(configured)
    comparison["configured_seed_coverage_complete"] = observed == configured
    feasible = bool(daily.groupby("case")["case_feasible_gate"].all().reindex([CASE_A, CASE_B]).fillna(False).all())
    comparison["comparison_feasibility_gate"] = feasible
    comparison["claim_eligibility"] = "ELIGIBLE" if feasible and observed == configured else "INELIGIBLE"
    comparison["statistical_unit"] = "matched_day_within_scenario_and_seed"
    comparison["data_classification"] = "derived_paired_novelty_statistical_result"
    args.units_output.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.units_output, index=False)
    comparison.to_csv(args.output, index=False)
    print(
        f"matched_units={int(comparison['matched_units'].min())} "
        f"configured_seed_coverage={observed == configured} rows={len(comparison)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
