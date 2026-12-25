#!/usr/bin/env python3
"""Refresh exactly the C10 interventions whose scheduler bounds were overridden."""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

from _bootstrap import ROOT
import numpy as np
import pandas as pd
from objective3.config import load_config
from objective3.evaluation.stress import standard_stress_scenarios
from objective3.experiments import prepare_experiment
from objective3.novelty_experiments import (
    run_novelty_cases, train_probabilistic_forecasts, risk_distribution_provider,
)
from objective3.tsg_extension.market_ablation import BASELINE

C4 = "C4_PROPOSED"
C10 = "C10_DC_JOINT_RISK_P2P"
DAYS = 3
SEEDS = tuple(load_config("base")["scenario_seeds"])
STRESS = tuple(s for s in standard_stress_scenarios() if
              s.name in load_config("scenarios")["stress"]["named"] and
              (s.grid_limit_scale != 1 or s.exchange_limit_scale != 1))
NAMES = tuple(s.name for s in STRESS)
ARCHIVE = ROOT / "results_transaction_authoritative/tables/Table_N10_risk_stress_summary.csv"
TARGET = ROOT / "results_targeted/stress"
KEY = ["seed", "stress_name", "case"]
DESCRIPTIVE = ["requested_kwh", "grid_import_kwh", "grid_energy_cost", "peak_grid_kw",
               "p2p_delivered_kwh", "curtailment_kwh", "pv_utilization", "fairness_jain",
               "reliability", "deadline_completion_rate", "served_kwh", "unmet_kwh"]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(frame, path):
    if path.suffix == ".gz":
        frame.to_csv(path, compression={"method":"gzip","compresslevel":4,"mtime":0}, index=False)
    else:
        frame.to_csv(path, index=False)


def require(test, what):
    if not test:
        raise ValueError(what)


def equal(val, ref, field, tol=1e-7):
    if not np.isclose(float(val), float(ref), atol=tol, rtol=0):
        raise ValueError(f"{field} mismatch {val} versus {ref}")


def forecast_window(probabilistic, timeline):
    """Restrict cache keys to scored origins, retaining every horizon and calibration residual."""
    times = pd.DatetimeIndex(timeline)
    origins = times[times < times.min() + pd.Timedelta(days=DAYS)]

    def select(frame):
        keys = pd.to_datetime(frame["forecast_origin"], utc=True)
        return frame.loc[keys.isin(origins)].copy()

    def select_store(store):
        return {mg: replace(entry, predictions=select(entry.predictions)) for mg, entry in store.items()}

    ev = probabilistic.structured_ev
    structured = replace(ev, arrival_probability=select(ev.arrival_probability),
                         arrival_count=select_store(ev.arrival_count),
                         arrival_energy=select_store(ev.arrival_energy), dwell=select_store(ev.dwell))
    return replace(probabilistic, calibrated_predictions=select(probabilistic.calibrated_predictions),
                   structured_ev=structured)


def run_seed(prepared, probabilistic, destination=TARGET):
    """Run all four conditions with a single compiled provider for this seed."""
    seed = int(prepared.scenario.seed)
    require(seed in SEEDS, "unexpected scenario seed")
    print(f"seed={seed} compiling archived design from included ACN and GHI sources", flush=True)
    historical = pd.read_csv(ARCHIVE).set_index(KEY)
    t0 = time.perf_counter()
    provider = risk_distribution_provider(forecast_window(probabilistic, prepared.timeline))
    print(f"seed={seed} provider_seconds={time.perf_counter()-t0:.3f}", flush=True)
    # The deterministic raw draw depends only on forecast origin and horizon.
    # The measured state and the stress-specific recourse are applied afterwards
    # in simulate_receding_horizon. No LP solution or measured state is cached.
    provider = replace(provider, scenarios=lru_cache(maxsize=288)(provider.scenarios))
    for scenario in sorted(STRESS, key=lambda s: s.name):
        started = time.perf_counter()
        name = scenario.name
        run = destination / f"seed_{seed}" / name
        run.mkdir(parents=True, exist_ok=True)
        stressed, excluded = BASELINE._bounded_prepared(prepared, scenario, DAYS)
        cfg = BASELINE._matched_case_run_config(scenario)
        c4 = historical.loc[(seed, name, C4)]
        old_c10 = historical.loc[(seed, name, C10)]
        for key in ("scheduler_grid_limit_kw_per_mg", "scheduler_exchange_limit_kw_per_mg",
                    "reference_branch_limit_scale"):
            equal(getattr(cfg,key), c4[key], "C4 archive " + key)
        equal(stressed.sessions.requested_energy_kwh.sum(), c4.requested_kwh, "C4 demand")
        equal(stressed.scenario.pv[[f"MG{i}" for i in range(1,6)]].sum().sum()/4,
              c4.pv_available_kwh, "C4 PV")
        prerecord = []
        art = run_novelty_cases(
            stressed, probabilistic, cases=(C10,), run_config=cfg, compiled_risk_provider=provider,
            record_before_market=prerecord.append if name=="forecast_error_congestion" else None,
        )
        BASELINE._tag_artifacts(art, name, DAYS)
        m = art.metrics.iloc[0]
        print(f"seed={seed} stress={name} grid={m.grid_import_kwh:.9f} "
              f"cost={m.grid_energy_cost:.9f} peak={m.peak_grid_kw:.9f} "
              f"gate={m.feasible_gate} seconds={time.perf_counter()-started:.3f}", flush=True)
        outputs = {
            "case_interval_results.csv.gz": art.intervals,
            "case_session_results.csv.gz": art.sessions,
            "network_validated_trades.csv.gz": art.network,
            "settlement.csv.gz": art.settlement,
            "runtime.csv.gz": art.runtime,
            "case_metrics.csv": art.metrics,
        }
        if prerecord:
            outputs["pre_market.csv.gz"] = prerecord[0]
        for filename, data in outputs.items():
            save(data, run / filename)
        metadata = {
            "schema_version":"objective3.corrected-stress.v2", "seed": seed, "stress_name": name,
            "days": DAYS, "stress_parameters": scenario.__dict__, "applied": cfg.as_dict(),
            "perturbation_excluded_sessions": int(excluded), "original_summary_sha256": digest(ARCHIVE),
            "base_scenario_sha256":prepared.scenario.metadata["fingerprint_sha256"],
            "archive_stressed_input_sha256": str(old_c10.scenario_fingerprint_sha256),
            "current_stressed_input_sha256": stressed.scenario.metadata["fingerprint_sha256"],
            "forecast_scope":"full original seed, fitted once before intervention",
            "c4_source":"archived matched C4 summary with effective limits, demand and PV cross-checked",
            "artifacts":{key:digest(run/key) for key in sorted(outputs)},
        }
        (run / "metadata.json").write_text(json.dumps(metadata,indent=2,sort_keys=True)+"\n")


def valid_output(folder, seed, scenario):
    """Check the recorded design and every saved stream before reusing a completed run."""
    receipt = folder / "metadata.json"
    if not receipt.is_file():
        return False
    meta = json.loads(receipt.read_text())
    cfg = BASELINE._matched_case_run_config(scenario)
    expected = {"case_interval_results.csv.gz", "case_session_results.csv.gz", "case_metrics.csv",
                "network_validated_trades.csv.gz", "settlement.csv.gz", "runtime.csv.gz"}
    if scenario.name == "forecast_error_congestion":
        expected.add("pre_market.csv.gz")
    return (
        meta.get("schema_version") == "objective3.corrected-stress.v2"
        and meta.get("seed") == seed and meta.get("days") == DAYS
        and meta.get("stress_name") == scenario.name and meta.get("stress_parameters") == scenario.__dict__
        and meta.get("applied") == json.loads(json.dumps(cfg.as_dict()))
        and meta.get("original_summary_sha256") == digest(ARCHIVE)
        and set(meta.get("artifacts", {})) == expected
        and all((folder / key).is_file() and digest(folder / key) == value
                for key, value in meta["artifacts"].items())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--output", type=Path, default=TARGET)
    p.add_argument("--force", action="store_true", help="Recompute even if all archived outputs exist")
    args = p.parse_args()
    folder = args.output / f"seed_{args.seed}"
    if not args.force and all(valid_output(folder / sc.name, args.seed, sc) for sc in STRESS):
        print(f"seed={args.seed} verified existing output hashes, skipping. Use --force for a fresh fit.")
        return
    t0 = time.perf_counter()
    print(f"seed={args.seed} preparing source data", flush=True)
    prepared = prepare_experiment(args.seed)
    print(f"seed={args.seed} prepared_seconds={time.perf_counter()-t0:.3f}", flush=True)
    probabilistic = train_probabilistic_forecasts(prepared)
    print(f"seed={args.seed} forecast_and_prep_seconds={time.perf_counter()-t0:.3f}", flush=True)
    run_seed(prepared, probabilistic, args.output)


if __name__ == "__main__":
    main()
