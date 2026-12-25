from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

from objective3.config import load_config
from objective3.evaluation.stress import standard_stress_scenarios
from objective3.experiments import CaseRunArtifacts, prepare_experiment
from objective3.novelty_experiments import run_novelty_cases, train_probabilistic_forecasts

from .common import ROOT, write_json

CASES = ("C9_SCENARIO_CVAR_MPC", "C10_DC_JOINT_RISK_P2P")


def _baseline_module():
    path = ROOT / "scripts" / "11_run_stress_tests.py"
    scripts_dir = str(path.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("objective3_tsg_baseline_stress", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = _baseline_module()


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _predicted_role(frame: pd.DataFrame, seller_threshold: float, buyer_threshold: float) -> pd.Series:
    buy = pd.to_numeric(frame.get("buy_probability", 0.0), errors="coerce").fillna(0.0)
    sell = pd.to_numeric(frame.get("sell_probability", 0.0), errors="coerce").fillna(0.0)
    result = pd.Series("neutral", index=frame.index, dtype="string")
    result.loc[(sell >= seller_threshold) & (sell > buy)] = "seller"
    result.loc[(buy >= buyer_threshold) & (buy > sell)] = "buyer"
    return result


def _realized_role(frame: pd.DataFrame, tolerance: float) -> pd.Series:
    surplus = pd.to_numeric(frame["pretrade_surplus_kwh"], errors="raise")
    deficit = pd.to_numeric(frame["pretrade_deficit_kwh"], errors="raise")
    result = pd.Series("neutral", index=frame.index, dtype="string")
    result.loc[surplus > tolerance] = "seller"
    result.loc[deficit > tolerance] = "buyer"
    return result


def summarize_market_ablation(artifacts: CaseRunArtifacts, *, seed: int, stress_name: str, days: int) -> pd.DataFrame:
    risk_market = load_config("risk_market")
    seller_threshold = float(risk_market["minimum_seller_confidence"])
    buyer_threshold = float(risk_market["minimum_buyer_confidence"])
    tolerance = float(load_config("base")["numeric_tolerance"])
    rows: list[dict[str, Any]] = []
    for case in CASES:
        intervals = artifacts.intervals.loc[artifacts.intervals["case"].astype(str).eq(case)].copy()
        network = artifacts.network.loc[artifacts.network["case"].astype(str).eq(case)].copy()
        metrics = artifacts.metrics.loc[artifacts.metrics["case"].astype(str).eq(case)]
        if intervals.empty or metrics.empty:
            raise ValueError(f"missing {case} output")
        intervals = intervals.sort_values(["microgrid_id", "timestamp"], kind="stable")
        predicted = _predicted_role(intervals, seller_threshold, buyer_threshold)
        realized = _realized_role(intervals, tolerance)
        role_switches = int(predicted.groupby(intervals["microgrid_id"], sort=False).apply(lambda s: s.ne(s.shift()).sum() - 1).clip(lower=0).sum())
        planned_sell = pd.to_numeric(intervals["planned_sell_kwh"], errors="raise").clip(lower=0)
        planned_buy = pd.to_numeric(intervals["planned_buy_kwh"], errors="raise").clip(lower=0)
        sent = pd.to_numeric(intervals["p2p_sent_kwh"], errors="raise").clip(lower=0)
        delivered = pd.to_numeric(intervals["p2p_delivered_kwh"], errors="raise").clip(lower=0)
        trade_rows = network.loc[network.get("network_record_type", "").astype(str).ne("interval_state")].copy() if not network.empty else pd.DataFrame()
        proposed = pd.to_numeric(trade_rows.get("proposed_kwh", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
        approved = pd.to_numeric(trade_rows.get("approved_sent_kwh", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
        prices = pd.to_numeric(trade_rows.get("unit_energy_price", pd.Series(dtype=float)), errors="coerce").dropna()
        base = metrics.iloc[0].to_dict()
        rows.append({
            "seed": int(seed), "stress_name": stress_name, "evaluation_days": int(days), "case": case,
            "interval_rows": int(len(intervals)),
            "wrong_role_count": int(predicted.ne(realized).sum()),
            "role_switch_count": role_switches,
            "mean_role_confidence": float(pd.to_numeric(intervals.get("role_confidence", 0.0), errors="coerce").fillna(0.0).mean()),
            "seller_overcommitment_kwh": float((sent - planned_sell).clip(lower=0).sum()),
            "buyer_overcommitment_kwh": float((delivered - planned_buy).clip(lower=0).sum()),
            "planned_realized_trade_gap_kwh": float((sent - planned_sell).abs().sum() + (delivered - planned_buy).abs().sum()),
            "proposed_trade_kwh": float(proposed.sum()),
            "approved_trade_kwh": float(approved.sum()),
            "network_backoff_kwh": float((proposed - approved).clip(lower=0).sum()),
            "trade_count": int(len(trade_rows)),
            "rejected_trade_count": int((approved <= tolerance).sum()) if len(trade_rows) else 0,
            "p2p_price_std": float(prices.std(ddof=0)) if len(prices) else 0.0,
            **{key: base.get(key) for key in (
                "grid_import_kwh", "grid_energy_cost", "peak_grid_kw", "p2p_delivered_kwh",
                "fairness_jain", "reliability", "deadline_completion_rate", "served_kwh", "unmet_kwh",
            )},
        })
    return pd.DataFrame(rows)


GATE_FIELDS = (
    "reliability_gate", "deadline_gate", "conservation_gate", "pv_limit_gate",
    "network_gate", "settlement_gate", "feasible_gate",
)
LIMIT_FIELDS = (
    "scheduler_grid_limit_kw_per_mg", "scheduler_exchange_limit_kw_per_mg",
    "reference_branch_limit_scale", "reference_outaged_branch_ids_json",
    "reference_line_outage_active",
)


def add_market_audit_fields(summary: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Preserve eligibility and the within-case rejection denominator in exports."""
    data = summary.merge(metrics[["case", *GATE_FIELDS, *LIMIT_FIELDS]], on="case",
                         validate="one_to_one", how="left")
    if not all(pd.api.types.is_bool_dtype(data[k]) for k in GATE_FIELDS):
        raise ValueError("invalid case-level gate flags")
    if not data[list(GATE_FIELDS[:-1])].all(axis=1).equals(data["feasible_gate"]):
        raise ValueError("inconsistent feasibility flags")
    data["rejection_fraction"] = data["rejected_trade_count"] / data["trade_count"].where(
        data["trade_count"].gt(0)
    )
    return data


def market_cache_matches_limits(cached: pd.DataFrame, scenario, days: int, seed: int) -> bool:
    """A requested setting in an old run manifest is insufficient evidence of its use."""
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
    }
    if (len(cached) != 2 or "case" not in cached or set(cached["case"]) != set(CASES)
            or not all(k in cached and cached[k].notna().all() and cached[k].eq(v).all()
                       for k, v in expected.items())
            or not all(k in cached and pd.api.types.is_bool_dtype(cached[k]) for k in GATE_FIELDS)
            or not {"trade_count", "rejected_trade_count", "rejection_fraction"}.issubset(cached)):
        return False
    rate = cached["rejected_trade_count"] / cached["trade_count"].where(cached["trade_count"].gt(0))
    return (cached[list(GATE_FIELDS[:-1])].all(axis=1).equals(cached["feasible_gate"])
            and np.allclose(rate, cached["rejection_fraction"], atol=1e-12, rtol=0, equal_nan=True))


def run_market_ablation(*, seeds: list[int], scenarios: list[str], days: int, output_dir: Path, force: bool = False) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    implemented = {item.name: item for item in standard_stress_scenarios()}
    missing = [name for name in scenarios if name not in implemented]
    if missing:
        raise ValueError(f"unknown stress scenarios: {missing}")
    parts: list[pd.DataFrame] = []
    errors: list[dict[str, Any]] = []
    for seed in seeds:
        prepared = probabilistic = None
        for name in scenarios:
            run_dir = output_dir / f"seed_{seed}" / _slug(name)
            summary_path = run_dir / "market_ablation_metrics.csv"
            if not force and summary_path.is_file():
                cached = pd.read_csv(summary_path)
                if market_cache_matches_limits(cached, implemented[name], days, seed):
                    parts.append(cached)
                    print(f"seed={seed} scenario={name} cache_hit=true")
                    continue
            try:
                if probabilistic is None:
                    prepared = prepare_experiment(seed)
                    probabilistic = train_probabilistic_forecasts(prepared)
                stressed, excluded = BASELINE._bounded_prepared(prepared, implemented[name], days)
                run_config = BASELINE._matched_case_run_config(implemented[name])
                artifacts = run_novelty_cases(stressed, probabilistic, cases=CASES, run_config=run_config)
                run_dir.mkdir(parents=True, exist_ok=True)
                artifacts.intervals.to_csv(run_dir / "case_interval_results.csv", index=False)
                artifacts.network.to_csv(run_dir / "network_validated_trades.csv", index=False)
                artifacts.settlement.to_csv(run_dir / "settlement.csv", index=False)
                artifacts.metrics.to_csv(run_dir / "case_metrics.csv", index=False)
                summary = summarize_market_ablation(artifacts, seed=seed, stress_name=name, days=days)
                summary = add_market_audit_fields(summary, artifacts.metrics)
                if not market_cache_matches_limits(summary, implemented[name], days, seed):
                    raise ValueError("effective market settings differ from the requested scenario")
                summary.to_csv(summary_path, index=False)
                write_json(run_dir / "run_metadata.json", {
                    "schema_version":"objective3.tsg-market-ablation-run.v2", "seed":seed,
                    "stress_name":name, "evaluation_days":days, "cases":list(CASES),
                    "excluded_session_count":int(excluded), "matched_case_run_config":run_config.as_dict(),
                })
                parts.append(summary)
                print(f"seed={seed} scenario={name} status=completed")
            except Exception as exc:
                errors.append({"seed":seed,"stress_name":name,"error":f"{type(exc).__name__}: {exc}"})
                print(f"seed={seed} scenario={name} status=error reason={type(exc).__name__}: {exc}")
    result = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
    result.to_csv(output_dir / "market_ablation_summary.csv", index=False)
    if not result.empty:
        index = ["seed", "stress_name", "evaluation_days"]
        value_cols = [c for c in result.columns if c not in {*index, "case", *GATE_FIELDS, *LIMIT_FIELDS} and pd.api.types.is_numeric_dtype(result[c])]
        wide = result.pivot(index=index, columns="case", values=value_cols)
        paired = pd.DataFrame(index=wide.index)
        flags = result.pivot(index=index, columns="case", values="feasible_gate")
        paired["C9_eligible"] = flags[CASES[0]]
        paired["C10_eligible"] = flags[CASES[1]]
        paired["both_eligible"] = paired["C9_eligible"] & paired["C10_eligible"]
        for metric in value_cols:
            c9 = (metric, CASES[0]); c10 = (metric, CASES[1])
            if c9 in wide.columns and c10 in wide.columns:
                paired[f"{metric}_c10_minus_c9"] = wide[c10] - wide[c9]
        paired.reset_index().to_csv(output_dir / "market_ablation_paired.csv", index=False)
    write_json(output_dir / "market_ablation_metadata.json", {
        "schema_version":"objective3.tsg-market-ablation-summary.v2", "seeds":seeds,
        "scenarios":scenarios, "evaluation_days":days,
        "expected_rows":len(seeds)*len(scenarios)*len(CASES), "observed_rows":len(result),
        "errors":errors,
    })
    if errors:
        raise RuntimeError(f"market ablation contains {len(errors)} failed runs")
    return result
