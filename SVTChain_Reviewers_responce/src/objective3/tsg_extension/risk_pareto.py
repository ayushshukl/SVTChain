from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from objective3.config import load_config
from objective3.experiments import prepare_experiment
from objective3.market.pricing import time_of_use_grid_price
from objective3.novelty_experiments import read_novelty_forecast_outputs, run_novelty_cases, write_novelty_case_outputs

from .common import authoritative_root, read_json, temporary_config_profile, write_json

CASE = "C10_DC_JOINT_RISK_P2P"


def settings_from_config(config: dict[str, Any]) -> list[dict[str, Any]]:
    ref = dict(config["reference"])
    raw = []
    for value in config["cvar_weights"]:
        raw.append({**ref, "cvar_weight":float(value), "study":"cvar_weight"})
    for value in config["cvar_alphas"]:
        raw.append({**ref, "cvar_alpha":float(value), "study":"cvar_alpha"})
    for value in config["scenario_counts"]:
        raw.append({**ref, "scenario_count":int(value), "study":"scenario_count"})
    unique: dict[tuple[float,float,int], dict[str, Any]] = {}
    for row in raw:
        key=(float(row["cvar_weight"]),float(row["cvar_alpha"]),int(row["scenario_count"]))
        unique.setdefault(key,row)
    return list(unique.values())


def _setting_id(row: dict[str, Any]) -> str:
    return f"w{row['cvar_weight']:.2f}_a{row['cvar_alpha']:.2f}_s{int(row['scenario_count'])}".replace(".","p")


def _profiles_for_setting(
    base_risk: dict[str, Any],
    base_probabilistic: dict[str, Any],
    setting: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Create the exact configs used by one Pareto setting."""

    risk_profile = dict(base_risk)
    risk_profile.update(
        {
            "cvar_weight": float(
                setting["cvar_weight"]
            ),
            "cvar_alpha": float(
                setting["cvar_alpha"]
            ),
            "scenario_count": int(
                setting["scenario_count"]
            ),
        }
    )

    probabilistic_profile = dict(
        base_probabilistic
    )

    # The scenario provider reads scenario_count from
    # probabilistic_forecasting, not risk_scheduler.
    probabilistic_profile["scenario_count"] = int(
        setting["scenario_count"]
    )

    return {
        "risk_scheduler": risk_profile,
        "probabilistic_forecasting": (
            probabilistic_profile
        ),
    }


def _daily_cost(intervals: pd.DataFrame) -> pd.Series:
    """Apply the tariff and form calendar days in the same configured zone.

    Require aware input so a local midnight cannot silently become UTC.
    """
    clock = str(load_config("base")["timezone"])
    raw = intervals["timestamp"]
    if raw.empty or raw.isna().any() or not raw.astype(str).str.contains(
        r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True
    ).all():
        raise ValueError("risk costs require nonempty timezone-aware timestamps")
    local = pd.to_datetime(raw, utc=True, errors="raise").dt.tz_convert(clock)
    imported = pd.to_numeric(intervals["grid_import_kwh"], errors="raise")
    if not np.isfinite(imported).all() or (imported < -1e-9).any():
        raise ValueError("invalid import in risk cost records")
    tariff = local.map(lambda t: float(time_of_use_grid_price(t.to_pydatetime())))
    return (imported * tariff).groupby(local.dt.date, sort=True).sum()


def corrected_calendar(intervals: pd.DataFrame, total: float) -> tuple[pd.Series, dict]:
    daily = _daily_cost(intervals)
    if not np.isclose(daily.sum(), total, atol=1e-7, rtol=1e-10):
        raise ValueError("local-day totals do not reconcile to the controller grid cost")
    return daily, {
        "daily_cost_mean": float(daily.mean()),
        "daily_cost_p95": float(daily.quantile(.95)),
        "daily_cost_worst": float(daily.max()),
        "tariff_timezone": str(load_config("base")["timezone"]),
        "local_days": len(daily),
    }


def run_risk_pareto(*, config: dict[str, Any], output_dir: Path, authoritative: Path | None = None, force: bool = False) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    authoritative = authoritative or authoritative_root()
    input_dir = authoritative / "intermediate"
    probabilistic = read_novelty_forecast_outputs(input_dir)
    prepared = prepare_experiment(int(config["seed"]))
    base_risk = load_config("risk_scheduler")
    base_probabilistic = load_config(
        "probabilistic_forecasting"
    )
    prior_config = os.environ.get(
        "OBJECTIVE3_CONFIG_ROOT"
    )
    summaries: list[dict[str, Any]] = []
    try:
        for setting in settings_from_config(config):
            identifier = _setting_id(setting)
            run_dir = output_dir / identifier
            metrics_path = run_dir / "novelty_case_metrics.csv"
            if not force and metrics_path.is_file():
                metric = pd.read_csv(metrics_path).iloc[0].to_dict()
                extra = read_json(run_dir / "pareto_metrics.json")
                # Never reuse a UTC-era daily summary without checking its source.
                interval_path = run_dir / "novelty_case_interval_results.csv"
                if not interval_path.is_file():
                    raise FileNotFoundError(f"Missing interval evidence for {identifier}. Restore it or use --force.")
                daily, revised = corrected_calendar(pd.read_csv(interval_path, usecols=["timestamp", "grid_import_kwh"]), float(metric["grid_energy_cost"]))
                daily.rename("grid_energy_cost").to_csv(run_dir / "daily_local.csv", index_label="date")
                extra.update(revised)
                write_json(run_dir / "pareto_metrics.json", extra)
                summaries.append({**setting,"setting_id":identifier,**metric,**extra})
                print(f"setting={identifier} cache_hit=true")
                continue
            profiles = _profiles_for_setting(
                base_risk,
                base_probabilistic,
                setting,
            )

            with temporary_config_profile(
                profiles,
                output_dir / "config_profiles",
            ) as cfg_root:
                os.environ["OBJECTIVE3_CONFIG_ROOT"] = str(cfg_root)
                artifacts = run_novelty_cases(prepared, probabilistic, cases=(CASE,))
            run_dir.mkdir(parents=True, exist_ok=True)
            write_novelty_case_outputs(artifacts, run_dir)
            intervals = artifacts.intervals

            observed_scenario_counts = sorted(
                {
                    int(value)
                    for value in pd.to_numeric(
                        intervals.get(
                            "scenario_count",
                            pd.Series(dtype=float),
                        ),
                        errors="coerce",
                    )
                    .dropna()
                    .tolist()
                    if int(value) > 0
                }
            )

            requested_scenario_count = int(
                setting["scenario_count"]
            )

            if observed_scenario_counts != [
                requested_scenario_count
            ]:
                raise RuntimeError(
                    "Pareto scenario-count setting "
                    "was not applied: "
                    f"requested="
                    f"{requested_scenario_count}; "
                    f"observed="
                    f"{observed_scenario_counts}"
                )

            daily, revised = corrected_calendar(intervals, float(artifacts.metrics.iloc[0]["grid_energy_cost"]))
            daily.rename("grid_energy_cost").to_csv(run_dir / "daily_local.csv", index_label="date")
            network = artifacts.network
            trade_rows = network.loc[network.get("network_record_type", "").astype(str).ne("interval_state")].copy() if not network.empty else pd.DataFrame()
            proposed = pd.to_numeric(trade_rows.get("proposed_kwh", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
            approved = pd.to_numeric(trade_rows.get("approved_sent_kwh", pd.Series(dtype=float)), errors="coerce").fillna(0.0)
            extra = {
                **revised,
                "mean_cvar_value":float(pd.to_numeric(intervals.get("cvar_value",0.0),errors="coerce").fillna(0).mean()),
                "p95_cvar_value":float(pd.to_numeric(intervals.get("cvar_value",0.0),errors="coerce").fillna(0).quantile(0.95)),
                "mean_expected_risk_cost":float(pd.to_numeric(intervals.get("expected_risk_cost",0.0),errors="coerce").fillna(0).mean()),
                "action_change_kwh_total":float(pd.to_numeric(intervals.get("action_change_kwh",0.0),errors="coerce").fillna(0).sum()),
                "network_backoff_kwh":float((proposed-approved).clip(lower=0).sum()),
                "optimizer_runtime_p95_ms":float(pd.to_numeric(intervals.get("optimizer_runtime_ms",0.0),errors="coerce").fillna(0).quantile(0.95)),
                "observed_scenario_count": int(
                    requested_scenario_count
                ),
            }
            write_json(run_dir / "pareto_metrics.json", extra)
            metric = artifacts.metrics.iloc[0].to_dict()
            summaries.append({**setting,"setting_id":identifier,**metric,**extra})
            print(f"setting={identifier} status=completed")
    finally:
        if prior_config is None:
            os.environ.pop("OBJECTIVE3_CONFIG_ROOT", None)
        else:
            os.environ["OBJECTIVE3_CONFIG_ROOT"] = prior_config
    result = pd.DataFrame(summaries).sort_values(["study","cvar_weight","cvar_alpha","scenario_count"],kind="stable")
    result.to_csv(output_dir / "risk_pareto_summary.csv", index=False)
    write_json(output_dir / "risk_pareto_metadata.json", {
        "schema_version":"objective3.tsg-risk-pareto-summary.v1",
        "settings":settings_from_config(config), "observed_rows":len(result),
    })
    return result
