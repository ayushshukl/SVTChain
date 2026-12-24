#!/usr/bin/env python3
"""Reconcile the four corrected interventions against their archived paired C4 inputs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import json
import importlib.util

from _bootstrap import ROOT
from objective3.evaluation.metrics import summarize_case
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

spec = importlib.util.spec_from_file_location("targeted_stress", Path(__file__).with_name("21_targeted_stress.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
C4, C10, KEY = study.C4, study.C10, study.KEY
require, equal = study.require, study.equal
RAW = ROOT / "results_transaction_authoritative/intermediate/novelty_stress"
TOLERANCE = 1e-7
GATES = ["reliability_gate", "deadline_gate", "conservation_gate", "pv_limit_gate",
         "network_gate", "settlement_gate", "feasible_gate"]
LIMITS = ["scheduler_grid_limit_kw_per_mg", "scheduler_exchange_limit_kw_per_mg", "reference_branch_limit_scale"]


def read(path, usecols=None):
    if not path.is_file() and path.with_name(path.name + ".gz").is_file():
        path=path.with_name(path.name+".gz")
    return pd.read_csv(path, low_memory=False, float_precision="round_trip", usecols=usecols)


def checked_array(ref, current, label):
    a=np.asarray(ref,float)
    b=np.asarray(current,float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),label)
    require(np.allclose(a,b,rtol=0,atol=TOLERANCE),label)
    return float(np.max(abs(a-b),initial=0.0))


def checked_keys(frame, n, keys):
    require(len(frame)==n and not frame.duplicated(keys).any(),f"Invalid row set {keys}, {len(frame)}")


def verify_one(run, prior, metrics, c4, old10, scenario):
    require(study.valid_output(run, int(c4.seed), scenario), "invalid metadata or file hash " + str(run))
    meta = json.loads((run / "metadata.json").read_text())
    require(meta["original_summary_sha256"]==study.digest(study.ARCHIVE), "N10 changed")
    require(meta["seed"]==int(c4.seed) and meta["stress_name"]==scenario.name,"identity mismatch")
    require(int(meta["days"])==study.DAYS and int(c4.evaluation_days)==study.DAYS,"day mismatch")
    name = scenario.name
    cfg = study.BASELINE._matched_case_run_config(scenario)
    ms = metrics.iloc[0]
    require(len(metrics)==1 and ms["case"]==C10 and ms.seed==c4.seed and ms.stress_name==name, "new run key")
    require(c4.scenario_id==ms.scenario_id and ms.stress_status=="COMPLETED_SIMULATION", "scenario mismatch")
    rows = read(run/"case_interval_results.csv.gz").sort_values(["timestamp","microgrid_id"])
    sched = read(run/"case_session_results.csv.gz").sort_values("session_id")
    net = read(run/"network_validated_trades.csv.gz")
    money = read(run/"settlement.csv.gz")
    runtime = read(run/"runtime.csv.gz")
    checked_keys(runtime, study.DAYS*96, ["timestamp"])
    require(set(runtime.timestamp)==set(rows.timestamp), "runtime origin mismatch")
    require(runtime.decision_path_applicable.eq(runtime.decision_path_complete).all() and
            set(runtime.loc[runtime.decision_path_applicable,"timestamp"]) ==
            set(rows.loc[rows.optimizer_status.str.startswith("optimal"),"timestamp"]),
            "incomplete active run path")
    require(runtime.full_loop_runtime_ms.gt(0).all() and runtime.optimizer_runtime_ms.ge(0).all(),"invalid runtime")
    # Rebuild every numeric result from the persisted rows, then independently
    # check energy, tariffs, gates, and limits below.
    rebuilt = summarize_case(C10,rows,sched,runtime,money,net)
    for key, result in rebuilt.items():
        if key=="case":
            require(result==ms["case"], "rebuilt case")
        elif pd.isna(result):
            require(pd.isna(ms[key]),"metric availability "+key)
        else:
            equal(result,ms[key],"recomputed "+key)
    for frame in (rows,sched,net,money,runtime):
        require(frame["case"].eq(C10).all() and frame.seed.eq(ms.seed).all() and
                frame.stress_name.eq(name).all() and frame.evaluation_days.eq(study.DAYS).all(),
                "record identity mismatch")
    states = net[net.network_record_type.eq("interval_state")]
    trades = net[net.network_record_type.eq("trade")]
    days = study.DAYS
    checked_keys(rows, days*96*5, ["timestamp","microgrid_id"])
    checked_keys(states, days*96, ["timestamp"])
    require(rows.timestamp.nunique()==days*96 and rows.groupby("timestamp").size().eq(5).all(),"time axis mismatch")
    require(set(states.timestamp)==set(rows.timestamp), "power-flow timestamp mismatch")
    require(pd.to_datetime(states.timestamp).sort_values().diff().dropna().eq(pd.Timedelta(minutes=15)).all(),"time gaps")
    require(net.network_record_type.isin(["interval_state","trade"]).all(),"unknown network records")
    require(rows.optimizer_status.isin(["optimal","optimal_highs_dual_simplex_retry","baseline"]).all(), "unexpected LP outcome")
    require(states.post_converged.all() and states.network_interval_feasible.all(), "invalid AC output")
    require(states.post_voltage_violations.sum()==0 and states.post_current_violations.sum()==0,"network violation")
    require(states.post_power_balance_residual_kwh.abs().max() <= 1e-6, "AC residual")
    require(ms.settlement_gate and ms.conservation_gate and ms.network_gate and ms.pv_limit_gate,"non-service gate failed")
    for frame in (rows, sched, net, money, runtime):
        require(frame.reference_outaged_branch_ids_json.eq("[]").all() and
                frame.reference_line_outage_active.eq(False).all(), "unexpected outage flag")
    for k in LIMITS:
        equal(c4[k],getattr(cfg,k),f"{k} C4")
        equal(ms[k],c4[k],f"{k} C10")
        for frame in (rows,sched,net,money,runtime):
            require(frame[k].notna().all() and frame[k].eq(ms[k]).all(),f"{k} row mismatch")
    old = read(prior/"case_interval_results.csv", usecols=["case","timestamp","microgrid_id",
            "pv_available_kwh","parent_raw_scenario_sha256","grid_import_kwh","scheduled_kwh",
            "structured_ev_expected_kwh","structured_ev_scenario_sha256",
            "p2p_delivered_kwh",*LIMITS])
    old4 = old[old.case.eq(C4)].sort_values(["timestamp","microgrid_id"])
    old10_rows = old[old.case.eq(C10)].sort_values(["timestamp","microgrid_id"])
    require(len(old4)==len(rows)==len(old10_rows),"raw prior rows")
    for k in LIMITS:
        require(old4[k].eq(c4[k]).all(),f"old C4 limit {k}")
    for k in ["timestamp","microgrid_id"]:
        require(np.array_equal(old4[k],rows[k]) and np.array_equal(old10_rows[k],rows[k]),f"raw axes {k}")
    max_pv_diff = checked_array(old4.pv_available_kwh,rows.pv_available_kwh,"period-by-period C4 PV")
    checked_array(old10_rows.pv_available_kwh,rows.pv_available_kwh, "prior C10 PV")
    old_s = read(prior/"case_session_results.csv")
    old4_s = old_s[old_s.case.eq(C4)].sort_values("session_id")
    checked_keys(sched,len(old4_s),["session_id"])
    for k in ["session_id","microgrid_id","arrival","departure"]:
        require(np.array_equal(sched[k],old4_s[k]),f"session fields {k}")
    max_req_diff=checked_array(sched.requested_energy_kwh,old4_s.requested_energy_kwh,"session demand")
    for group, reference in ((rows,ms),(old4,c4),(old10_rows,old10)):
        equal(group.pv_available_kwh.sum(),reference.pv_available_kwh,"PV")
        equal(group.grid_import_kwh.sum(),reference.grid_import_kwh,"purchases")
        equal(group.scheduled_kwh.sum(),reference.served_kwh,"served")
        equal(group.p2p_delivered_kwh.sum(),reference.p2p_delivered_kwh,"delivered")
        equal(group.groupby("timestamp").grid_import_kwh.sum().max()*4,reference.peak_grid_kw,"peak")
        hour=pd.to_datetime(group.timestamp,utc=True).dt.tz_convert("America/Los_Angeles").dt.hour
        tariff = np.select([hour.between(16,20),hour.between(8,15)],[.28,.18],default=.12)
        equal((group.grid_import_kwh*tariff).sum(),reference.grid_energy_cost,"cost")
    equal(sched.requested_energy_kwh.sum(),ms.requested_kwh,"requests")
    equal(sched.served_energy_kwh.sum(),ms.served_kwh,"sessions served")
    equal(sched.unmet_energy_kwh.sum(),ms.unmet_kwh,"sessions unmet")
    equal(sched.deadline_complete.mean(),ms.deadline_completion_rate,"deadline fraction")
    equal(ms.reliability,ms.served_kwh/ms.requested_kwh,"served share")
    require(ms.reliability_gate==(ms.reliability>=0.999999) and
            ms.deadline_gate==(ms.deadline_completion_rate>=0.999999),"service eligibility")
    require(ms.feasible_gate==all(ms[k] for k in GATES[:-1]),"combined gate")
    checked_array(sched.requested_energy_kwh,sched.unmet_energy_kwh+sched.served_energy_kwh,"energy identity")
    residual=checked_array(rows.pv_available_kwh+rows.grid_import_kwh+rows.p2p_delivered_kwh,
            rows.scheduled_kwh+rows.pv_curtailment_kwh+rows.p2p_sent_kwh,"interval energy")
    require((money.sent_mwh==money.received_mwh+money.loss_mwh).all(),"ledger energy")
    require((money.buyer_payment_microcurrency==money.seller_credit_microcurrency+money.network_charge_microcurrency).all(),"ledger money")
    approved=trades[trades.approved_sent_kwh>1e-8]
    merged=approved.merge(money,on="trade_id",validate="one_to_one",how="inner")
    require(len(merged)==len(approved)==len(money),"unpaired trade")
    checked_array(merged.approved_sent_kwh,merged.received_kwh+merged.loss_kwh,"AC trade")
    max_rounding=float(max((merged.received_kwh*1e6-merged.received_mwh).abs().max(),
                           (merged.approved_sent_kwh*1e6-merged.sent_mwh).abs().max()))
    require(max_rounding<=1.00001, "mWh linkage")
    if name=="forecast_error_congestion":
        require((run/"pre_market.csv.gz").is_file(),"ablation schedule missing")
    grid=ms.scheduler_grid_limit_kw_per_mg
    exchange=ms.scheduler_exchange_limit_kw_per_mg
    planned_grid=rows.planned_grid_kwh.max()*4
    planned_p2p=rows[["planned_buy_kwh","planned_sell_kwh"]].max().max()*4
    actual_grid=rows.grid_import_kwh.max()*4
    actual_p2p=rows[["p2p_delivered_kwh","p2p_sent_kwh"]].max().max()*4
    require(max(planned_grid,actual_grid)<=grid+1e-5 and max(planned_p2p,actual_p2p)<=exchange+1e-5,"limit exceeded")
    orig_hash=old10_rows.parent_raw_scenario_sha256.fillna("").to_numpy()
    current_hash=rows.parent_raw_scenario_sha256.fillna("").to_numpy()
    active_both=(orig_hash!="") & (current_hash!="")
    require(active_both.any(), "no common active origin")
    ev_current=rows.structured_ev_expected_kwh.to_numpy()[active_both]
    ev_prior=old10_rows.structured_ev_expected_kwh.to_numpy()[active_both]
    structured_diff=np.abs(ev_current-ev_prior)
    require(np.isfinite(structured_diff).all(), "missing EV forecast on shared origin")
    structured_equal=(rows.structured_ev_scenario_sha256.fillna("").to_numpy() ==
                      old10_rows.structured_ev_scenario_sha256.fillna("").to_numpy())
    require(rows.loc[current_hash!="","scenario_count"].eq(30).all(), "scenario count")
    for cfgname in ("probabilistic_forecast_config_sha256","risk_scheduler_config_sha256","risk_market_config_sha256"):
        require(ms[cfgname]==old10[cfgname], f"config digest mismatch {cfgname}")
    return {"seed":int(ms.seed),"stress_name":name, "interval_mg_rows":len(rows),"ac_states":len(states),
        "lp_origins":rows.loc[rows.optimizer_status.str.startswith("optimal"),"timestamp"].nunique(),
        "dual_simplex_retry_origins":rows.loc[rows.optimizer_status.eq("optimal_highs_dual_simplex_retry"),
                                            "timestamp"].nunique(),
        "session_count":len(sched),"trades_reconciled":len(money),
        "max_abs_balance_error_kwh":residual,"max_abs_quanta_error_mwh":max_rounding,
        "max_abs_power_flow_error_kwh":states.post_power_balance_residual_kwh.abs().max(),
        "max_abs_pv_input_diff_kwh":max_pv_diff,"max_abs_session_input_diff_kwh":max_req_diff,
        "archive_session_pv_file_digest_equal":ms.scenario_fingerprint_sha256==old10.scenario_fingerprint_sha256,
        "shared_active_origins":rows.loc[active_both,"timestamp"].nunique(),
        "structured_hash_matches_shared":rows.loc[active_both & structured_equal,"timestamp"].nunique(),
        "parent_hash_matches_shared":rows.loc[active_both & (orig_hash==current_hash),"timestamp"].nunique(),
        "max_abs_structured_ev_expected_diff_kwh_shared":float(structured_diff.max()),
        "parent_hash_timestamps_changed":rows.loc[orig_hash!=current_hash,"timestamp"].nunique(),
        "parent_hash_timestamps_union":rows.loc[(orig_hash!="")|(current_hash!=""),"timestamp"].nunique(),
        "grid_limit_kw":grid, "exchange_limit_kw":exchange,"branch_scale":ms.reference_branch_limit_scale,
        "peak_site_grid_planned_kw":planned_grid,"peak_site_grid_actual_kw":actual_grid,
        "peak_site_exchange_planned_kw":planned_p2p,"peak_site_exchange_actual_kw":actual_p2p,
        "c4_pass":bool(c4.feasible_gate),"c10_pass":bool(ms.feasible_gate),
        "same_service_outcome":bool(abs(ms.served_kwh-c4.served_kwh)<TOLERANCE and
                                    abs(ms.deadline_completion_rate-c4.deadline_completion_rate)<TOLERANCE),
        "metrics_checked":len(rebuilt),"checks_pass":True}


def summary_parts(all_results):
    left=all_results[all_results.case.eq(C4)].set_index(["stress_name","seed"]).sort_index()
    right=all_results[all_results.case.eq(C10)].set_index(["stress_name","seed"]).sort_index()
    require(left.index.equals(right.index) and left.index.is_unique,"unmatched conditions")
    paired=right[study.DESCRIPTIVE]-left[study.DESCRIPTIVE]
    require(left.evaluation_days.eq(study.DAYS).all() and right.evaluation_days.eq(study.DAYS).all(),
            "paired days differ")
    paired["eligible_pair"]=left.feasible_gate & right.feasible_gate
    paired["service_failure"]=~(left.reliability_gate & left.deadline_gate &
                                right.reliability_gate & right.deadline_gate)
    paired["network_failure"]=~(left.network_gate & right.network_gate)
    paired["c4_backoff_events"]=left.backoff_events
    paired["c10_backoff_events"]=right.backoff_events
    paired["c10_origin"]=right.evidence_origin
    paired["grid_difference_kwh_per_day"]=paired.grid_import_kwh/study.DAYS
    paired["cost_difference_usd_per_day"]=paired.grid_energy_cost/study.DAYS
    paired=paired.reset_index()
    grouped=paired.groupby("stress_name").agg(
        pairs=("seed","size"), eligible_pairs=("eligible_pair","sum"),
        pairs_with_service_failure=("service_failure","sum"),
        pairs_with_network_failure=("network_failure","sum"),
        c4_backoff_events=("c4_backoff_events","sum"), c10_backoff_events=("c10_backoff_events","sum"),
        mean_grid_difference_kwh_per_day=("grid_difference_kwh_per_day","mean"),
        min_grid_difference_kwh_per_day=("grid_difference_kwh_per_day","min"),
        max_grid_difference_kwh_per_day=("grid_difference_kwh_per_day","max"),
        pairs_with_lower_grid_purchases_c10=("grid_difference_kwh_per_day",lambda z:int((z < -TOLERANCE).sum())),
        pairs_with_higher_grid_purchases_c10=("grid_difference_kwh_per_day",lambda z:int((z > TOLERANCE).sum())),
        mean_cost_difference_usd_per_day=("cost_difference_usd_per_day","mean"),
        mean_difference_in_3day_peaks_kw=("peak_grid_kw","mean"),
        mean_served_difference_kwh_per_3days=("served_kwh","mean"),
        max_abs_service_difference_kwh_per_3days=("served_kwh",lambda z:z.abs().max()))
    return paired, grouped


def plot(grouped, pairs, target):
    """Show paired-seed dispersion without treating the shared PV record as ten independent sites."""
    from matplotlib.lines import Line2D
    df = grouped.sort_values(["eligible_pairs", "mean_grid_difference_kwh_per_day"],
                             ascending=[False, True])
    names = {
        "arrival_burst": "Arrival burst", "early_departure": "Early departures",
        "ev_surge_low_pv": "EV surge and low PV", "forecast_error_congestion": "PV error and congestion",
        "high_loading": "High loading", "high_surplus": "High surplus", "line_outage": "Line outage",
        "low_pv_high_ev": "Low PV and high EV load", "midday_cloud_drop": "Midday cloud cover",
        "normal": "Normal", "outage_forecast_error": "Outage and PV error",
        "pcc_stress": "PCC stress", "rapid_ramp": "Rapid ramp", "tie_congestion": "Tie congestion",
    }
    colors = ("#075E62", "#A05027")
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    fig.subplots_adjust(left=.245, right=.84, bottom=.15, top=.82)
    n = len(df)
    for y, (scenario, row) in enumerate(df.iterrows()):
        shade = colors[int(row.eligible_pairs < row.pairs)]
        data = pairs.loc[pairs.stress_name.eq(scenario)].sort_values("seed")
        values = data["grid_difference_kwh_per_day"].to_numpy(float)
        mean = row.mean_grid_difference_kwh_per_day
        ax.plot([values.min(), values.max()], [y, y], color=shade, alpha=.29, lw=1.1)
        ax.scatter(values, y + np.linspace(-.15, .15, len(values)), s=15, color=shade, alpha=.49,
                   linewidths=0, zorder=3)
        ax.scatter(mean, y, color=shade, marker="D", edgecolor="white", linewidths=.65, s=52, zorder=4)
        ax.text(1.025, y, f"{mean:+.3f}", transform=ax.get_yaxis_transform(), color=shade,
                va="center", fontsize=9, fontweight="bold")
        ax.text(1.18, y, f"{int(row.eligible_pairs)}/{int(row.pairs)}", transform=ax.get_yaxis_transform(),
                color="#304951", ha="center", va="center", fontsize=9)
    ax.set_yticks(range(n), [names.get(k, k) for k in df.index])
    ax.set_ylim(n-.45, -.55)
    ax.axvline(0, color="#38505A", lw=.9)
    ax.set_xlabel("Grid purchases, C10 minus C4 (kWh/day)", labelpad=6, fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#98AFB4")
    ax.xaxis.grid(color="#D2DCE1", lw=.48)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=9)
    ax.tick_params(axis="x", labelsize=9, colors="#304951")
    if df.eligible_pairs.eq(df.pairs).any() and df.eligible_pairs.lt(df.pairs).any():
        ax.axhline(df.eligible_pairs.eq(df.pairs).sum()-.5, color="#BCCAD2", linewidth=.7)
    ax.text(1.025, 1.025, "Mean", transform=ax.transAxes, fontsize=9, weight="bold")
    ax.text(1.18, 1.025, "Eligible", transform=ax.transAxes, ha="center", fontsize=9, weight="bold")
    fig.text(.04, .938, "Grid purchases across paired stress scenarios", fontsize=14,
             color="#193540", weight="bold")
    handles = [
        Line2D([], [], linestyle="", marker="o", markersize=4, color="#657C88", label="Paired seed"),
        Line2D([], [], linestyle="", marker="D", markersize=5.3, color="#193540", label="Mean"),
        Line2D([], [], lw=3, color=colors[0], label="All pairs eligible"),
        Line2D([], [], lw=3, color=colors[1], label="Diagnostic only"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.031, .917), ncol=4,
               frameon=False, fontsize=9, columnspacing=2.0)
    for ext in ("png", "pdf"):
        fig.savefig(target / f"Figure_N11_stress_grid_difference.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def check_archived_inputs(raw):
    """Reconcile all 280 original N10 records with the 140 original per-pair exports."""
    with study.ARCHIVE.open(encoding="utf-8-sig", newline="") as f:
        original = list(csv.DictReader(f))
    rows, sources = [], {}
    for summary in original:
        seed, name, case = (summary[key] for key in KEY)
        path = raw / f"seed_{seed}" / name / "case_metrics.csv"
        if path not in sources:
            with path.open(encoding="utf-8-sig", newline="") as f:
                pair = list(csv.DictReader(f))
            require(len(pair)==2 and {v["case"] for v in pair}=={C4,C10}, f"missing archived pair {path}")
            sources[path] = {v["case"]:v for v in pair}, study.digest(path)
        pair, digest = sources[path]
        record = pair[case]
        max_diff = 0.
        for key, value in summary.items():
            if record[key] != value:
                delta = abs(float(record[key]) - float(value))
                require(delta<=1e-9, f"raw N10 mismatch {path} {case} {key}")
                max_diff = max(max_diff, delta)
        rows.append({"seed":int(seed), "stress_name":name, "case":case, "raw_pair_sha256":digest,
                     "fields_checked":len(summary), "max_abs_numeric_delta":max_diff,
                     "retained_in_current_table":case==C4 or name not in study.NAMES})
    require(len(sources)==140 and len(rows)==280, "incomplete archive")
    print(f"verified {len(rows)} original N10 rows against {len(sources)} raw pair summaries", flush=True)
    return pd.DataFrame(rows)


def verify(target=study.TARGET, raw=RAW):
    previous_checks = check_archived_inputs(raw)
    old = read(study.ARCHIVE)
    checked_keys(old,280,KEY)
    old_idx = old.set_index(KEY,drop=False)
    replacement=[]; checks=[]; origin_parts=[]
    for seed in study.SEEDS:
        for scenario in study.STRESS:
            name=scenario.name
            run=target/f"seed_{seed}"/name
            prior=raw/f"seed_{seed}"/name
            m=read(run/"case_metrics.csv")
            ck=verify_one(run,prior,m,old_idx.loc[(seed,name,C4)],old_idx.loc[(seed,name,C10)],scenario)
            checks.append(ck)
            active = read(run/"runtime.csv.gz", usecols=["timestamp","seed","stress_name","parent_raw_scenario_sha256"])
            origin_parts.append(active.dropna(subset=["parent_raw_scenario_sha256"]))
            replacement.append(m)
            print("reconciled",seed,name,"intervals",ck["ac_states"],"eligible",ck["c10_pass"],flush=True)
    origins = pd.concat(origin_parts, ignore_index=True)
    require(not origins.duplicated(["seed","timestamp","stress_name"]).any(), "duplicated forecast draw")
    grouped_forecasts = origins.groupby(["seed","timestamp"]).agg(
        interventions=("stress_name","nunique"),
        raw_hash_count=("parent_raw_scenario_sha256","nunique"),
        raw_hash=("parent_raw_scenario_sha256","first"),
    ).reset_index()
    require(grouped_forecasts.raw_hash_count.eq(1).all(),"raw scenarios inconsistent across interventions")
    require(len(origins)==sum(v["lp_origins"] for v in checks),"active forecast/LP counts differ")
    fresh = pd.concat(replacement,ignore_index=True)
    checked_keys(fresh,40,KEY)
    previous = old[old.case.eq(C10) & old.stress_name.isin(study.NAMES)].copy()
    inherited = old[~(old.case.eq(C10) & old.stress_name.isin(study.NAMES))].copy()
    inherited["evidence_origin"]="archived"
    fresh["evidence_origin"]="corrected_rerun"
    all_results=pd.concat([inherited,fresh],ignore_index=True).sort_values(KEY)
    checked_keys(all_results,280,KEY)
    save=study.save
    save(all_results,target/"Table_N10_risk_stress_summary.csv")
    save(previous_checks,target/"archive_consistency.csv")
    save(pd.DataFrame(checks),target/"verification_by_run.csv")
    save(grouped_forecasts,target/"forecast_consistency_by_origin.csv")
    p0=previous.set_index(KEY).sort_index()
    p1=fresh.set_index(KEY).sort_index()
    require(p0.index.equals(p1.index),"new and old C10 keys")
    delta=p1[study.DESCRIPTIVE]-p0[study.DESCRIPTIVE]
    delta["previous_pass"]=p0.feasible_gate
    delta["current_pass"]=p1.feasible_gate
    save(delta.reset_index(),target/"corrected_minus_archived_C10.csv")
    pairs,grouped=summary_parts(all_results)
    save(pairs,target/"C10_minus_C4_pairs.csv")
    save(grouped.reset_index(),target/"C10_minus_C4_by_condition.csv")
    plot(grouped,pairs,target)
    audit = pd.DataFrame(checks)
    counts = ["interval_mg_rows", "ac_states", "lp_origins", "dual_simplex_retry_origins",
              "session_count", "trades_reconciled", "shared_active_origins", "parent_hash_matches_shared",
              "structured_hash_matches_shared", "archive_session_pv_file_digest_equal", "same_service_outcome"]
    maxima = ["max_abs_pv_input_diff_kwh", "max_abs_session_input_diff_kwh", "max_abs_balance_error_kwh",
              "max_abs_quanta_error_mwh", "max_abs_power_flow_error_kwh",
              "max_abs_structured_ev_expected_diff_kwh_shared"]
    totals = {
        "schema_version": "objective3.stress-verification.v1",
        "original_rows_compared_with_paired_exports": len(previous_checks),
        "largest_archive_export_delta": float(previous_checks.max_abs_numeric_delta.max()),
        "inherited_rows": len(inherited),
        "rerun_c10_rows": len(fresh),
        "reruns_passing_verification": int(audit.checks_pass.sum()),
        "reruns_passing_eligibility_gates": int(audit.c10_pass.sum()),
        "rerun_counts": {key: int(audit[key].sum()) for key in counts},
        "rerun_maxima": {key: float(audit[key].max()) for key in maxima},
        "rerun_backoff_events": int(fresh.backoff_events.sum()),
        "rerun_metrics_recomputed_per_case": int(audit.metrics_checked.min()),
        "distinct_active_seed_and_origin_pairs": len(grouped_forecasts),
        "eligible_c4_c10_pairs": int(pairs.eligible_pair.sum()),
        "total_c4_c10_pairs": len(pairs),
        "interpretation": "Each intervention repeats the same seed. Counts are repeated observations.",
    }
    (target / "verification_summary.json").write_text(
        json.dumps(totals, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(totals, sort_keys=True))
    print(grouped.to_string())
    print("eligibility by case",all_results.groupby("case").feasible_gate.sum().to_dict())
    print("largest absolute C10 changes",delta[study.DESCRIPTIVE].abs().max().to_dict())
    print("repaired pair service differences",pairs.loc[pairs.stress_name.isin(study.NAMES),
            ["served_kwh","deadline_completion_rate","unmet_kwh"]].abs().max().to_dict())
    return all_results


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=study.TARGET)
    p.add_argument("--raw",type=Path,default=RAW)
    args=p.parse_args()
    verify(args.output,args.raw)
