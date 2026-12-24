#!/usr/bin/env python3
"""Generate a separate C8-C12 novelty report, tables, figures, and manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from _bootstrap import ROOT  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from objective3.evaluation.decision_regret import case_decision_regret
from objective3.evaluation.policy_stability import policy_stability_metrics
from objective3.config import load_config
from objective3.evaluation.role_metrics import role_forecast_metrics
from objective3.evaluation.novelty_gates import (
    build_manifest,
    evaluate_novelty_acceptance,
)
from objective3.paths import AUDIT, FIGURES, FINAL, INTERMEDIATE, TABLES, ensure_result_dirs

NOVELTY_CASES = (
    "C8_PROBABILISTIC_FORECAST",
    "C9_SCENARIO_CVAR_MPC",
    "C10_DC_JOINT_RISK_P2P",
    "C11_RISK_ORACLE",
    "C12_RISK_DIGITAL_TESTBED",
)


def parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,default=INTERMEDIATE)
    p.add_argument("--baseline-input-dir",type=Path,default=ROOT/"results"/"intermediate")
    p.add_argument("--final-dir",type=Path,default=FINAL)
    p.add_argument("--tables-dir",type=Path,default=TABLES)
    p.add_argument("--figures-dir",type=Path,default=FIGURES)
    return p


def read(path: Path, required: bool=False) -> pd.DataFrame:
    if not path.is_file():
        if required: raise FileNotFoundError(path)
        return pd.DataFrame()
    try: return pd.read_csv(path)
    except pd.errors.EmptyDataError: return pd.DataFrame()


def write_table(frame: pd.DataFrame, stem: str, directory: Path) -> tuple[Path,Path]:
    directory.mkdir(parents=True,exist_ok=True)
    csv=directory/f"{stem}.csv"; md=directory/f"{stem}.md"
    frame.to_csv(csv,index=False)
    md.write_text(frame.to_markdown(index=False)+"\n" if not frame.empty else "No rows available.\n",encoding="utf-8")
    return csv,md


def save_bar(frame: pd.DataFrame, x: str, y: str, title: str, ylabel: str, path: Path) -> None:
    fig,ax=plt.subplots(figsize=(9,5))
    if not frame.empty:
        ax.bar(frame[x].astype(str),pd.to_numeric(frame[y],errors="coerce"))
        ax.tick_params(axis="x",rotation=30)
    ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel(""); fig.tight_layout(); fig.savefig(path,dpi=220); plt.close(fig)


def save_line(frame: pd.DataFrame, x: str, ys: list[str], title: str, ylabel: str, path: Path) -> None:
    fig,ax=plt.subplots(figsize=(8,5))
    for y in ys:
        if y in frame: ax.plot(frame[x],frame[y],marker="o",label=y)
    if ys: ax.legend()
    ax.set_title(title); ax.set_xlabel(x.replace("_"," ").title()); ax.set_ylabel(ylabel); fig.tight_layout(); fig.savefig(path,dpi=220); plt.close(fig)


def json_table(path: Path) -> pd.DataFrame:
    if not path.is_file(): return pd.DataFrame([{"status":"PENDING_EXTERNAL","source":str(path)}])
    payload=json.loads(path.read_text(encoding="utf-8"))
    flat={}
    for k,v in payload.items():
        if isinstance(v,(str,int,float,bool)) or v is None: flat[k]=v
    return pd.DataFrame([flat])


def main() -> int:
    args=parser().parse_args(); ensure_result_dirs()
    args.final_dir.mkdir(parents=True,exist_ok=True); args.tables_dir.mkdir(parents=True,exist_ok=True); args.figures_dir.mkdir(parents=True,exist_ok=True)
    prob=read(args.input_dir/"probabilistic_forecast_metrics.csv",True)
    quantile_predictions=read(args.input_dir/"probabilistic_quantile_forecasts.csv",True)
    calibrated_forecasts=read(args.input_dir/"probabilistic_calibrated_forecasts.csv",True)
    coverage=read(args.input_dir/"conformal_coverage_metrics.csv",True)
    structured=read(args.input_dir/"structured_ev_forecast_metrics.csv")
    selection=read(args.input_dir/"probabilistic_model_selection.csv",True)
    structured_selection=pd.concat(
        [
            read(args.input_dir/f"structured_ev_{stem}_selection.csv")
            for stem in ("arrival_count","arrival_energy","dwell")
        ],
        ignore_index=True,
        sort=False,
    )
    novelty_metrics=read(args.input_dir/"novelty_case_metrics.csv",True)
    novelty_intervals=read(args.input_dir/"novelty_case_interval_results.csv",True)
    novelty_runtime=read(args.input_dir/"novelty_runtime.csv",True)
    novelty_sessions=read(args.input_dir/"novelty_case_session_results.csv",True)
    novelty_network=read(args.input_dir/"novelty_network_validated_trades.csv",True)
    novelty_settlement=read(args.input_dir/"novelty_settlement.csv",True)
    stress=read(args.input_dir/"novelty_stress_test_metrics.csv")
    stats=read(args.input_dir/"novelty_statistical_comparison.csv")
    baseline=read(args.baseline_input_dir/"case_metrics.csv")
    baseline=baseline.loc[baseline.get("case",pd.Series(dtype=str)).isin(["C1_REACTIVE_P2P","C4_PROPOSED"])].copy() if not baseline.empty else baseline
    combined=pd.concat([baseline,novelty_metrics],ignore_index=True,sort=False)
    combined=combined.drop_duplicates(subset=["case"],keep="last")
    regret=case_decision_regret(novelty_metrics,oracle_case="C11_RISK_ORACLE")
    stability=policy_stability_metrics(novelty_intervals)
    role_source=novelty_intervals.loc[novelty_intervals["case"].isin(["C10_DC_JOINT_RISK_P2P","C11_RISK_ORACLE","C12_RISK_DIGITAL_TESTBED"])].copy()
    role=role_forecast_metrics(role_source) if not role_source.empty else pd.DataFrame()
    overview=pd.DataFrame([
        {"component":"Probabilistic forecasting","implementation":"q10/q50/q90 direct-horizon models + split conformal calibration","novelty_role":"calibrated asymmetric uncertainty"},
        {"component":"Structured EV forecast","implementation":"arrival probability/count/energy/dwell heads","novelty_role":"event-aware demand distribution"},
        {"component":"Risk scheduler","implementation":"scenario-CVaR LP with peak, stability and terminal-feasibility terms","novelty_role":"risk-aware receding-horizon control"},
        {"component":"P2P market","implementation":"first-stage MPC buy/sell caps + confidence role thresholds + risk price","novelty_role":"direct forecast-to-market coupling"},
        {"component":"Audit","implementation":"probabilistic/risk commitments linked to MQTT, IPFS, Merkle and Besu","novelty_role":"auditable distribution-to-settlement provenance"},
    ])
    table_frames=[
        (overview,"Table_N01_novelty_mechanism"),
        (prob,"Table_N02_probabilistic_forecast_metrics"),
        (structured,"Table_N03_structured_ev_metrics"),
        (coverage,"Table_N04_conformal_coverage"),
        (selection,"Table_N05_decision_weighted_model_selection"),
        (combined,"Table_N06_C1_C4_C8_C12_case_comparison"),
        (regret,"Table_N07_operational_regret"),
        (stability,"Table_N08_policy_stability"),
        (role,"Table_N09_role_forecast_metrics"),
        (stress,"Table_N10_risk_stress_summary"),
        (stats,"Table_N11_paired_statistics"),
        (json_table(AUDIT/"novelty_iot_testbed_metrics.json"),"Table_N12_MQTT_C12_overhead"),
        (json_table(AUDIT/"novelty_blockchain_metrics.json"),"Table_N13_IPFS_Merkle_Besu_overhead"),
    ]
    output_paths=[]
    for frame,stem in table_frames: output_paths.extend(write_table(frame,stem,args.tables_dir))

    figures=[]
    coverage_h=coverage.groupby("horizon_step",as_index=False).agg(empirical_coverage=("empirical_coverage","mean"),nominal_coverage=("nominal_coverage","mean"),mean_interval_width=("mean_interval_width","mean")) if not coverage.empty else pd.DataFrame()
    p=args.figures_dir/"Figure_N01_conformal_coverage_by_horizon.png"; save_line(coverage_h,"horizon_step",["empirical_coverage","nominal_coverage"],"Conformal Coverage by Horizon","Coverage",p); figures.append(p)
    p=args.figures_dir/"Figure_N02_interval_width_by_horizon.png"; save_line(coverage_h,"horizon_step",["mean_interval_width"],"Mean Calibrated Interval Width","kW",p); figures.append(p)
    structured_h=structured.groupby("horizon_step",as_index=False).mean(numeric_only=True) if not structured.empty and "horizon_step" in structured else pd.DataFrame()
    p=args.figures_dir/"Figure_N03_EV_event_quality.png"; save_line(structured_h,"horizon_step",[x for x in ("precision","recall","f1","brier_score") if x in structured_h],"Structured EV Event Forecast Quality","Metric",p); figures.append(p)
    for stem,column,title,ylabel in [
        ("Figure_N04_grid_import","grid_import_kwh","Grid Import by Case","kWh"),
        ("Figure_N05_PV_utilization","pv_utilization","PV Utilization by Case","Fraction"),
        ("Figure_N06_peak_grid","peak_grid_kw","Peak Grid Power by Case","kW"),
        ("Figure_N07_P2P_delivery","p2p_delivered_kwh","Delivered P2P Energy by Case","kWh"),
    ]:
        p=args.figures_dir/f"{stem}.png"; save_bar(combined,"case",column,title,ylabel,p); figures.append(p)
    p=args.figures_dir/"Figure_N08_operational_regret.png"; save_bar(regret,"case","operational_regret","Operational Regret Relative to C11","Cost units",p); figures.append(p)
    p=args.figures_dir/"Figure_N09_policy_stability.png"; save_bar(stability,"case","total_action_change_kwh","Schedule Action Variation","kWh",p); figures.append(p)
    if not role.empty:
        role_plot=role.copy(); role_plot["mean_role_f1"]=(role_plot["seller_f1"]+role_plot["buyer_f1"])/2
    else: role_plot=pd.DataFrame(columns=["case","mean_role_f1"])
    p=args.figures_dir/"Figure_N10_role_accuracy.png"; save_bar(role_plot,"case","mean_role_f1","Buyer/Seller Role F1","F1",p); figures.append(p)
    if not stress.empty and {"stress_name","case","grid_import_kwh"}.issubset(stress):
        pivot=stress.pivot_table(index="stress_name",columns="case",values="grid_import_kwh",aggfunc="mean").reset_index()
        if "C4_PROPOSED" in pivot and "C10_DC_JOINT_RISK_P2P" in pivot:
            pivot["C10_minus_C4_grid_kwh"]=pivot["C10_DC_JOINT_RISK_P2P"]-pivot["C4_PROPOSED"]
        else: pivot["C10_minus_C4_grid_kwh"]=np.nan
    else: pivot=pd.DataFrame(columns=["stress_name","C10_minus_C4_grid_kwh"])
    p=args.figures_dir/"Figure_N11_stress_grid_difference.png"; save_bar(pivot,"stress_name","C10_minus_C4_grid_kwh","C10 minus C4 Grid Import Across Stress Scenarios","kWh",p); figures.append(p)
    runtime_summary=novelty_runtime.groupby("case",as_index=False).agg(full_loop_p95_ms=("full_loop_runtime_ms",lambda x: float(np.quantile(pd.to_numeric(x),0.95)))) if not novelty_runtime.empty else pd.DataFrame(columns=["case","full_loop_p95_ms"])
    p=args.figures_dir/"Figure_N12_runtime.png"; save_bar(runtime_summary,"case","full_loop_p95_ms","Risk-Control Full-Loop p95 Runtime","ms",p); figures.append(p)

    report=args.final_dir/"FINAL_NOVELTY_RESEARCH_REPORT.md"
    c10=combined.loc[combined["case"].eq("C10_DC_JOINT_RISK_P2P")]
    c4=combined.loc[combined["case"].eq("C4_PROPOSED")]
    comparison="Not available until both C4 and C10 are present."
    if len(c10)==1 and len(c4)==1:
        parts=[]
        for label,col in (("grid import","grid_import_kwh"),("cost","grid_energy_cost"),("peak","peak_grid_kw")):
            a=float(c4[col].iloc[0]); b=float(c10[col].iloc[0]); change=(b-a)/max(abs(a),1e-12)*100
            parts.append(f"{label}: C4={a:.6f}, C10={b:.6f}, C10-C4={change:+.3f}%")
        comparison="; ".join(parts)
    report.write_text(
        "# DC-JPF-RMPC Novelty Experiment Report\n\n"
        "## Scope\n\n"
        "This report is separate from the accepted deterministic C0-C7 evidence. It evaluates calibrated probabilistic forecasting, structured EV-event prediction, scenario-CVaR receding-horizon control, and MPC-consistent confidence-aware P2P trading in C8-C12.\n\n"
        "## Central method\n\n"
        "Joint q10/q50/q90 PV-EV forecasts are calibrated using pre-test split conformal residuals. A structured EV hurdle model predicts arrival probability and positive-event conditional count, cohort energy, and dwell distributions; these forecasts enter C9-C12 through a non-double-counting future-demand scenario envelope. Joint validation-residual scenarios then feed a scenario-CVaR LP with exact first-stage nonanticipativity, peak and stability penalties, and EV terminal feasibility. C10 constrains market offers and bids using the optimizer's first-stage exchange plan and causal role confidence before exact AC screening and delivered-energy settlement.\n\n"
        f"## C4 versus C10\n\n{comparison}\n\n"
        "## Scientific boundaries\n\n"
        "The model selection is decision-calibrated through asymmetric validation loss; it is not claimed as end-to-end differentiable predict-and-optimize training. The scored control interval remains 15 minutes, the feeder remains the labelled synthetic five-microgrid reference feeder, and IoT endpoints are software emulators using real MQTT transport.\n",
        encoding="utf-8",
    )
    summary = evaluate_novelty_acceptance(
        input_dir=args.input_dir,
        probabilistic_metrics=prob,
        quantile_predictions=quantile_predictions,
        calibrated_forecasts=calibrated_forecasts,
        coverage=coverage,
        structured_metrics=structured,
        structured_selection=structured_selection,
        baseline_metrics=baseline,
        case_metrics=novelty_metrics,
        intervals=novelty_intervals,
        sessions=novelty_sessions,
        network=novelty_network,
        settlement=novelty_settlement,
        runtime=novelty_runtime,
        stress=stress,
        statistics=stats,
        audit_dir=AUDIT,
        scheduler_metadata_path=args.input_dir/"novelty_scheduler_run_metadata.json",
        base_config=load_config("base"),
        scenarios_config=load_config("scenarios"),
        novelty_config=load_config("novelty"),
    )
    gates=summary.gates
    gates_path=args.final_dir/"NOVELTY_ACCEPTANCE_GATES.csv"
    gates.to_csv(gates_path,index=False)
    technical=gates.loc[gates["gate_id"].astype(int).le(16)].copy()
    failed=technical.loc[technical["status"].eq("FAIL")]
    pending=technical.loc[technical["status"].str.startswith("PENDING")]
    manual=gates.loc[gates["status"].eq("MANUAL_REVIEW")]
    gate_summary = "\n".join(
        f"- Gate {int(row.gate_id)}: **{row.status}** — {row.gate}"
        for row in gates.itertuples(index=False)
    )
    with report.open("a",encoding="utf-8") as handle:
        handle.write(
            "\n## Novelty acceptance gates\n\n"
            + gate_summary
            + "\n\nThe technical pipeline status is **"
            + summary.status
            + "**. Independent provenance remains a separate manual review.\n"
        )
    status_path=args.final_dir/"novelty_pipeline_status.json"
    status={
        "schema_version":"objective3.novelty-report-status.v3",
        "pipeline_status":summary.status,
        "research_project_status":(
            "COMPLETE"
            if summary.status=="SUCCESS" and manual.empty
            else "INCOMPLETE"
        ),
        "status":summary.status,
        "profile_classification":summary.profile_classification,
        "cases_present":sorted(set(novelty_metrics.get("case",pd.Series(dtype=str)).astype(str))),
        "probabilistic_forecast_rows":len(prob),
        "stress_rows":len(stress),
        "statistics_rows":len(stats),
        "passing_technical_gate_count":summary.passing_gate_count,
        "technical_gate_count":summary.technical_gate_count,
        "hard_failures":failed[["gate_id","gate","evidence"]].to_dict("records"),
        "pending_external_or_full_profile":pending[["gate_id","gate","evidence"]].to_dict("records"),
        "manual_review":manual[["gate_id","gate","evidence"]].to_dict("records"),
        "mqtt_evidence_present":(AUDIT/"novelty_iot_testbed_metrics.json").is_file(),
        "blockchain_evidence_present":(AUDIT/"novelty_blockchain_metrics.json").is_file(),
        "claim_boundary":"No C8-C12 performance claim is valid unless its generated evidence passes feasibility, service, provenance, and acceptance gates.",
    }
    status_path.write_text(json.dumps(status,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    manifest_paths=[*output_paths,*figures,report,gates_path,status_path]
    for evidence_name in (
        "novelty_iot_testbed_metrics.json",
        "novelty_blockchain_metrics.json",
        "novelty_audit_replay.csv",
    ):
        evidence_path=AUDIT/evidence_name
        if evidence_path.is_file(): manifest_paths.append(evidence_path)
    manifest=build_manifest(manifest_paths,root=ROOT)
    manifest_path=args.final_dir/"NOVELTY_RESULT_MANIFEST.csv"
    manifest.to_csv(manifest_path,index=False)
    print(f"report={report} tables={len(table_frames)} figures={len(figures)} manifest={manifest_path}")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
