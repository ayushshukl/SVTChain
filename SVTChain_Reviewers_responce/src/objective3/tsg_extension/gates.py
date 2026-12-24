from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .common import authoritative_root, extension_root, read_json, require_authoritative_status, write_json


def _row(gate_id:str, gate:str, status:str, evidence:str)->dict[str,str]:
    return {"gate_id":gate_id,"gate":gate,"status":status,"evidence":evidence}


def evaluate_extension_gates(root:Path|None=None)->pd.DataFrame:
    root=root or extension_root(); gates=[]
    try:
        status=require_authoritative_status(authoritative_root()); gates.append(_row("T1","Authoritative C8-C12 evidence remains successful","PASS",f"technical={status.get('passing_technical_gate_count')}/{status.get('technical_gate_count')}"))
    except Exception as exc: gates.append(_row("T1","Authoritative C8-C12 evidence remains successful","FAIL",str(exc)))
    theory=Path(__file__).resolve().parents[3]/"docs"/"TSG_THEORETICAL_PROPERTIES.md"
    theory_ok=theory.is_file() and theory.read_text(encoding="utf-8").count("## Proposition")>=4
    gates.append(_row("T2","Four formal propositions are documented","PASS" if theory_ok else "FAIL",str(theory)))
    market_path=root/"market_ablation"/"market_ablation_summary.csv"
    market=pd.read_csv(market_path) if market_path.is_file() else pd.DataFrame()
    expected_market=10*7*2
    gates.append(_row("T3","Matched C9-C10 market ablation is complete","PASS" if len(market)==expected_market else "FAIL",f"expected={expected_market}; observed={len(market)}"))
    required_market={"wrong_role_count","role_switch_count","seller_overcommitment_kwh","buyer_overcommitment_kwh","network_backoff_kwh","planned_realized_trade_gap_kwh"}
    gates.append(_row("T4","Market-specific risk indicators are reported","PASS" if required_market.issubset(market.columns) else "FAIL",f"missing={sorted(required_market-set(market.columns))}"))
    pareto_path=root/"risk_pareto"/"risk_pareto_summary.csv"; pareto=pd.read_csv(pareto_path) if pareto_path.is_file() else pd.DataFrame()
    gates.append(_row("T5","Risk-cost Pareto matrix is complete","PASS" if len(pareto)>=10 else "FAIL",f"observed_settings={len(pareto)}"))
    ieee_path = (
        root
        / "ieee33"
        / "ieee33_summary.csv"
    )
    ieee = (
        pd.read_csv(ieee_path)
        if ieee_path.is_file()
        else pd.DataFrame()
    )

    ieee_config_path = (
        Path(__file__).resolve().parents[3]
        / "configs"
        / "tsg_extension"
        / "ieee33.yaml"
    )

    ieee_config = (
        read_json(ieee_config_path)
        if ieee_config_path.is_file()
        else {}
    )

    mapping_ok = (
        ieee_config_path.is_file()
        and len(
            ieee_config.get(
                "microgrid_bus_map",
                {},
            )
        )
        == 5
    )

    gates.append(
        _row(
            "T6",
            "IEEE 33-bus mapping is pre-specified",
            "PASS" if mapping_ok else "FAIL",
            str(ieee_config_path),
        )
    )

    expected_ieee = (
        len(ieee_config.get("cases", []))
        * len(
            ieee_config.get(
                "loading_scales",
                [],
            )
        )
    )

    gates.append(
        _row(
            "T7",
            "IEEE 33-bus replay matrix is complete",
            (
                "PASS"
                if expected_ieee > 0
                and len(ieee) == expected_ieee
                else "FAIL"
            ),
            (
                f"expected={expected_ieee}; "
                f"observed={len(ieee)}"
            ),
        )
    )

    required_ieee_columns = {
        "case",
        "loading_scale",
        "intervals",
        "converged_intervals",
        "base_feasible_intervals",
        "fully_base_feasible",
        "network_feasible_intervals",
        "post_voltage_violations",
        "post_current_violations",
    }

    ieee_schema_ok = (
        not ieee.empty
        and required_ieee_columns.issubset(
            ieee.columns
        )
    )

    if ieee_schema_ok:
        fully_feasible = ieee.loc[
            ieee["fully_base_feasible"]
            .astype(bool)
        ].copy()

        required_case_count = len(
            ieee_config.get("cases", [])
        )

        feasible_case_count = int(
            fully_feasible["case"].nunique()
        )

        voltage_violations = int(
            fully_feasible[
                "post_voltage_violations"
            ].sum()
        )

        current_violations = int(
            fully_feasible[
                "post_current_violations"
            ].sum()
        )

        complete_convergence = bool(
            fully_feasible[
                "converged_intervals"
            ].eq(
                fully_feasible["intervals"]
            )
            .all()
        )

        complete_post_feasibility = bool(
            fully_feasible[
                "network_feasible_intervals"
            ].eq(
                fully_feasible["intervals"]
            )
            .all()
        )

        network_ok = bool(
            not fully_feasible.empty
            and feasible_case_count
            == required_case_count
            and voltage_violations == 0
            and current_violations == 0
            and complete_convergence
            and complete_post_feasibility
        )
    else:
        fully_feasible = pd.DataFrame()
        required_case_count = len(
            ieee_config.get("cases", [])
        )
        feasible_case_count = 0
        voltage_violations = -1
        current_violations = -1
        complete_convergence = False
        complete_post_feasibility = False
        network_ok = False

    gates.append(
        _row(
            "T8",
            (
                "Fully feasible IEEE 33-bus "
                "reference cases have zero "
                "post-screen violations"
            ),
            "PASS" if network_ok else "FAIL",
            (
                "fully_feasible_summary_rows="
                f"{len(fully_feasible)}; "
                "feasible_cases="
                f"{feasible_case_count}/"
                f"{required_case_count}; "
                "post_voltage_violations="
                f"{voltage_violations}; "
                "post_current_violations="
                f"{current_violations}; "
                "complete_convergence="
                f"{complete_convergence}; "
                "complete_post_feasibility="
                f"{complete_post_feasibility}"
            ),
        )
    )
    scale_path=root/"scalability"/"scalability_summary.csv"; scale=pd.read_csv(scale_path) if scale_path.is_file() else pd.DataFrame()
    gates.append(_row("T9","5-10-20 microgrid and scenario/horizon scalability matrix is complete","PASS" if len(scale)==10 else "FAIL",f"expected=10; observed={len(scale)}"))
    runtime_ok=not scale.empty and scale["control_interval_gate_pass"].astype(bool).all() and scale["successful_runs"].eq(scale["runs"]).all()
    gates.append(_row("T10","Scalability runtime remains below control interval","PASS" if runtime_ok else "FAIL",f"rows={len(scale)}"))
    tamper_path=root/"tamper"/"tamper_experiment_summary.csv"; tamper=pd.read_csv(tamper_path) if tamper_path.is_file() else pd.DataFrame()
    gates.append(_row("T11","Tamper and Merkle mutation matrix is complete","PASS" if len(tamper)>=12 else "FAIL",f"observed_attacks={len(tamper)}"))
    attack_rows=tamper.loc[~tamper.get("attack",pd.Series(dtype=str)).astype(str).str.contains("control")] if not tamper.empty else tamper
    controls=tamper.loc[tamper.get("attack",pd.Series(dtype=str)).astype(str).str.contains("control")] if not tamper.empty else tamper
    tamper_ok=not attack_rows.empty and int(attack_rows["false_negatives"].sum())==0 and int(controls["false_positives"].sum())==0
    gates.append(_row("T12","Deterministic mutations have zero false negatives and controls have zero false positives","PASS" if tamper_ok else "FAIL",f"false_negatives={0 if attack_rows.empty else int(attack_rows['false_negatives'].sum())}; false_positives={0 if controls.empty else int(controls['false_positives'].sum())}"))
    test_marker=root/"final"/"TESTS_PASS.txt"; gates.append(_row("T13","All extension tests pass","PASS" if test_marker.is_file() else "FAIL",str(test_marker)))
    manifest=root/"final"/"TSG_EXTENSION_MANIFEST.csv"; gates.append(_row("T14","Extension results and hashes are frozen","PASS" if manifest.is_file() else "FAIL",str(manifest)))
    gates.append(_row("T15","Independent extension provenance review","MANUAL_REVIEW","requires independent review of source, mappings, outputs, and hashes"))
    return pd.DataFrame(gates)
