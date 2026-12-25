from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

OFFLINE_NOVELTY_CASES = (
    "C8_PROBABILISTIC_FORECAST",
    "C9_SCENARIO_CVAR_MPC",
    "C10_DC_JOINT_RISK_P2P",
    "C11_RISK_ORACLE",
)
DIGITAL_NOVELTY_CASE = "C12_RISK_DIGITAL_TESTBED"
RISK_CASES = {
    "C9_SCENARIO_CVAR_MPC",
    "C10_DC_JOINT_RISK_P2P",
    "C11_RISK_ORACLE",
    DIGITAL_NOVELTY_CASE,
}
STRUCTURED_RISK_CASES = {
    "C9_SCENARIO_CVAR_MPC",
    "C10_DC_JOINT_RISK_P2P",
    DIGITAL_NOVELTY_CASE,
}


@dataclass(frozen=True)
class NoveltyGateSummary:
    gates: pd.DataFrame
    status: str
    profile_classification: str
    passing_gate_count: int
    technical_gate_count: int
    nonpassing_gate_count: int


def _row(gate_id: int, gate: str, status: str, evidence: str) -> dict[str, object]:
    return {"gate_id": gate_id, "gate": gate, "status": status, "evidence": evidence}


def _read_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _finite(frame: pd.DataFrame, columns: set[str]) -> bool:
    if frame.empty or not columns.issubset(frame.columns):
        return False
    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return bool(values.size and np.isfinite(values).all())


def _as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.casefold().isin({"true", "1", "yes", "pass"})


def _case_set(frame: pd.DataFrame) -> set[str]:
    if frame.empty or "case" not in frame:
        return set()
    return set(frame["case"].astype(str))


def _max_abs_identity(frame: pd.DataFrame, left: str, right_terms: tuple[str, ...]) -> float:
    if frame.empty or not {left, *right_terms}.issubset(frame.columns):
        return float("inf")
    lhs = pd.to_numeric(frame[left], errors="coerce")
    rhs = sum((pd.to_numeric(frame[col], errors="coerce") for col in right_terms), start=0)
    residual = (lhs - rhs).abs()
    if residual.isna().any():
        return float("inf")
    return float(residual.max()) if len(residual) else 0.0


def build_manifest(paths: list[Path], *, root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    root = root.resolve()
    for path in sorted({Path(value).resolve() for value in paths if Path(value).is_file()}):
        rows.append(
            {
                "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
            }
        )
    return pd.DataFrame(rows)


def evaluate_novelty_acceptance(
    *,
    input_dir: Path,
    probabilistic_metrics: pd.DataFrame,
    quantile_predictions: pd.DataFrame,
    calibrated_forecasts: pd.DataFrame,
    coverage: pd.DataFrame,
    structured_metrics: pd.DataFrame,
    structured_selection: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    case_metrics: pd.DataFrame,
    intervals: pd.DataFrame,
    sessions: pd.DataFrame,
    network: pd.DataFrame,
    settlement: pd.DataFrame,
    runtime: pd.DataFrame,
    stress: pd.DataFrame,
    statistics: pd.DataFrame,
    audit_dir: Path,
    scheduler_metadata_path: Path,
    base_config: Mapping[str, object],
    scenarios_config: Mapping[str, object],
    novelty_config: Mapping[str, object],
) -> NoveltyGateSummary:
    """Fail-closed C8-C12 evidence gates, separate from baseline C0-C7."""

    profile_name = str(novelty_config.get("profile_name", "dc_jpf_rmpc"))
    is_smoke = "smoke" in profile_name.casefold()
    profile_classification = "SMOKE_NOT_RESEARCH_EVIDENCE" if is_smoke else "FULL_RESEARCH_PROFILE"
    gates: list[dict[str, object]] = []

    forecast_ok = (
        not probabilistic_metrics.empty
        and not coverage.empty
        and not calibrated_forecasts.empty
        and _finite(probabilistic_metrics, {"pinball_loss", "crps_approx"})
        and _finite(coverage, {"empirical_coverage", "mean_interval_width"})
    )
    gates.append(_row(1, "Probabilistic forecast evidence is complete", "PASS" if forecast_ok else "FAIL", f"forecast_metric_rows={len(probabilistic_metrics)}; coverage_rows={len(coverage)}; calibrated_rows={len(calibrated_forecasts)}"))

    monotone = False
    if not quantile_predictions.empty and {"forecast_origin", "target_timestamp", "horizon_step", "target", "microgrid_id", "quantile", "prediction"}.issubset(quantile_predictions):
        ordered = quantile_predictions.sort_values(["forecast_origin", "target_timestamp", "horizon_step", "target", "microgrid_id", "quantile"], kind="stable")
        differences = ordered.groupby(["forecast_origin", "target_timestamp", "horizon_step", "target", "microgrid_id"], sort=False)["prediction"].diff()
        monotone = bool(differences.dropna().ge(-1e-12).all())
    calibrated_monotone = False
    if {"lower_bound", "median_prediction", "upper_bound"}.issubset(calibrated_forecasts) and not calibrated_forecasts.empty:
        lower = pd.to_numeric(calibrated_forecasts["lower_bound"], errors="coerce")
        median = pd.to_numeric(calibrated_forecasts["median_prediction"], errors="coerce")
        upper = pd.to_numeric(calibrated_forecasts["upper_bound"], errors="coerce")
        calibrated_monotone = bool(lower.notna().all() and median.notna().all() and upper.notna().all() and lower.le(median + 1e-12).all() and median.le(upper + 1e-12).all())
    gates.append(_row(2, "Quantiles and conformal intervals are finite and monotone", "PASS" if monotone and calibrated_monotone else "FAIL", f"raw_quantile_monotone={monotone}; calibrated_lower_median_upper={calibrated_monotone}"))

    structured_metric_ok = not structured_metrics.empty and _finite(structured_metrics, {c for c in ("brier_score", "precision", "recall", "f1") if c in structured_metrics})
    conditional_ok = (
        not structured_selection.empty
        and "conditional_on_positive_target" in structured_selection
        and _as_bool(structured_selection["conditional_on_positive_target"]).all()
    )
    risk_rows = intervals.loc[
        intervals.get("case", pd.Series(dtype=str)).astype(str).isin(RISK_CASES)
        & ~intervals.get("optimizer_status", pd.Series(dtype=str)).astype(str).eq("baseline")
    ].copy() if not intervals.empty else pd.DataFrame()
    structured_risk_rows = risk_rows.loc[
        risk_rows.get("case", pd.Series(dtype=str)).astype(str).isin(STRUCTURED_RISK_CASES)
    ].copy()
    structured_operational = bool(
        not structured_risk_rows.empty
        and "structured_ev_scenario_enabled" in structured_risk_rows
        and _as_bool(structured_risk_rows["structured_ev_scenario_enabled"]).all()
        and "structured_ev_scenario_sha256" in structured_risk_rows
        and structured_risk_rows["structured_ev_scenario_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all()
    )
    gates.append(_row(3, "Structured EV hurdle forecasts are operationally coupled to risk scenarios", "PASS" if structured_metric_ok and conditional_ok and structured_operational else "FAIL", f"metric_rows={len(structured_metrics)}; positive_event_conditionals={conditional_ok}; structured_risk_rows={len(structured_risk_rows)}; operational_coupling={structured_operational}; C11 is the exact-future oracle and is intentionally excluded from the structured-forecast requirement"))

    cases = _case_set(case_metrics)
    expected_offline = set(OFFLINE_NOVELTY_CASES)
    offline_scope = expected_offline.issubset(cases)
    gates.append(_row(4, "All offline novelty cases C8-C11 are present", "PASS" if offline_scope else "FAIL", f"expected={sorted(expected_offline)}; observed={sorted(cases)}"))

    demand_range = float("inf")
    if offline_scope and "requested_kwh" in case_metrics:
        scoped = case_metrics.loc[case_metrics["case"].astype(str).isin(expected_offline)]
        requested = pd.to_numeric(scoped["requested_kwh"], errors="coerce")
        if requested.notna().all():
            demand_range = float(requested.max() - requested.min())
    gates.append(_row(5, "Matched novelty cases receive identical requested EV energy", "PASS" if demand_range <= 1e-8 else "FAIL", f"requested_energy_range={demand_range:.12g} kWh across C8-C11"))

    service_ok = False
    c4 = baseline_metrics.loc[baseline_metrics.get("case", pd.Series(dtype=str)).astype(str).eq("C4_PROPOSED")]
    c10 = case_metrics.loc[case_metrics.get("case", pd.Series(dtype=str)).astype(str).eq("C10_DC_JOINT_RISK_P2P")]
    service_evidence = "C4/C10 unavailable"
    if offline_scope and {"requested_kwh", "served_kwh", "unmet_kwh", "feasible_gate"}.issubset(case_metrics.columns):
        scoped = case_metrics.loc[case_metrics["case"].astype(str).isin(expected_offline)].copy()
        requested = pd.to_numeric(scoped["requested_kwh"], errors="coerce")
        served = pd.to_numeric(scoped["served_kwh"], errors="coerce")
        unmet = pd.to_numeric(scoped["unmet_kwh"], errors="coerce")
        service_ok = bool(np.isfinite(requested).all() and np.isfinite(served).all() and np.isfinite(unmet).all() and (requested - served - unmet).abs().le(1e-8).all() and _as_bool(scoped["feasible_gate"]).all())
        if is_smoke:
            service_evidence = (
                f"smoke_profile_C8_C11_identities_and_feasibility={service_ok}; "
                "baseline C4 comparison is intentionally reserved for the full profile"
            )
        elif len(c4) == 1 and len(c10) == 1:
            c4_served = float(c4["served_kwh"].iloc[0])
            c10_served = float(c10["served_kwh"].iloc[0])
            service_ok &= c10_served + 1e-8 >= c4_served
            service_evidence = f"C4_served={c4_served:.12g}; C10_served={c10_served:.12g}; identities_and_feasibility={service_ok}"
        else:
            service_ok = False
            service_evidence = "full-profile baseline C4 comparison unavailable"
    gates.append(_row(6, "C10 cannot improve by dropping EV service", "PASS" if service_ok else "FAIL", service_evidence))

    scheduler_meta = _read_json(scheduler_metadata_path) or {}
    risk_contract = bool(
        not risk_rows.empty
        and "scenario_count" in risk_rows
        and pd.to_numeric(risk_rows["scenario_count"], errors="coerce").gt(0).all()
        and "joint_scenario_sha256" in risk_rows
        and risk_rows["joint_scenario_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all()
        and "terminal_margin_kwh" in risk_rows
        and pd.to_numeric(risk_rows["terminal_margin_kwh"], errors="coerce").ge(-1e-6).all()
        and scheduler_meta.get("first_stage_nonanticipativity") is True
    )
    gates.append(_row(7, "Scenario-CVaR, first-stage nonanticipativity, and terminal feasibility", "PASS" if risk_contract else "FAIL", f"optimized_risk_rows={len(risk_rows)}; first_stage={scheduler_meta.get('first_stage_nonanticipativity')}; valid={risk_contract}"))

    expected_physical_cases = expected_offline | (
        {DIGITAL_NOVELTY_CASE} if DIGITAL_NOVELTY_CASE in cases else set()
    )
    physical_states = network.loc[
        network.get("network_record_type", pd.Series(dtype=str)).astype(str).eq("interval_state")
        & network.get("case", pd.Series(dtype=str)).astype(str).isin(expected_physical_cases)
    ].copy() if not network.empty else pd.DataFrame()
    expected_interval_keys: set[tuple[str, pd.Timestamp]] = set()
    observed_interval_keys: set[tuple[str, pd.Timestamp]] = set()
    duplicate_state_keys = True
    if not intervals.empty and {"case", "timestamp"}.issubset(intervals.columns):
        expected_frame = intervals.loc[
            intervals["case"].astype(str).isin(expected_physical_cases),
            ["case", "timestamp"],
        ].copy()
        expected_frame["case"] = expected_frame["case"].astype(str)
        expected_frame["timestamp"] = pd.to_datetime(
            expected_frame["timestamp"],
            utc=True,
            errors="coerce",
        )
        if expected_frame["timestamp"].notna().all():
            expected_interval_keys = set(
                expected_frame.drop_duplicates().itertuples(index=False, name=None)
            )
    if not physical_states.empty and {"case", "timestamp"}.issubset(physical_states.columns):
        state_key_frame = physical_states[["case", "timestamp"]].copy()
        state_key_frame["case"] = state_key_frame["case"].astype(str)
        state_key_frame["timestamp"] = pd.to_datetime(
            state_key_frame["timestamp"],
            utc=True,
            errors="coerce",
        )
        if state_key_frame["timestamp"].notna().all():
            duplicate_state_keys = bool(
                state_key_frame.duplicated(["case", "timestamp"]).any()
            )
            observed_interval_keys = set(
                state_key_frame.itertuples(index=False, name=None)
            )
    complete_network_coverage = bool(
        expected_interval_keys
        and observed_interval_keys == expected_interval_keys
        and not duplicate_state_keys
    )
    network_ok = bool(
        not physical_states.empty
        and complete_network_coverage
        and {"post_voltage_violations", "post_current_violations"}.issubset(physical_states.columns)
        and pd.to_numeric(physical_states["post_voltage_violations"], errors="coerce").fillna(1).eq(0).all()
        and pd.to_numeric(physical_states["post_current_violations"], errors="coerce").fillna(1).eq(0).all()
        and ("network_interval_feasible" not in physical_states or _as_bool(physical_states["network_interval_feasible"]).all())
    )
    gates.append(
        _row(
            8,
            "Main novelty cases have complete AC-feasible interval coverage",
            "PASS" if network_ok else "FAIL",
            (
                f"expected_case_timestamp_keys={len(expected_interval_keys)}; "
                f"observed_interval_state_keys={len(observed_interval_keys)}; "
                f"duplicate_interval_states={duplicate_state_keys}; "
                f"zero_violations_and_feasible={network_ok}"
            ),
        )
    )

    if not settlement.empty and {"sent_mwh", "received_mwh", "loss_mwh"}.issubset(settlement.columns):
        sent_mwh = pd.to_numeric(settlement["sent_mwh"], errors="coerce")
        received_mwh = pd.to_numeric(settlement["received_mwh"], errors="coerce")
        loss_mwh = pd.to_numeric(settlement["loss_mwh"], errors="coerce")
        loss_error_mwh = (sent_mwh - received_mwh - loss_mwh).abs()
        loss_error = float(loss_error_mwh.max()) / 1000.0 if loss_error_mwh.notna().all() else float("inf")
    else:
        loss_error = _max_abs_identity(settlement, "sent_kwh", ("received_kwh", "loss_kwh"))

    if not settlement.empty and {
        "buyer_payment_microcurrency",
        "seller_credit_microcurrency",
        "network_charge_microcurrency",
    }.issubset(settlement.columns):
        payment_residual = (
            pd.to_numeric(settlement["buyer_payment_microcurrency"], errors="coerce")
            - pd.to_numeric(settlement["seller_credit_microcurrency"], errors="coerce")
            - pd.to_numeric(settlement["network_charge_microcurrency"], errors="coerce")
        )
        residual_ok = bool(payment_residual.notna().all() and payment_residual.eq(0).all())
    elif not settlement.empty and "settlement_residual_microcurrency" in settlement:
        residual_ok = bool(pd.to_numeric(settlement["settlement_residual_microcurrency"], errors="coerce").fillna(1).eq(0).all())
    elif not settlement.empty and "settlement_residual" in settlement:
        residual_ok = bool(pd.to_numeric(settlement["settlement_residual"], errors="coerce").fillna(1.0).abs().le(1e-12).all())
    else:
        residual_ok = False
    trade_link_ok = bool(is_smoke)
    trade_link_error_mwh = float("nan")
    trade_link_rows = 0
    if not is_smoke:
        trade_network = network.loc[
            ~network.get("network_record_type", pd.Series(dtype=str))
            .astype(str)
            .eq("interval_state")
        ].copy() if not network.empty else pd.DataFrame()
        identity_columns = {
            "case",
            "timestamp",
            "trade_id",
            "seller_id",
            "buyer_id",
        }
        network_columns = identity_columns | {
            "approved_sent_kwh",
            "received_kwh",
            "loss_kwh",
        }
        settlement_columns = identity_columns | {
            "network_approved_mwh",
            "sent_mwh",
            "received_mwh",
            "loss_mwh",
        }
        if (
            not trade_network.empty
            and not settlement.empty
            and network_columns.issubset(trade_network.columns)
            and settlement_columns.issubset(settlement.columns)
        ):
            left = trade_network[list(network_columns)].copy()
            right = settlement[list(settlement_columns)].copy()
            for frame in (left, right):
                frame["case"] = frame["case"].astype(str)
                frame["trade_id"] = frame["trade_id"].astype(str)
                frame["seller_id"] = frame["seller_id"].astype(str)
                frame["buyer_id"] = frame["buyer_id"].astype(str)
                frame["timestamp"] = pd.to_datetime(
                    frame["timestamp"],
                    utc=True,
                    errors="coerce",
                )
            key_columns = ["case", "timestamp", "trade_id", "seller_id", "buyer_id"]
            unique_network = not left.duplicated(key_columns).any()
            unique_settlement = not right.duplicated(key_columns).any()
            merged = right.merge(
                left,
                on=key_columns,
                how="left",
                validate="one_to_one" if unique_network and unique_settlement else None,
                indicator=True,
            )
            numeric_columns = [
                "network_approved_mwh",
                "sent_mwh",
                "received_mwh",
                "loss_mwh",
                "approved_sent_kwh",
                "received_kwh",
                "loss_kwh",
            ]
            numeric_complete = all(
                pd.to_numeric(merged[column], errors="coerce").notna().all()
                for column in numeric_columns
            ) if not merged.empty else False
            if numeric_complete:
                approved_network_mwh = (
                    pd.to_numeric(merged["approved_sent_kwh"], errors="raise")
                    * 1_000_000.0
                )
                received_network_mwh = (
                    pd.to_numeric(merged["received_kwh"], errors="raise")
                    * 1_000_000.0
                )
                loss_network_mwh = (
                    pd.to_numeric(merged["loss_kwh"], errors="raise")
                    * 1_000_000.0
                )
                residuals = pd.concat(
                    [
                        (
                            pd.to_numeric(
                                merged["network_approved_mwh"],
                                errors="raise",
                            )
                            - approved_network_mwh
                        ).abs(),
                        (
                            pd.to_numeric(merged["sent_mwh"], errors="raise")
                            - approved_network_mwh
                        ).abs(),
                        (
                            pd.to_numeric(merged["received_mwh"], errors="raise")
                            - received_network_mwh
                        ).abs(),
                        (
                            pd.to_numeric(merged["loss_mwh"], errors="raise")
                            - loss_network_mwh
                        ).abs(),
                    ],
                    axis=0,
                    ignore_index=True,
                )
                trade_link_error_mwh = float(residuals.max()) if len(residuals) else 0.0
                trade_link_rows = int(len(merged))
                trade_link_ok = bool(
                    len(merged) == len(right) == len(left)
                    and merged["_merge"].eq("both").all()
                    and unique_network
                    and unique_settlement
                    and trade_link_error_mwh <= 1.0 + 1e-9
                )
    settlement_ok = bool(
        not settlement.empty
        and loss_error <= 1e-6
        and residual_ok
        and trade_link_ok
    )
    gates.append(
        _row(
            9,
            "Delivered-energy settlement, loss identity, and network-trade linkage pass",
            "PASS" if settlement_ok else "FAIL",
            (
                f"settlement_rows={len(settlement)}; "
                f"max_sent_received_loss_error={loss_error:.12g} kWh; "
                f"exact_integer_or_zero_residual={residual_ok}; "
                f"network_settlement_link_rows={trade_link_rows}; "
                f"max_network_settlement_link_error={trade_link_error_mwh} mWh; "
                f"linkage_required={not is_smoke}; linkage_pass={trade_link_ok}"
            ),
        )
    )

    oracle_ok = bool("C11_RISK_ORACLE" in cases and scheduler_meta.get("oracle_same_optimizer") is True and scheduler_meta.get("first_stage_nonanticipativity") is True)
    gates.append(_row(10, "C11 uses the same risk optimizer and first-stage contract", "PASS" if oracle_ok else "FAIL", f"oracle_same_optimizer={scheduler_meta.get('oracle_same_optimizer')}; first_stage_nonanticipativity={scheduler_meta.get('first_stage_nonanticipativity')}"))

    c12_present = DIGITAL_NOVELTY_CASE in cases
    iot_payload = _read_json(audit_dir / "novelty_iot_testbed_metrics.json")
    if not c12_present and iot_payload is None:
        iot_status = "PENDING_EXTERNAL"
        iot_evidence = "C12 real MQTT execution has not been supplied"
    else:
        iot_ok = bool(c12_present and iot_payload and iot_payload.get("is_research_evidence") is True and iot_payload.get("is_real_mqtt") is True and iot_payload.get("energy_decisions_match_c10") is True and iot_payload.get("all_plan_receipts_successful") is True and iot_payload.get("plan_delivery_order_valid") is True)
        iot_status = "PASS" if iot_ok else "FAIL"
        iot_evidence = f"C12_present={c12_present}; real_MQTT={None if iot_payload is None else iot_payload.get('is_real_mqtt')}; C10_equality={None if iot_payload is None else iot_payload.get('energy_decisions_match_c10')}; plan_receipts={None if iot_payload is None else iot_payload.get('successful_plan_receipts')}"
    gates.append(_row(11, "C12 matches C10 through real MQTT and pre-delivery Besu commitments", iot_status, iot_evidence))

    chain_payload = _read_json(audit_dir / "novelty_blockchain_metrics.json")
    if chain_payload is None:
        chain_status = "PENDING_EXTERNAL"
        chain_evidence = "C12 IPFS/Merkle/post-delivery Besu evidence has not been supplied"
    else:
        batches = chain_payload.get("batches") if isinstance(chain_payload.get("batches"), list) else []
        batch_ok = bool(batches and all(batch.get("ipfs_status") == "success" and str(batch.get("ipfs_cid", "")).startswith("b") and batch.get("besu_status") == "success" and batch.get("proofs_verified") is True for batch in batches))
        chain_ok = bool(chain_payload.get("status") == "success_local_merkle" and chain_payload.get("is_research_evidence") is True and int(chain_payload.get("successful_besu_transactions", 0)) == int(chain_payload.get("batch_count", -1)) > 0 and chain_payload.get("audit_replay_verified") is True and chain_payload.get("pre_delivery_plan_replay_verified") is True and batch_ok)
        chain_status = "PASS" if chain_ok else "FAIL"
        chain_evidence = f"status={chain_payload.get('status')}; batches={chain_payload.get('batch_count')}; successful_Besu={chain_payload.get('successful_besu_transactions')}; replay={chain_payload.get('audit_replay_verified')}; all_batch_CID_receipt_proofs={batch_ok}"
    gates.append(_row(12, "C12 IPFS, Merkle, Besu, and replay evidence pass", chain_status, chain_evidence))

    expected_stress_names = list(((scenarios_config.get("stress") or {}).get("named") or []))
    expected_seeds = [int(value) for value in base_config.get("scenario_seeds", [])]
    expected_stress_rows = len(expected_stress_names) * len(expected_seeds) * 2
    if stress.empty:
        stress_status = "PENDING_FULL_PROFILE"
        stress_evidence = f"expected_rows={expected_stress_rows}; observed=0"
    else:
        stress_cases = _case_set(stress)
        no_errors = "stress_status" not in stress or not stress["stress_status"].astype(str).eq("ERROR").any()
        keys_ok = bool({"seed", "stress_name", "case"}.issubset(stress.columns) and not stress.duplicated(["seed", "stress_name", "case"]).any())
        stress_ok = bool(len(stress) == expected_stress_rows and stress_cases == {"C4_PROPOSED", "C10_DC_JOINT_RISK_P2P"} and no_errors and keys_ok)
        stress_status = "PASS" if stress_ok else "FAIL"
        stress_evidence = f"expected_rows={expected_stress_rows}; observed={len(stress)}; cases={sorted(stress_cases)}; no_errors={no_errors}; unique_keys={keys_ok}"
    gates.append(_row(13, "Five-seed fourteen-scenario C4/C10 stress matrix is complete", stress_status, stress_evidence))

    if statistics.empty:
        statistics_status = "PENDING_FULL_PROFILE"
        statistics_evidence = "paired C4/C10 novelty statistics are unavailable"
    else:
        required_stats = {"metric", "matched_units", "holm_adjusted_p", "rank_biserial_effect", "configured_seed_coverage_complete", "claim_eligibility"}
        statistics_ok = bool(required_stats.issubset(statistics.columns) and pd.to_numeric(statistics["matched_units"], errors="coerce").ge(5).all() and _finite(statistics, {"holm_adjusted_p", "rank_biserial_effect"}) and _as_bool(statistics["configured_seed_coverage_complete"]).all() and statistics["claim_eligibility"].astype(str).eq("ELIGIBLE").all())
        statistics_status = "PASS" if statistics_ok else "FAIL"
        statistics_evidence = f"rows={len(statistics)}; matched_units>=5; Holm/effect_size/seed_coverage/eligibility={statistics_ok}"
    gates.append(_row(14, "Paired novelty statistical comparison is complete", statistics_status, statistics_evidence))

    runtime_cases = _case_set(runtime)
    control_ms = float(base_config.get("slot_minutes", 15)) * 60_000.0
    runtime_required = {"C10_DC_JOINT_RISK_P2P"} | ({DIGITAL_NOVELTY_CASE} if c12_present else set())
    runtime_ok = runtime_required.issubset(runtime_cases) and "full_loop_runtime_ms" in runtime
    p95_values: dict[str, float] = {}
    if runtime_ok:
        for case in sorted(runtime_required):
            values = pd.to_numeric(runtime.loc[runtime["case"].astype(str).eq(case), "full_loop_runtime_ms"], errors="coerce").dropna()
            p95 = float(values.quantile(0.95)) if not values.empty else float("inf")
            p95_values[case] = p95
            runtime_ok &= np.isfinite(p95) and p95 < control_ms
    gates.append(_row(15, "Risk-control p95 runtime is below the control interval", "PASS" if runtime_ok else "FAIL", f"control_interval_ms={control_ms:.0f}; p95={p95_values}"))

    required_files = [
        "probabilistic_calibrated_forecasts.csv",
        "structured_ev_arrival_probability.csv",
        "structured_ev_arrival_count_quantiles.csv",
        "structured_ev_arrival_energy_quantiles.csv",
        "structured_ev_dwell_quantiles.csv",
        "novelty_case_metrics.csv",
        "novelty_case_interval_results.csv",
        "novelty_case_session_results.csv",
        "novelty_network_validated_trades.csv",
        "novelty_settlement.csv",
        "novelty_runtime.csv",
    ]
    missing = [name for name in required_files if not (input_dir / name).is_file()]
    gates.append(_row(16, "Required novelty artifacts are present", "PASS" if not missing else "FAIL", f"missing={missing}"))
    gates.append(_row(17, "No fabricated novelty value anywhere", "MANUAL_REVIEW", "requires independent provenance review; favorable metrics cannot prove absence of fabrication"))

    gate_frame = pd.DataFrame(gates)
    technical = gate_frame.loc[gate_frame["gate_id"].astype(int).le(16)]
    failing = technical.loc[technical["status"].eq("FAIL")]
    pending = technical.loc[technical["status"].str.startswith("PENDING")]
    if is_smoke:
        smoke_internal = technical.loc[technical["gate_id"].le(10)]
        status = "SUCCESS_SMOKE" if smoke_internal["status"].eq("PASS").all() else "FAILED"
    elif not failing.empty:
        status = "FAILED"
    elif not pending.empty:
        status = "COMPLETED_WITH_EXTERNAL_OR_FULL_PROFILE_PENDING"
    else:
        status = "SUCCESS"
    return NoveltyGateSummary(
        gates=gate_frame,
        status=status,
        profile_classification=profile_classification,
        passing_gate_count=int(technical["status"].eq("PASS").sum()),
        technical_gate_count=int(len(technical)),
        nonpassing_gate_count=int((~technical["status"].eq("PASS")).sum()),
    )
