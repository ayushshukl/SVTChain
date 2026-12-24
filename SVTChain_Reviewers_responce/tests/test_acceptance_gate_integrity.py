from __future__ import annotations

from pathlib import Path

import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.evaluation.metrics import summarize_case
from objective3.evaluation.reporting import evaluate_acceptance_gates


def _statuses(frames: dict[str, pd.DataFrame], **metadata: object) -> pd.Series:
    gates = evaluate_acceptance_gates(
        frames,
        metadata={"repo_root": Path("Z:/not-a-repository"), **metadata},
    ).set_index("gate_id")
    return gates["status"]


def _trade_frames(*, supply: float = 1.0, received: float = 0.9, loss: float = 0.1) -> dict[str, pd.DataFrame]:
    timestamp = "2019-01-01T00:00:00Z"
    return {
        "intervals": pd.DataFrame(
            [{
                "timestamp": timestamp,
                "case": "C4_PROPOSED",
                "scenario_id": "S1",
                "seed": 42,
                "pretrade_surplus_kwh": supply,
                "pretrade_deficit_kwh": 1.0,
                "microgrid_id": "MG1",
            }]
        ),
        "network": pd.DataFrame(
            [{
                "network_record_type": "trade",
                "trade_id": "T1",
                "timestamp": timestamp,
                "case": "C4_PROPOSED",
                "scenario_id": "S1",
                "seed": 42,
                "proposed_kwh": 1.0,
                "approved_sent_kwh": 1.0,
                "received_kwh": received,
                "loss_kwh": loss,
                "seller_id": "MG1",
                "buyer_id": "MG1",
            }]
        ),
        "settlement": pd.DataFrame(
            [{
                "trade_id": "T1",
                "timestamp": timestamp,
                "case": "C4_PROPOSED",
                "scenario_id": "S1",
                "seed": 42,
                "sent_kwh": 1.0,
                "received_kwh": received,
                "loss_kwh": loss,
                "seller_id": "MG1",
                "buyer_id": "MG1",
            }]
        ),
    }


def _complete_statistics() -> pd.DataFrame:
    metrics = (
        "grid_import_kwh",
        "grid_energy_cost",
        "pv_utilization",
        "curtailment_kwh",
        "peak_grid_kw",
        "p2p_delivered_kwh",
        "reliability",
        "deadline_completion_rate",
    )
    return pd.DataFrame(
        [{
            "case_a": "C1_REACTIVE_P2P",
            "case_b": "C4_PROPOSED",
            "metric": metric,
            "matched_units": 5,
            "a_mean": 8.0,
            "b_mean": 7.0,
            "paired_difference_mean_b_minus_a": -1.0,
            "paired_difference_std": 0.2,
            "paired_difference_median": -1.0,
            "ci95_low": -1.2,
            "ci95_high": -0.8,
            "wilcoxon_p": 0.0625,
            "holm_adjusted_p": 0.5,
            "rank_biserial_effect": -1.0,
            "comparison_feasibility_gate": True,
            "claim_eligibility": "ELIGIBLE",
            "statistical_unit": "matched_day_within_scenario_and_seed",
            "data_classification": "derived_paired_statistical_result",
            "distinct_seed_count": 3,
            "distinct_scenario_count": 3,
            "configured_seed_count": 3,
            "configured_seed_coverage_complete": True,
            "replicate_scope": "unperturbed_normal_stress_scenario_across_configured_seeds",
        } for metric in metrics]
    )


def test_network_gates_ignore_unscreened_c5_and_require_executed_interval_states() -> None:
    rows = pd.DataFrame(
        [
            {
                "network_record_type": "interval_state",
                "case": "C4_PROPOSED",
                "network_screening_executed": True,
                "network_interval_feasible": True,
                "post_voltage_violations": 0,
                "post_current_violations": 0,
            },
            {
                "network_record_type": "interval_state",
                "case": "C5_NO_AC",
                "network_screening_executed": False,
                "network_interval_feasible": False,
                "post_voltage_violations": 99,
                "post_current_violations": 99,
            },
        ]
    )
    intervals = pd.DataFrame(
        [
            {"case": "C4_PROPOSED", "timestamp": "2019-01-01T00:00:00Z"},
            {"case": "C5_NO_AC", "timestamp": "2019-01-01T00:00:00Z"},
        ]
    )
    status = _statuses(
        {"network": rows, "intervals": intervals},
        matched_case_names=["C4_PROPOSED", "C5_NO_AC"],
    )
    assert status.loc[13] == "PASS"
    assert status.loc[14] == "PASS"

    status = _statuses({"network": rows.loc[rows["case"].eq("C5_NO_AC")]})
    assert status.loc[13] == "NOT_EVALUATED"
    assert status.loc[14] == "NOT_EVALUATED"


def test_energy_gate_requires_both_session_and_interval_identities() -> None:
    cases = pd.DataFrame([{"energy_identity_error_kwh": 0.0}])
    assert _statuses({"case_metrics": cases}).loc[10] == "NOT_EVALUATED"
    cases["interval_energy_balance_error_kwh"] = 1e-3
    assert _statuses({"case_metrics": cases}).loc[10] == "NOT_EVALUATED"

    frames = {
        "sessions": pd.DataFrame(
            [{
                "case": "C4_PROPOSED",
                "requested_energy_kwh": 1.0,
                "served_energy_kwh": 1.0,
                "unmet_energy_kwh": 0.0,
            }]
        ),
        "intervals": pd.DataFrame(
            [{
                "case": "C4_PROPOSED",
                "timestamp": "2019-01-01T00:00:00Z",
                "scheduled_kwh": 1.0,
                "grid_import_kwh": 1.0,
                "pv_used_kwh": 0.0,
            }]
        ),
        "network": pd.DataFrame(
            [{
                "case": "C4_PROPOSED",
                "timestamp": "2019-01-01T00:00:00Z",
                "network_record_type": "interval_state",
                "network_screening_executed": True,
                "post_power_balance_residual_kwh": 0.0,
            }]
        ),
    }
    assert _statuses(
        frames, matched_case_names=["C4_PROPOSED"]
    ).loc[10] == "PASS"
    frames["sessions"].loc[0, "served_energy_kwh"] = 0.5
    assert _statuses(
        frames, matched_case_names=["C4_PROPOSED"]
    ).loc[10] == "FAIL"


def test_explicit_stale_warning_invalidates_research_result_gates() -> None:
    cases = pd.DataFrame(
        [
            {
                "case": "C1_REACTIVE_P2P",
                "requested_kwh": 1.0,
                "served_kwh": 1.0,
                "energy_identity_error_kwh": 0.0,
                "interval_energy_balance_error_kwh": 0.0,
            },
            {
                "case": "C4_PROPOSED",
                "requested_kwh": 1.0,
                "served_kwh": 1.0,
                "energy_identity_error_kwh": 0.0,
                "interval_energy_balance_error_kwh": 0.0,
            },
        ]
    )
    status = _statuses(
        {"case_metrics": cases},
        matched_case_names=["C1_REACTIVE_P2P", "C4_PROPOSED"],
        stale_artifacts_invalidated=True,
        stale_artifact_warning="pre-fix outputs",
    )
    assert status.loc[4] == "NOT_EVALUATED"
    assert status.loc[9] == "NOT_EVALUATED"
    assert status.loc[10] == "NOT_EVALUATED"


def test_market_conservation_and_loss_identity_are_independent_gates() -> None:
    loss_mismatch = _trade_frames(received=0.8, loss=0.1)
    status = _statuses(loss_mismatch)
    assert status.loc[11] == "PASS"
    assert status.loc[12] == "FAIL"

    market_excess = _trade_frames(supply=0.5, received=0.9, loss=0.1)
    status = _statuses(market_excess)
    assert status.loc[11] == "FAIL"
    assert status.loc[12] == "PASS"


def test_gate6_requires_partition_policy_test_and_run_metadata_audit() -> None:
    basic = {"no_future_leakage": True}
    assert _statuses({}, **basic).loc[6] == "NOT_EVALUATED"
    complete = {
        **basic,
        "forecast_history_policy": "chronological_source_day_holdout_v2",
        "expected_forecast_history_policy": "chronological_source_day_holdout_v2",
        "causal_history_partition_test_passed": True,
        "forecast_scenario_metadata_verified": True,
    }
    assert _statuses({}, **complete).loc[6] == "PASS"
    complete["forecast_history_policy"] = "overlapping_history"
    assert _statuses({}, **complete).loc[6] == "FAIL"


def test_real_mqtt_alone_does_not_pass_closed_loop_c7_gate() -> None:
    base = {
        "status": "success",
        "transport": "mqtt",
        "is_real_mqtt": True,
        "is_research_evidence": True,
        "case": "C7_FULL_DIGITAL_TESTBED",
        "mode": "closed-loop",
        "gateway_to_scheduler_state_path": True,
        "future_rows_visible_to_scheduler": True,
        "energy_decisions_match_c4": True,
        "maximum_c4_c7_scheduled_difference_kwh": 0.0,
        "compared_decision_rows": 10,
        "state_intervals": 2,
        "state_messages": 12,
        "market_network_decision_committed_before_delivery": True,
        "plan_delivery_order_valid": True,
        "settlement_consumed_committed_decisions": True,
        "causal_execution_order": (
            "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
        ),
    }
    assert _statuses({"iot": pd.DataFrame([base])}).loc[17] == "FAIL"
    base["future_rows_visible_to_scheduler"] = False
    assert _statuses({"iot": pd.DataFrame([base])}).loc[17] == "PASS"


def test_gate17_fails_attempted_real_c7_integrity_but_keeps_unavailability_pending() -> None:
    failed_integrity = {
        "status": "success",
        "transport": "paho_mqtt",
        "is_real_mqtt": True,
        "is_research_evidence": False,
        "case": "C7_FULL_DIGITAL_TESTBED",
        "mode": "closed-loop",
        "gateway_to_scheduler_state_path": True,
        "future_rows_visible_to_scheduler": False,
        "energy_decisions_match_c4": False,
        "maximum_c4_c7_scheduled_difference_kwh": 2.56672,
        "compared_decision_rows": 14_400,
        "state_intervals": 2_880,
        "state_messages": 22_165,
        "market_network_decision_committed_before_delivery": True,
        "plan_delivery_order_valid": True,
        "settlement_consumed_committed_decisions": True,
        "causal_execution_order": (
            "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
        ),
    }
    gates = evaluate_acceptance_gates(
        {"iot": pd.DataFrame([failed_integrity])},
        metadata={"repo_root": Path("Z:/not-a-repository")},
    ).set_index("gate_id")
    assert gates.loc[17, "status"] == "FAIL"
    assert "attempted rows=1; qualifying rows=0" in gates.loc[17, "evidence"]

    successful = {
        **failed_integrity,
        "is_research_evidence": True,
        "energy_decisions_match_c4": True,
        "maximum_c4_c7_scheduled_difference_kwh": 0.0,
    }
    gates = evaluate_acceptance_gates(
        {"iot": pd.DataFrame([successful, failed_integrity])},
        metadata={"repo_root": Path("Z:/not-a-repository")},
    ).set_index("gate_id")
    assert gates.loc[17, "status"] == "FAIL"
    assert "attempted rows=2; qualifying rows=1" in gates.loc[17, "evidence"]

    unavailable = {
        "status": "external_service_unavailable",
        "service": "mqtt",
        "case": "C7_FULL_DIGITAL_TESTBED",
        "mode": "closed-loop",
        "is_real_mqtt": False,
        "is_research_evidence": False,
    }
    gates = evaluate_acceptance_gates(
        {"iot": pd.DataFrame([unavailable])},
        metadata={"repo_root": Path("Z:/not-a-repository")},
    ).set_index("gate_id")
    assert gates.loc[17, "status"] == "PENDING_EXTERNAL"
    assert "explicitly reports external service unavailability" in gates.loc[17, "evidence"]


def test_statistical_gate_validates_complete_paired_schema_and_values() -> None:
    incomplete = pd.DataFrame([{"matched_units": 5}])
    assert _statuses({"statistics": incomplete}).loc[22] == "NOT_EVALUATED"
    complete = _complete_statistics()
    assert _statuses(
        {"statistics": complete}, stress_matrix_complete=True
    ).loc[22] == "PASS"
    assert _statuses({"statistics": complete}).loc[22] == "NOT_EVALUATED"
    complete.loc[0, "holm_adjusted_p"] = 1.5
    assert _statuses(
        {"statistics": complete}, stress_matrix_complete=True
    ).loc[22] == "FAIL"


def test_case_metrics_never_pass_network_gate_without_executed_screening() -> None:
    intervals = pd.DataFrame(
        [{
            "timestamp": "2019-01-01T00:00:00Z",
            "scheduled_kwh": 1.0,
            "pv_available_kwh": 0.0,
            "pv_used_kwh": 0.0,
            "grid_import_kwh": 1.0,
            "pv_curtailment_kwh": 0.0,
        }]
    )
    sessions = pd.DataFrame(
        [{
            "requested_energy_kwh": 1.0,
            "served_energy_kwh": 1.0,
            "unmet_energy_kwh": 0.0,
            "deadline_complete": True,
        }]
    )
    runtime = pd.DataFrame(
        [{"optimizer_runtime_ms": 1.0, "full_loop_runtime_ms": 2.0}]
    )
    metrics = summarize_case("C5_NO_AC", intervals, sessions, runtime)
    assert metrics["network_screening_executed"] is False
    assert metrics["network_gate"] is False
    assert metrics["feasible_gate"] is False
