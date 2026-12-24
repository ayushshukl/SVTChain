from __future__ import annotations

import pandas as pd

from objective3.experiments import _market_network_commitment_payload


def test_commitment_payload_uses_dynamic_novelty_case():
    timestamp = pd.Timestamp("2019-01-01T00:00:00", tz="America/Los_Angeles")
    intervals = pd.DataFrame([
        {
            "timestamp": timestamp, "microgrid_id": mg, "scheduled_kwh": 0.0,
            "local_pv_used_kwh": 0.0, "p2p_sent_kwh": 0.0,
            "p2p_delivered_kwh": 0.0, "grid_import_kwh": 0.0,
            "pv_used_kwh": 0.0, "pv_curtailment_kwh": 0.0,
        }
        for mg in ("MG1", "MG2", "MG3", "MG4", "MG5")
    ])
    network = pd.DataFrame([{
        "network_record_type": "interval_state", "network_screening_executed": True,
        "market_policy": "mpc_consistent_confidence_weighted_water_filling",
        "fairness_enabled": True, "network_id": "N", "topology_status": "ok",
        "network_interval_feasible": True, "post_min_voltage_pu": 1.0,
        "post_max_voltage_pu": 1.0, "post_max_current_a": 0.0,
        "post_voltage_violations": 0, "post_current_violations": 0,
        "full_state_total_i2r_loss_kwh": 0.0, "network_decision_reason": "ok",
    }])
    payload = _market_network_commitment_payload(
        timestamp, intervals, network, case="C12_RISK_DIGITAL_TESTBED"
    )
    assert payload["case"] == "C12_RISK_DIGITAL_TESTBED"
