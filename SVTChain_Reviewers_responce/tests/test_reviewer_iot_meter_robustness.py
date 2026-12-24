from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from objective3.reviewer_revision.iot_meter_robustness import (
    FAULT_CONDITIONS,
    METER_CONDITIONS,
    load_config,
    simulate_fault_trial,
    simulate_meter_trial,
)


ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    config = deepcopy(load_config(ROOT / "configs" / "reviewer_revision_iot_meter.yaml"))
    config["trades_per_trial"] = 12
    return config


def _trades(count: int = 12) -> pd.DataFrame:
    rows = []
    participants = ("MG1", "MG2", "MG3")
    for index in range(count):
        seller = participants[index % len(participants)]
        buyer = participants[(index + 1) % len(participants)]
        sent = 100_000 + index * 1_003
        loss = index % 4
        received = sent - loss
        rows.append(
            {
                "timestamp": pd.Timestamp("2019-01-01T00:00:00Z")
                + pd.Timedelta(minutes=15 * index),
                "case": "C10_DC_JOINT_RISK_P2P",
                "trade_id": f"TEST-T{index:04d}",
                "seller_id": seller,
                "buyer_id": buyer,
                "proposed_mwh": sent,
                "network_approved_mwh": sent,
                "sent_mwh": sent,
                "received_mwh": received,
                "loss_mwh": loss,
                "energy_price_microcurrency_per_kwh": 145_000,
                "network_charge_microcurrency_per_kwh": 10_000,
            }
        )
    return pd.DataFrame(rows)


def test_fault_injection_is_deterministic() -> None:
    config = _config()
    trades = _trades()
    first = simulate_fault_trial(
        trades,
        condition="message_reordering",
        trial=2,
        config=config,
        seed=812_001,
    )
    second = simulate_fault_trial(
        trades,
        condition="message_reordering",
        trial=2,
        config=config,
        seed=812_001,
    )
    assert first[0] == second[0]
    assert first[3] == second[3]
    assert_frame_equal(pd.DataFrame(first[1]), pd.DataFrame(second[1]), check_dtype=True)
    assert_frame_equal(pd.DataFrame(first[2]), pd.DataFrame(second[2]), check_dtype=True)


def test_every_iot_fault_class_is_nonvacuous_and_recovers_with_valid_audit() -> None:
    config = _config()
    trades = _trades()
    for offset, condition in enumerate(FAULT_CONDITIONS):
        metrics, events, transactions, audit = simulate_fault_trial(
            trades,
            condition=condition,
            trial=0,
            config=config,
            seed=900_000 + offset,
        )
        if condition == "no_fault_control":
            assert metrics["fault_exposures"] == 0
            assert metrics["retry_messages"] == 0
        else:
            assert metrics["fault_exposures"] > 0
            assert any(row["fault_action"] != "none" for row in events)
        assert metrics["eventually_completed_trades"] == len(trades)
        assert metrics["audit_records"] == len(trades)
        assert metrics["audit_proofs_verified"] == len(trades)
        assert metrics["audit_integrity_rate"] == 1.0
        assert metrics["tamper_control_detected"] is True
        assert metrics["energy_identity_failures"] == 0
        assert metrics["settlement_balance_failures"] == 0
        assert audit["record_count"] == len(trades)
        assert len(transactions) == len(trades)


def test_meter_faults_are_nonvacuous_and_policy_never_settles_outside_tolerance() -> None:
    config = _config()
    trades = _trades()
    fail_closed_conditions = {
        "calibration_bias",
        "clock_skew",
        "measurement_dropout",
        "conflicting_observations",
    }
    for offset, condition in enumerate(METER_CONDITIONS):
        rows, audit = simulate_meter_trial(
            trades,
            condition=condition,
            trial=0,
            config=config,
            seed=910_000 + offset,
        )
        frame = pd.DataFrame(rows)
        if condition == "perfect_meter_control":
            assert not frame["fault_exposed"].any()
            assert frame["policy_outcome"].eq("settled_within_tolerance").all()
            assert frame["settlement_error_microcurrency"].eq(0).all()
        else:
            assert frame["fault_exposed"].sum() > 0
        if condition in fail_closed_conditions:
            exposed = frame.loc[frame["fault_exposed"]]
            assert exposed["policy_outcome"].eq("rejected_fail_closed").all()
        if condition == "measurement_noise":
            exposed = frame.loc[frame["fault_exposed"]]
            assert (
                exposed["observed_received_mwh"] != exposed["true_received_mwh"]
            ).any()
        assert not frame["false_accept_outside_tolerance"].any()
        assert frame["audit_proof_verified"].all()
        assert frame["energy_identity_ok"].all()
        assert frame["settlement_balance_ok"].all()
        assert audit["proofs_verified"] == len(frame)
        assert audit["tamper_control_detected"] is True
