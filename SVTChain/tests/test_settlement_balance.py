from __future__ import annotations

import unittest

from objective3.settlement import (
    MeterObservation,
    MeterSide,
    kwh_to_mwh,
    reconcile_meter_observations,
    settle_batch,
    settle_delivered_trade,
)
from objective3.iot.smart_meter_emulator import SmartMeterEmulator


class SettlementBalanceTests(unittest.TestCase):
    def test_milliwatt_hour_scale_is_physical_si(self) -> None:
        self.assertEqual(kwh_to_mwh("1"), 1_000_000)
        self.assertEqual(kwh_to_mwh("0.000001"), 1)

    @staticmethod
    def delivery():
        sent = MeterObservation(
            schema_version="objective3.meter.v1",
            meter_id="MG1:sent",
            trade_id="T1",
            participant_id="MG1",
            side=MeterSide.SELLER_SENT,
            timestamp="2026-01-01T00:00:00Z",
            energy_mwh=9_500_000,
            source_kind="measured",
        )
        received = MeterObservation(
            schema_version="objective3.meter.v1",
            meter_id="MG5:received",
            trade_id="T1",
            participant_id="MG5",
            side=MeterSide.BUYER_RECEIVED,
            timestamp="2026-01-01T00:00:00Z",
            energy_mwh=9_300_000,
            source_kind="measured",
        )
        return reconcile_meter_observations(
            sent,
            received,
            seller_id="MG1",
            buyer_id="MG5",
            proposed_kwh=10.0,
            network_approved_kwh=9.5,
            network_predicted_loss_kwh=0.2,
        )

    def test_meter_and_settlement_identities_are_exact_integer_equalities(self) -> None:
        delivery = self.delivery()
        self.assertAlmostEqual(delivery.received_kwh, 9.3)
        self.assertEqual(delivery.loss_identity_residual_mwh, 0)
        record = settle_delivered_trade(
            delivery,
            unit_energy_price="0.14",
            network_charge_per_kwh="0.01",
            grid_import_tariff="0.18",
            feed_in_tariff="0.06",
        )
        self.assertEqual(record.settlement_residual_microcurrency, 0)
        self.assertEqual(
            record.buyer_payment_microcurrency,
            record.seller_credit_microcurrency + record.network_charge_microcurrency,
        )
        # 9.3 received kWh, not the 10 kWh proposal or 9.5 kWh sent amount.
        self.assertEqual(record.seller_credit_microcurrency, 1_302_000)
        self.assertEqual(record.network_charge_microcurrency, 93_000)

    def test_batch_balance_and_loss_identity(self) -> None:
        record = settle_delivered_trade(
            self.delivery(), unit_energy_price="0.14", network_charge_per_kwh="0.01"
        )
        summary = settle_batch([record, record])
        self.assertEqual(summary.sent_mwh, summary.received_mwh + summary.loss_mwh)
        self.assertEqual(summary.settlement_residual_microcurrency, 0)

    def test_received_above_sent_is_rejected(self) -> None:
        sent = MeterObservation(
            "objective3.meter.v1", "S", "T", "MG1", MeterSide.SELLER_SENT,
            "2026-01-01T00:00:00Z", 1_000_000, "measured"
        )
        received = MeterObservation(
            "objective3.meter.v1", "R", "T", "MG2", MeterSide.BUYER_RECEIVED,
            "2026-01-01T00:00:00Z", 1_000_001, "measured"
        )
        with self.assertRaises(ValueError):
            reconcile_meter_observations(
                sent,
                received,
                seller_id="MG1",
                buyer_id="MG2",
                proposed_kwh=1.1,
                network_approved_kwh=1.0,
            )

    def test_iot_sent_and_received_messages_adapt_to_delivery_records(self) -> None:
        sent_message = SmartMeterEmulator("MG1").observe_trade_energy(
            "2026-01-01T00:00:00Z",
            trade_id="T-IOT",
            direction="sent",
            interval_energy_mwh=1_000_000,
        )
        received_message = SmartMeterEmulator("MG5").observe_trade_energy(
            "2026-01-01T00:00:00Z",
            trade_id="T-IOT",
            direction="received",
            interval_energy_mwh=980_000,
        )
        sent = MeterObservation.from_iot_message(
            sent_message, participant_id="MG1", source_kind="simulated"
        )
        received = MeterObservation.from_iot_message(
            received_message, participant_id="MG5", source_kind="simulated"
        )
        delivery = reconcile_meter_observations(
            sent,
            received,
            seller_id="MG1",
            buyer_id="MG5",
            proposed_kwh=1.0,
            network_approved_kwh=1.0,
            network_predicted_loss_kwh=0.02,
        )
        self.assertEqual(delivery.loss_mwh, 20_000)
        self.assertEqual(delivery.source_kind, "simulated")


if __name__ == "__main__":
    unittest.main()
