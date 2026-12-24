from dataclasses import replace
import unittest

from _bootstrap import ROOT  # noqa: F401
from objective3.blockchain.replay import AuditTrail, verify_audit_trail


class AuditReplayTest(unittest.TestCase):
    def trail(self):
        trail = AuditTrail()
        timestamp = "2020-01-01T00:00:00Z"
        trail.append("forecast", timestamp, {"pv_forecast_mw": [1000], "ev_forecast_mw": [500]})
        trail.append("schedule", timestamp, {"charge_power_mw": 500})
        trail.append("network", timestamp, {"approved_energy_mwh": 125})
        trail.append("delivery", timestamp, {"sent_energy_mwh": 125, "received_energy_mwh": 123})
        trail.append(
            "settlement",
            timestamp,
            {"loss_mwh": 2, "delivered_energy_mwh": 123, "settlement_micro_currency": 61},
        )
        return trail

    def test_complete_chain_and_merkle_replay_verify(self):
        trail = self.trail()
        root = trail.merkle_tree().root_hex
        result = trail.verify(expected_merkle_root=root)
        self.assertTrue(result.valid, result.errors)
        self.assertEqual(result.event_count, 5)
        self.assertEqual(result.merkle_root, root)

    def test_payload_tampering_is_detected(self):
        trail = self.trail()
        events = list(trail.events)
        events[3] = replace(events[3], payload={"sent_energy_mwh": 999})
        result = verify_audit_trail(events)
        self.assertFalse(result.valid)
        self.assertTrue(any("commitment mismatch" in error for error in result.errors))

    def test_chain_link_tampering_is_detected(self):
        events = list(self.trail().events)
        events[2] = replace(events[2], previous_sha256="0" * 64)
        result = verify_audit_trail(events)
        self.assertFalse(result.valid)
        self.assertTrue(any("previous commitment mismatch" in error for error in result.errors))


if __name__ == "__main__":
    unittest.main()
