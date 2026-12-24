from __future__ import annotations

import unittest

from objective3.network import ReferenceRadialNetwork, screen_trades


class VoltageLimitTests(unittest.TestCase):
    def test_normal_reference_load_is_within_voltage_limits(self) -> None:
        network = ReferenceRadialNetwork()
        result = network.evaluate({"MG5": -500.0}, {"MG5": -164.3})
        self.assertTrue(result.converged)
        self.assertGreaterEqual(result.min_voltage_pu, network.limits.vmin_pu)
        self.assertLessEqual(result.max_voltage_pu, network.limits.vmax_pu)
        self.assertEqual(result.voltage_violations(network.limits), ())

    def test_screening_removes_post_screen_voltage_violations(self) -> None:
        network = ReferenceRadialNetwork()
        screened = screen_trades(
            network,
            [{"trade_id": "T1", "seller_id": "MG1", "buyer_id": "MG5", "proposed_kwh": 1000}],
            interval_hours=0.25,
        )
        self.assertGreater(screened.pre_voltage_violations, 0)
        self.assertEqual(screened.post_voltage_violations, 0)
        self.assertGreaterEqual(screened.post_min_voltage_pu, network.limits.vmin_pu)
        self.assertLess(screened.backoff_factor, 1.0)


if __name__ == "__main__":
    unittest.main()
