from __future__ import annotations

import copy
import unittest

from objective3.network import ReferenceRadialNetwork, load_network_config, screen_trades


class CurrentLimitTests(unittest.TestCase):
    @staticmethod
    def low_current_network() -> ReferenceRadialNetwork:
        config = copy.deepcopy(load_network_config())
        config["network_id"] = "SYNTHETIC_LOW_CURRENT_TEST_FEEDER"
        config["limits"]["imax_a"] = 5.0
        for branch in config["branches"]:
            branch["imax_a"] = 5.0
        return ReferenceRadialNetwork(config)

    def test_branch_specific_current_violation_is_reported(self) -> None:
        network = self.low_current_network()
        result = network.evaluate({"MG1": 200.0, "MG5": -200.0}, {"MG5": -65.736})
        self.assertTrue(result.current_violations(network.limits, network.branch_limits_a))

    def test_screening_backoff_satisfies_current_rating(self) -> None:
        network = self.low_current_network()
        screened = screen_trades(
            network,
            [{"trade_id": "T1", "seller_id": "MG1", "buyer_id": "MG5", "proposed_kwh": 50}],
            interval_hours=0.25,
        )
        self.assertGreater(screened.pre_current_violations, 0)
        self.assertEqual(screened.post_current_violations, 0)
        self.assertLessEqual(screened.post_max_current_a, 5.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
