from __future__ import annotations

import unittest

from objective3.network import ReferenceRadialNetwork, monotone_backoff, screen_trades


class MonotoneBackoffTests(unittest.TestCase):
    def test_bisection_returns_tested_feasible_lower_bound(self) -> None:
        result = monotone_backoff(lambda factor: factor, lambda value: value <= 0.375)
        self.assertTrue(result.feasible)
        self.assertLessEqual(result.factor, 0.375)
        self.assertGreater(result.factor, 0.374)
        self.assertIn(result.factor, result.factors_checked)

    def test_common_factor_preserves_trade_proportions(self) -> None:
        network = ReferenceRadialNetwork()
        screened = screen_trades(
            network,
            [
                {"trade_id": "T1", "seller_id": "MG1", "buyer_id": "MG5", "proposed_kwh": 600},
                {"trade_id": "T2", "seller_id": "MG2", "buyer_id": "MG4", "proposed_kwh": 300},
            ],
            interval_hours=0.25,
        )
        self.assertLess(screened.backoff_factor, 1.0)
        first, second = screened.approved_trades
        self.assertAlmostEqual(first.approved_sent_kwh / second.approved_sent_kwh, 2.0, places=10)
        self.assertAlmostEqual(first.approved_sent_kwh, first.proposed_kwh * screened.backoff_factor)
        self.assertAlmostEqual(second.approved_sent_kwh, second.proposed_kwh * screened.backoff_factor)

    def test_infeasible_base_is_not_mislabelled_as_approved(self) -> None:
        network = ReferenceRadialNetwork()
        screened = screen_trades(
            network,
            [{"trade_id": "T1", "seller_id": "MG1", "buyer_id": "MG2", "proposed_kwh": 1}],
            interval_hours=0.25,
            base_active_kw={"MG5": -3000},
        )
        self.assertFalse(screened.base_network_feasible)
        self.assertFalse(screened.feasible)
        self.assertEqual(screened.backoff_factor, 0.0)
        self.assertEqual(screened.approved_trades[0].approved_sent_kwh, 0.0)


if __name__ == "__main__":
    unittest.main()
