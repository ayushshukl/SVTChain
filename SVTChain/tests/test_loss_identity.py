from __future__ import annotations

import unittest

from objective3.network import (
    ReferenceRadialNetwork,
    allocate_i2r_losses,
    compute_i2r_loss_energy,
    reconcile_trade_losses,
    screen_trades,
)


class LossIdentityTests(unittest.TestCase):
    def test_branch_i2r_losses_are_positive_and_power_balance_closes(self) -> None:
        network = ReferenceRadialNetwork()
        result = network.evaluate({"MG5": -500.0}, {"MG5": -164.3})
        self.assertGreater(compute_i2r_loss_energy(result, 0.25), 0)
        self.assertLessEqual(
            abs(result.active_power_balance_residual_kw()) * 0.25,
            1e-6,
        )

    def test_every_screened_trade_obeys_sent_received_loss_identity(self) -> None:
        network = ReferenceRadialNetwork()
        screened = screen_trades(
            network,
            [
                {"trade_id": "T1", "seller_id": "MG1", "buyer_id": "MG5", "proposed_kwh": 50},
                {"trade_id": "T2", "seller_id": "MG2", "buyer_id": "MG4", "proposed_kwh": 25},
            ],
            interval_hours=0.25,
        )
        for trade in screened.approved_trades:
            self.assertAlmostEqual(trade.approved_sent_kwh, trade.received_kwh + trade.loss_kwh, places=10)
        self.assertAlmostEqual(
            sum(t.approved_sent_kwh for t in screened.approved_trades),
            sum(t.received_kwh + t.loss_kwh for t in screened.approved_trades),
            places=10,
        )

    def test_loss_allocation_is_deterministic_and_conservative(self) -> None:
        allocation = allocate_i2r_losses({"T2": 2.0, "T1": 1.0}, 0.3)
        self.assertAlmostEqual(sum(allocation.values()), 0.3)
        rows = reconcile_trade_losses(
            [
                {"trade_id": "T1", "proposed_kwh": 1.0, "approved_sent_kwh": 1.0},
                {"trade_id": "T2", "proposed_kwh": 2.0, "approved_sent_kwh": 2.0},
            ],
            0.3,
        )
        self.assertTrue(all(abs(row.identity_residual_kwh) < 1e-12 for row in rows))


if __name__ == "__main__":
    unittest.main()
