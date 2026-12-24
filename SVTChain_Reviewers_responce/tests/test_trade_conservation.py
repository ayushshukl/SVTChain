from __future__ import annotations

import unittest

from objective3.market import (
    BuyerBid,
    SellerOffer,
    form_market_roles,
    match_trades,
)


class TradeConservationTests(unittest.TestCase):
    def test_multi_microgrid_roles_and_matching_conserve_energy(self) -> None:
        roles = form_market_roles(
            [
                {"mg_id": "MG1", "pv_kw": 40, "ev_charge_kw": 8, "bus_id": "MG1"},
                {"mg_id": "MG2", "pv_kw": 20, "ev_charge_kw": 4, "bus_id": "MG2"},
                {
                    "mg_id": "MG3",
                    "pv_kw": 0,
                    "ev_charge_kw": 28,
                    "urgency": 0.9,
                    "historical_requested_kwh": 10,
                    "historical_received_kwh": 5,
                    "forecast_requirement_kwh": 8,
                },
                {
                    "mg_id": "MG4",
                    "pv_kw": 0,
                    "ev_charge_kw": 24,
                    "urgency": 0.2,
                    "historical_requested_kwh": 10,
                    "historical_received_kwh": 10,
                    "forecast_requirement_kwh": 3,
                },
                {"mg_id": "MG5", "pv_kw": 5, "ev_charge_kw": 5},
            ],
            interval_hours=0.25,
        )
        sellers = [
            SellerOffer(role.microgrid_id, role.quantity_kwh, minimum_price=0.06, bus_id=role.bus_id)
            for role in roles
            if role.role.value == "seller"
        ]
        buyers = [
            BuyerBid(
                role.microgrid_id,
                role.quantity_kwh,
                maximum_price=0.18,
                urgency=role.urgency,
                historical_service_ratio=role.historical_service_ratio,
                forecast_requirement_kwh=role.forecast_requirement_kwh,
                bus_id=role.bus_id,
            )
            for role in roles
            if role.role.value == "buyer"
        ]
        trades = match_trades(sellers, buyers, grid_import_tariff=0.18)

        traded = sum(trade.proposed_kwh for trade in trades)
        self.assertAlmostEqual(traded, min(sum(x.quantity_kwh for x in sellers), sum(x.quantity_kwh for x in buyers)))
        for seller in sellers:
            self.assertLessEqual(
                sum(t.proposed_kwh for t in trades if t.seller_id == seller.seller_id),
                seller.quantity_kwh + 1e-10,
            )
        for buyer in buyers:
            self.assertLessEqual(
                sum(t.proposed_kwh for t in trades if t.buyer_id == buyer.buyer_id),
                buyer.quantity_kwh + 1e-10,
            )
        self.assertTrue(all(trade.seller_id != trade.buyer_id for trade in trades))

    def test_under_served_urgent_buyer_gets_higher_constrained_allocation(self) -> None:
        sellers = [SellerOffer("MG1", 5.0, minimum_price=0.06)]
        buyers = [
            BuyerBid("MG2", 5.0, urgency=1.0, historical_service_ratio=0.2, forecast_requirement_kwh=5),
            BuyerBid("MG3", 5.0, urgency=0.0, historical_service_ratio=1.0, forecast_requirement_kwh=0),
        ]
        trades = match_trades(sellers, buyers, grid_import_tariff=0.18)
        received = {
            buyer.buyer_id: sum(t.proposed_kwh for t in trades if t.buyer_id == buyer.buyer_id)
            for buyer in buyers
        }
        self.assertGreater(received["MG2"], received["MG3"])


if __name__ == "__main__":
    unittest.main()
