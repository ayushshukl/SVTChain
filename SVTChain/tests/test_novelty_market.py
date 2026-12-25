from __future__ import annotations

from types import SimpleNamespace

from objective3.market.mpc_consistent import (
    mpc_consistent_buyer_quantity,
    mpc_consistent_seller_quantity,
)
from objective3.market.pricing import P2PPricePolicy, RiskAwarePricePolicy


def test_mpc_trade_caps_bind_physical_quantity():
    seller = SimpleNamespace(pretrade_surplus_kwh=4.0, planned_sell_kwh=1.5)
    buyer = SimpleNamespace(pretrade_deficit_kwh=3.0, planned_buy_kwh=2.0)
    assert mpc_consistent_seller_quantity(seller) == 1.5
    assert mpc_consistent_buyer_quantity(buyer) == 2.0


def test_risk_price_remains_between_outside_options():
    policy = RiskAwarePricePolicy(P2PPricePolicy(feed_in_tariff=0.06), 0.01, 0.03)
    price = policy.clear_price(
        0.28,
        seller_uncertainty_width_kwh=1.0,
        buyer_uncertainty_width_kwh=1.0,
    )
    assert 0.06 <= price <= 0.28
