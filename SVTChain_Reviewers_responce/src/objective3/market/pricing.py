"""Auditable P2P pricing bounded by grid and export alternatives."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from math import isfinite
from typing import Any, Mapping


def bounded_p2p_price(
    feed_in_tariff: float,
    grid_import_tariff: float,
    *,
    seller_share: float = 0.5,
    seller_min_price: float | None = None,
    buyer_max_price: float | None = None,
) -> float:
    """Return a negotiated unit price within both parties' outside options.

    ``seller_share`` assigns a fraction of the grid-versus-export surplus to
    the seller.  A trade is rejected with ``ValueError`` when bid/ask bounds do
    not overlap.
    """

    values = (feed_in_tariff, grid_import_tariff, seller_share)
    if any(not isfinite(float(value)) for value in values):
        raise ValueError("tariffs and seller_share must be finite")
    if feed_in_tariff < 0 or grid_import_tariff < 0:
        raise ValueError("tariffs cannot be negative")
    if not 0 <= seller_share <= 1:
        raise ValueError("seller_share must lie in [0, 1]")
    floor = feed_in_tariff if seller_min_price is None else max(feed_in_tariff, seller_min_price)
    ceiling = grid_import_tariff if buyer_max_price is None else min(grid_import_tariff, buyer_max_price)
    if floor > ceiling:
        raise ValueError("seller and buyer price bounds do not overlap")
    return float(floor + seller_share * (ceiling - floor))


@dataclass(frozen=True)
class P2PPricePolicy:
    """Uniform interval pricing policy.

    ``network_charge_per_kwh`` is kept separate from the energy price so the
    settlement ledger can show seller credit and network remuneration exactly.
    """

    feed_in_tariff: float = 0.06
    seller_share: float = 0.5
    network_charge_per_kwh: float = 0.01
    grid_discount_fraction: float | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "P2PPricePolicy":
        """Construct a policy from the checked-in market config aliases."""

        return cls(
            feed_in_tariff=float(
                value.get("feed_in_tariff", value.get("feed_in_tariff_usd_per_kwh", 0.06))
            ),
            seller_share=float(value.get("seller_share", 0.5)),
            network_charge_per_kwh=float(
                value.get("network_charge_per_kwh", value.get("network_charge_usd_per_kwh", 0.01))
            ),
            grid_discount_fraction=(
                None
                if value.get("p2p_discount_fraction") is None
                else float(value["p2p_discount_fraction"])
            ),
        )

    def clear_price(
        self,
        grid_import_tariff: float,
        *,
        seller_min_price: float | None = None,
        buyer_max_price: float | None = None,
    ) -> float:
        if self.grid_discount_fraction is not None:
            discount = self.grid_discount_fraction
            if not 0 <= discount <= 1 or not isfinite(discount):
                raise ValueError("grid_discount_fraction must lie in [0, 1]")
            floor = self.feed_in_tariff if seller_min_price is None else max(
                self.feed_in_tariff, seller_min_price
            )
            ceiling = grid_import_tariff if buyer_max_price is None else min(
                grid_import_tariff, buyer_max_price
            )
            if floor > ceiling:
                raise ValueError("seller and buyer price bounds do not overlap")
            return float(min(ceiling, max(floor, grid_import_tariff * discount)))
        return bounded_p2p_price(
            self.feed_in_tariff,
            grid_import_tariff,
            seller_share=self.seller_share,
            seller_min_price=seller_min_price,
            buyer_max_price=buyer_max_price,
        )


def time_of_use_grid_price(timestamp: datetime) -> Decimal:
    """Reference tariff assumption in currency/kWh, not a measured tariff."""

    hour = timestamp.hour
    if 16 <= hour < 21:
        return Decimal("0.28")
    if 8 <= hour < 16:
        return Decimal("0.18")
    return Decimal("0.12")


@dataclass(frozen=True)
class RiskAwarePricePolicy:
    """Bounded uncertainty premium layered on the accepted P2P policy."""

    base_policy: P2PPricePolicy
    uncertainty_premium_rate: float = 0.002
    maximum_premium_per_kwh: float = 0.03

    @classmethod
    def from_mapping(
        cls,
        market: Mapping[str, Any],
        risk: Mapping[str, Any],
    ) -> "RiskAwarePricePolicy":
        return cls(
            base_policy=P2PPricePolicy.from_mapping(market),
            uncertainty_premium_rate=float(
                risk.get("uncertainty_premium_rate", 0.002)
            ),
            maximum_premium_per_kwh=float(
                risk.get("maximum_uncertainty_premium_usd_per_kwh", 0.03)
            ),
        )

    def clear_price(
        self,
        grid_import_tariff: float,
        *,
        seller_uncertainty_width_kwh: float = 0.0,
        buyer_uncertainty_width_kwh: float = 0.0,
        seller_min_price: float | None = None,
        buyer_max_price: float | None = None,
    ) -> float:
        values = (
            grid_import_tariff,
            seller_uncertainty_width_kwh,
            buyer_uncertainty_width_kwh,
            self.uncertainty_premium_rate,
            self.maximum_premium_per_kwh,
        )
        if any(not isfinite(float(value)) for value in values):
            raise ValueError("risk-aware pricing inputs must be finite")
        if seller_uncertainty_width_kwh < 0 or buyer_uncertainty_width_kwh < 0:
            raise ValueError("forecast uncertainty widths cannot be negative")
        if self.uncertainty_premium_rate < 0 or self.maximum_premium_per_kwh < 0:
            raise ValueError("risk-price parameters cannot be negative")
        base = self.base_policy.clear_price(
            grid_import_tariff,
            seller_min_price=seller_min_price,
            buyer_max_price=buyer_max_price,
        )
        premium = min(
            self.maximum_premium_per_kwh,
            self.uncertainty_premium_rate
            * (seller_uncertainty_width_kwh + buyer_uncertainty_width_kwh),
        )
        floor = max(
            self.base_policy.feed_in_tariff,
            self.base_policy.feed_in_tariff
            if seller_min_price is None
            else float(seller_min_price),
        )
        ceiling = min(
            float(grid_import_tariff),
            float(grid_import_tariff)
            if buyer_max_price is None
            else float(buyer_max_price),
        )
        if floor > ceiling:
            raise ValueError("seller and buyer price bounds do not overlap")
        return float(min(ceiling, max(floor, base + premium)))
