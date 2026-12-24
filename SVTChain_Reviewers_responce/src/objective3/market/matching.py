"""Deterministic, fairness-aware multi-microgrid trade matching."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Any, Callable, Iterable, Mapping

from .fairness import FairnessWeights, buyer_priority_scores, fair_allocate
from .pricing import P2PPricePolicy
from .roles import MarketRole, RoleAssignment


@dataclass(frozen=True)
class SellerOffer:
    seller_id: str
    quantity_kwh: float
    minimum_price: float = 0.0
    bus_id: str | None = None


@dataclass(frozen=True)
class BuyerBid:
    buyer_id: str
    quantity_kwh: float
    maximum_price: float = float("inf")
    urgency: float = 0.0
    historical_service_ratio: float = 1.0
    forecast_requirement_kwh: float = 0.0
    bus_id: str | None = None


@dataclass(frozen=True)
class TradeProposal:
    trade_id: str
    seller_id: str
    buyer_id: str
    proposed_kwh: float
    unit_energy_price: float
    seller_bus: str
    buyer_bus: str
    buyer_priority: float

    @property
    def scheduled_kwh(self) -> float:
        """Compatibility alias used by network/settlement code."""

        return self.proposed_kwh


def _validate_offer(offer: SellerOffer) -> None:
    if not offer.seller_id or offer.quantity_kwh < 0 or not isfinite(offer.quantity_kwh):
        raise ValueError("invalid seller offer")
    if offer.minimum_price < 0 or not isfinite(offer.minimum_price):
        raise ValueError("minimum_price must be finite and non-negative")


def _validate_bid(bid: BuyerBid) -> None:
    if not bid.buyer_id or bid.quantity_kwh < 0 or not isfinite(bid.quantity_kwh):
        raise ValueError("invalid buyer bid")
    if bid.maximum_price < 0 or (not isfinite(bid.maximum_price) and bid.maximum_price != float("inf")):
        raise ValueError("maximum_price must be non-negative")
    if not 0 <= bid.urgency <= 1 or not 0 <= bid.historical_service_ratio <= 1:
        raise ValueError("urgency/service ratio must lie in [0, 1]")


def offers_and_bids_from_roles(
    roles: Iterable[RoleAssignment],
) -> tuple[list[SellerOffer], list[BuyerBid]]:
    sellers: list[SellerOffer] = []
    buyers: list[BuyerBid] = []
    for role in roles:
        if role.role == MarketRole.SELLER:
            sellers.append(SellerOffer(role.microgrid_id, role.quantity_kwh, bus_id=role.bus_id))
        elif role.role == MarketRole.BUYER:
            buyers.append(
                BuyerBid(
                    role.microgrid_id,
                    role.quantity_kwh,
                    urgency=role.urgency,
                    historical_service_ratio=role.historical_service_ratio,
                    forecast_requirement_kwh=role.forecast_requirement_kwh,
                    bus_id=role.bus_id,
                )
            )
    return sellers, buyers


def _offer_from_mapping(raw: SellerOffer | Mapping[str, Any]) -> SellerOffer:
    if isinstance(raw, SellerOffer):
        return raw
    seller_id = raw.get("seller_id", raw.get("microgrid_id", raw.get("mg_id")))
    if seller_id is None:
        raise ValueError("seller requires seller_id")
    return SellerOffer(
        str(seller_id),
        float(raw.get("quantity_kwh", raw.get("offer_kwh", raw.get("surplus_kwh", 0.0)))),
        float(raw.get("minimum_price", raw.get("ask_price", 0.0))),
        str(raw.get("bus_id", seller_id)),
    )


def _bid_from_mapping(raw: BuyerBid | Mapping[str, Any]) -> BuyerBid:
    if isinstance(raw, BuyerBid):
        return raw
    buyer_id = raw.get("buyer_id", raw.get("microgrid_id", raw.get("mg_id")))
    if buyer_id is None:
        raise ValueError("buyer requires buyer_id")
    return BuyerBid(
        str(buyer_id),
        float(raw.get("quantity_kwh", raw.get("bid_kwh", raw.get("deficit_kwh", 0.0)))),
        float(raw.get("maximum_price", raw.get("bid_price", float("inf")))),
        float(raw.get("urgency", raw.get("urgency_score", 0.0))),
        float(raw.get("historical_service_ratio", raw.get("service_ratio", 1.0))),
        float(raw.get("forecast_requirement_kwh", raw.get("forecasted_requirement_kwh", 0.0))),
        str(raw.get("bus_id", buyer_id)),
    )


def match_trades(
    sellers: Iterable[SellerOffer | Mapping[str, Any]],
    buyers: Iterable[BuyerBid | Mapping[str, Any]],
    *,
    grid_import_tariff: float,
    price_policy: P2PPricePolicy = P2PPricePolicy(),
    fairness_weights: FairnessWeights = FairnessWeights(),
    pricing_function: Callable[[SellerOffer, BuyerBid], float] | None = None,
    tolerance_kwh: float = 1e-9,
) -> list[TradeProposal]:
    """Clear offers against fairness-capped buyer allocations.

    Supply is first divided with weighted water filling.  Lowest-ask sellers
    then satisfy the allocated buyers in descending priority order.  The same
    microgrid may not trade with itself.  Unmatched energy remains for the grid
    or curtailment and is not silently manufactured.
    """

    offers = [_offer_from_mapping(item) for item in sellers]
    bids = [_bid_from_mapping(item) for item in buyers]
    for offer in offers:
        _validate_offer(offer)
    for bid in bids:
        _validate_bid(bid)
    if len({offer.seller_id for offer in offers}) != len(offers):
        raise ValueError("seller IDs must be unique per interval")
    if len({bid.buyer_id for bid in bids}) != len(bids):
        raise ValueError("buyer IDs must be unique per interval")
    simultaneous = {offer.seller_id for offer in offers} & {bid.buyer_id for bid in bids}
    if simultaneous:
        raise ValueError(
            f"a microgrid cannot be both buyer and seller in one interval: {sorted(simultaneous)}"
        )

    priorities = buyer_priority_scores(bids, fairness_weights)
    available = sum(offer.quantity_kwh for offer in offers)
    allocated = fair_allocate(
        available,
        {bid.buyer_id: bid.quantity_kwh for bid in bids},
        priorities,
    )
    remaining_offer = {offer.seller_id: offer.quantity_kwh for offer in offers}
    remaining_bid = dict(allocated)
    offers_by_id = {offer.seller_id: offer for offer in offers}
    bids_by_id = {bid.buyer_id: bid for bid in bids}
    seller_order = sorted(offers, key=lambda item: (item.minimum_price, item.seller_id))
    buyer_order = sorted(bids, key=lambda item: (-priorities[item.buyer_id], item.buyer_id))

    proposals: list[TradeProposal] = []
    sequence = 0
    for buyer in buyer_order:
        for seller in seller_order:
            if seller.seller_id == buyer.buyer_id:
                continue
            amount = min(remaining_bid[buyer.buyer_id], remaining_offer[seller.seller_id])
            if amount <= tolerance_kwh:
                continue
            try:
                price = (
                    pricing_function(seller, buyer)
                    if pricing_function is not None
                    else price_policy.clear_price(
                        grid_import_tariff,
                        seller_min_price=seller.minimum_price,
                        buyer_max_price=buyer.maximum_price,
                    )
                )
            except ValueError:
                continue
            sequence += 1
            proposals.append(
                TradeProposal(
                    trade_id=f"T{sequence:06d}",
                    seller_id=seller.seller_id,
                    buyer_id=buyer.buyer_id,
                    proposed_kwh=float(amount),
                    unit_energy_price=float(price),
                    seller_bus=seller.bus_id or seller.seller_id,
                    buyer_bus=buyer.bus_id or buyer.buyer_id,
                    buyer_priority=priorities[buyer.buyer_id],
                )
            )
            remaining_bid[buyer.buyer_id] -= amount
            remaining_offer[seller.seller_id] -= amount
            if remaining_bid[buyer.buyer_id] <= tolerance_kwh:
                break

    sent = sum(proposal.proposed_kwh for proposal in proposals)
    by_seller = {
        seller_id: sum(p.proposed_kwh for p in proposals if p.seller_id == seller_id)
        for seller_id in offers_by_id
    }
    by_buyer = {
        buyer_id: sum(p.proposed_kwh for p in proposals if p.buyer_id == buyer_id)
        for buyer_id in bids_by_id
    }
    if sent > available + tolerance_kwh:
        raise RuntimeError("market clearing created energy")
    if any(by_seller[key] > offers_by_id[key].quantity_kwh + tolerance_kwh for key in by_seller):
        raise RuntimeError("seller offer exceeded")
    if any(by_buyer[key] > bids_by_id[key].quantity_kwh + tolerance_kwh for key in by_buyer):
        raise RuntimeError("buyer demand exceeded")
    if not isclose(sent, sum(by_buyer.values()), abs_tol=tolerance_kwh):
        raise RuntimeError("trade conservation failure")
    return proposals
