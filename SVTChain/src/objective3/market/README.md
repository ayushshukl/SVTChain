# Multi-microgrid market design

The market is interval-local and contains explicit `MG1` through `MG5` buyer,
seller, or balanced roles. A role is derived from scheduled EV/native demand and
currently available PV:

`net surplus = (PV - scheduled EV - native load) * interval hours`.

A positive value becomes a seller offer, capped by the microgrid export limit;
a negative value becomes a buyer bid, capped by its import limit. A participant
cannot buy and sell in the same interval. The five ACN folders provide measured
behaviour pools for scenarios and are not represented as synchronised physical
microgrids.

When supply is constrained, buyer priority is a convex weighted score:

- current deficit: 0.30;
- departure urgency: 0.30;
- historical under-service (`1 - service ratio`): 0.25;
- causally forecast near-term requirement: 0.15.

Current deficit and forecast requirement are normalised by their interval
maximums. Inputs are restricted to current state and causal forecasts; the
market module never reads future actual sessions. Capped weighted water filling
allocates available energy. It redistributes energy after a small bid is filled,
so supply is neither lost nor created. The weights are configurable and the
fairness mechanism can be ablated by assigning equal priorities.

Allocated buyers are matched deterministically in descending priority order
against sellers ordered by ask price and identifier. Every seller allocation is
bounded by its offer, every buyer allocation is bounded by its bid, self-trades
are prohibited, and aggregate seller energy equals aggregate buyer energy.
Unmatched deficit remains grid demand; unmatched surplus remains export or
curtailment. Neither is silently relabelled as a P2P trade.

The bounded bilateral price lies between the seller's feed-in/ask alternative
and the buyer's grid/bid alternative. The base policy divides that economic
surplus according to `seller_share`. `P2PPricePolicy.from_mapping` also supports
the configured `p2p_discount_fraction` rule, clamped to both parties' bounds.
The network-use charge is separate from the energy price, allowing delivered-
energy settlement to show seller credit, network charge, and buyer payment.
