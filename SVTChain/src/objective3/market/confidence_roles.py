from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfidenceRole:
    microgrid_id: str
    buy_probability: float
    sell_probability: float
    conservative_sell_kwh: float
    conservative_buy_kwh: float
    uncertainty_width_kwh: float
    role_confidence: float


def confidence_roles_from_scenarios(
    pv_kw: np.ndarray,
    ev_kw: np.ndarray,
    probabilities: np.ndarray,
    *,
    microgrids: list[str],
    slot_minutes: int,
    planned_charge_kwh: dict[str, float] | None = None,
    seller_quantile: float = 0.10,
    buyer_quantile: float = 0.90,
    lookahead_steps: int | None = None,
) -> dict[str, ConfidenceRole]:
    """Derive buyer/seller confidence from first-stage net-energy scenarios."""

    pv = np.asarray(pv_kw, dtype=float)
    ev = np.asarray(ev_kw, dtype=float)
    probs = np.asarray(probabilities, dtype=float)
    if pv.shape != ev.shape or pv.ndim != 3:
        raise ValueError("scenario arrays must have shape (scenario, microgrid, horizon)")
    if pv.shape[1] != len(microgrids) or probs.shape != (pv.shape[0],):
        raise ValueError("scenario dimensions do not match microgrids/probabilities")
    if not np.isclose(probs.sum(), 1.0, atol=1e-12):
        raise ValueError("scenario probabilities must sum to one")
    if not 0.0 <= seller_quantile <= buyer_quantile <= 1.0:
        raise ValueError("role quantiles are invalid")
    dt = float(slot_minutes) / 60.0
    planned = planned_charge_kwh or {}
    horizon = pv.shape[2]
    lookahead = horizon if lookahead_steps is None else int(lookahead_steps)
    if lookahead <= 0:
        raise ValueError("lookahead_steps must be positive")
    lookahead = min(lookahead, horizon)
    roles: dict[str, ConfidenceRole] = {}
    for m, microgrid in enumerate(microgrids):
        # Current PV is measured and identical across scenarios after alignment.
        # Confidence must therefore reflect the near-term *joint* PV-EV margin,
        # not only the deterministic current slot.  The first-stage charging
        # action is subtracted once; strict-future EV proxy energy is then
        # accumulated across the causal look-ahead window.
        net = (
            pv[:, m, :lookahead].sum(axis=1) * dt
            - float(planned.get(microgrid, 0.0))
            - ev[:, m, :lookahead].sum(axis=1) * dt
        )
        sell_probability = float(probs[net > 1e-12].sum())
        buy_probability = float(probs[net < -1e-12].sum())
        positive = np.clip(net, 0.0, None)
        deficit = np.clip(-net, 0.0, None)
        conservative_sell = float(np.quantile(positive, seller_quantile))
        conservative_buy = float(np.quantile(deficit, buyer_quantile))
        roles[microgrid] = ConfidenceRole(
            microgrid_id=microgrid,
            buy_probability=buy_probability,
            sell_probability=sell_probability,
            conservative_sell_kwh=conservative_sell,
            conservative_buy_kwh=conservative_buy,
            uncertainty_width_kwh=float(np.quantile(net, 0.9) - np.quantile(net, 0.1)),
            role_confidence=max(buy_probability, sell_probability),
        )
    return roles
