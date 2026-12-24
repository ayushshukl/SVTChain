"""I-squared-R energy loss calculation and trade reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Any, Iterable, Mapping

from .interface import PowerFlowResult


@dataclass(frozen=True)
class LossReconciliation:
    trade_id: str
    scheduled_kwh: float
    sent_kwh: float
    received_kwh: float
    loss_kwh: float
    loss_pct: float

    @property
    def identity_residual_kwh(self) -> float:
        return self.sent_kwh - self.received_kwh - self.loss_kwh


def compute_i2r_loss_energy(result: PowerFlowResult, interval_hours: float) -> float:
    """Convert solved three-phase branch copper losses from kW to kWh."""

    if interval_hours <= 0 or not isfinite(interval_hours):
        raise ValueError("interval_hours must be finite and positive")
    loss = result.total_loss_kw * interval_hours
    if loss < -1e-12 or not isfinite(loss):
        raise ValueError("power-flow loss is invalid")
    return max(0.0, float(loss))


def allocate_i2r_losses(
    sent_by_trade_kwh: Mapping[str, float],
    total_loss_kwh: float,
    *,
    tolerance_kwh: float = 1e-10,
) -> dict[str, float]:
    """Allocate a measured/derived feeder loss in proportion to sent energy."""

    sent = {str(key): float(value) for key, value in sent_by_trade_kwh.items()}
    if any(value < 0 or not isfinite(value) for value in sent.values()):
        raise ValueError("sent energy must be finite and non-negative")
    total_sent = sum(sent.values())
    if total_loss_kwh < 0 or not isfinite(total_loss_kwh):
        raise ValueError("total_loss_kwh must be finite and non-negative")
    if total_loss_kwh > total_sent + tolerance_kwh:
        raise ValueError("loss energy cannot exceed sent energy")
    if total_sent <= tolerance_kwh:
        if total_loss_kwh > tolerance_kwh:
            raise ValueError("cannot allocate nonzero loss to zero sent energy")
        return {key: 0.0 for key in sent}

    ordered = sorted(sent)
    allocated: dict[str, float] = {}
    running = 0.0
    for key in ordered[:-1]:
        value = total_loss_kwh * sent[key] / total_sent
        allocated[key] = value
        running += value
    if ordered:
        allocated[ordered[-1]] = total_loss_kwh - running
    return allocated


def _field(item: Any, *names: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        for name in names:
            if name in item:
                return item[name]
    else:
        for name in names:
            if hasattr(item, name):
                return getattr(item, name)
    return default


def reconcile_trade_losses(
    trades: Iterable[Any],
    total_loss_kwh: float,
    *,
    tolerance_kwh: float = 1e-9,
) -> list[LossReconciliation]:
    """Create per-trade records satisfying ``sent = received + I2R loss``.

    ``approved_sent_kwh`` is preferred, with aliases for direct use on market
    proposals and CSV rows.  Settlement still uses independent meter readings;
    these records are the physical network prediction supplied to metering.
    """

    rows = list(trades)
    sent_by_id: dict[str, float] = {}
    scheduled_by_id: dict[str, float] = {}
    for index, row in enumerate(rows, start=1):
        trade_id = str(_field(row, "trade_id", default=f"T{index:06d}"))
        if trade_id in sent_by_id:
            raise ValueError(f"duplicate trade_id: {trade_id}")
        sent = float(
            _field(
                row,
                "approved_sent_kwh",
                "approved_kwh",
                "sent_kwh",
                "proposed_kwh",
                "scheduled_kwh",
                default=0.0,
            )
        )
        scheduled = float(_field(row, "proposed_kwh", "scheduled_kwh", default=sent))
        if sent < 0 or scheduled < 0 or not isfinite(sent) or not isfinite(scheduled):
            raise ValueError("trade energy must be finite and non-negative")
        if sent > scheduled + tolerance_kwh:
            raise ValueError("network-approved sent energy cannot exceed scheduled energy")
        sent_by_id[trade_id] = sent
        scheduled_by_id[trade_id] = scheduled

    loss_by_id = allocate_i2r_losses(sent_by_id, total_loss_kwh, tolerance_kwh=tolerance_kwh)
    reconciled: list[LossReconciliation] = []
    for trade_id in sent_by_id:
        sent = sent_by_id[trade_id]
        loss = loss_by_id[trade_id]
        received = sent - loss
        if received < -tolerance_kwh:
            raise ValueError("allocated loss exceeds trade sent energy")
        received = max(0.0, received)
        record = LossReconciliation(
            trade_id=trade_id,
            scheduled_kwh=scheduled_by_id[trade_id],
            sent_kwh=sent,
            received_kwh=received,
            loss_kwh=loss,
            loss_pct=0.0 if sent == 0 else 100.0 * loss / sent,
        )
        if not isclose(record.sent_kwh, record.received_kwh + record.loss_kwh, abs_tol=tolerance_kwh):
            raise RuntimeError("loss identity failed")
        reconciled.append(record)
    return reconciled
