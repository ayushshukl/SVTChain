"""Integer-unit accounting settled exclusively on received meter energy."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Iterable, Mapping

from .delivered_energy import DeliveredEnergyRecord


MICRO_PER_CURRENCY = Decimal(1_000_000)


def _price_micro_per_kwh(price: float | Decimal | str) -> int:
    value = Decimal(str(price))
    if not value.is_finite() or value < 0:
        raise ValueError("price must be finite and non-negative")
    return int((value * MICRO_PER_CURRENCY).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _charge_micro(energy_mwh: int, price_micro_per_kwh: int) -> int:
    return int(
        (Decimal(energy_mwh) * Decimal(price_micro_per_kwh) / Decimal(1_000_000)).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )


@dataclass(frozen=True)
class SettlementRecord:
    schema_version: str
    trade_id: str
    seller_id: str
    buyer_id: str
    proposed_mwh: int
    network_approved_mwh: int
    sent_mwh: int
    received_mwh: int
    loss_mwh: int
    energy_price_microcurrency_per_kwh: int
    network_charge_microcurrency_per_kwh: int
    buyer_payment_microcurrency: int
    seller_credit_microcurrency: int
    network_charge_microcurrency: int
    buyer_savings_microcurrency: int | None
    seller_premium_microcurrency: int | None

    @property
    def scheduled_kwh(self) -> float:
        return self.proposed_mwh / 1_000_000.0

    @property
    def network_approved_kwh(self) -> float:
        return self.network_approved_mwh / 1_000_000.0

    @property
    def sent_kwh(self) -> float:
        return self.sent_mwh / 1_000_000.0

    @property
    def received_kwh(self) -> float:
        return self.received_mwh / 1_000_000.0

    @property
    def loss_kwh(self) -> float:
        return self.loss_mwh / 1_000_000.0

    @property
    def loss_pct(self) -> float:
        return 0.0 if self.sent_mwh == 0 else 100.0 * self.loss_mwh / self.sent_mwh

    @property
    def network_charge(self) -> float:
        return self.network_charge_microcurrency / 1_000_000.0

    @property
    def buyer_payment(self) -> float:
        return self.buyer_payment_microcurrency / 1_000_000.0

    @property
    def seller_credit(self) -> float:
        return self.seller_credit_microcurrency / 1_000_000.0

    @property
    def settlement_residual_microcurrency(self) -> int:
        return (
            self.buyer_payment_microcurrency
            - self.seller_credit_microcurrency
            - self.network_charge_microcurrency
        )

    @property
    def settlement_residual(self) -> float:
        return self.settlement_residual_microcurrency / 1_000_000.0


def settle_delivered_trade(
    delivery: DeliveredEnergyRecord | Mapping[str, Any],
    *,
    unit_energy_price: float | Decimal | str,
    network_charge_per_kwh: float | Decimal | str = 0,
    grid_import_tariff: float | Decimal | str | None = None,
    feed_in_tariff: float | Decimal | str | None = None,
) -> SettlementRecord:
    """Settle seller, buyer, and network on buyer-metered delivered energy."""

    if isinstance(delivery, Mapping):
        required = {
            "trade_id",
            "seller_id",
            "buyer_id",
            "proposed_mwh",
            "network_approved_mwh",
            "sent_mwh",
            "received_mwh",
            "loss_mwh",
            "sent_meter_id",
            "received_meter_id",
            "sent_timestamp",
            "received_timestamp",
            "source_kind",
        }
        missing = required - set(delivery)
        if missing:
            raise ValueError(
                "delivered-energy mapping lacks canonical meter evidence: "
                + ", ".join(sorted(missing))
            )
        delivery = DeliveredEnergyRecord(
            schema_version=str(delivery.get("schema_version", "objective3.delivered-energy.v1")),
            trade_id=str(delivery["trade_id"]),
            seller_id=str(delivery["seller_id"]),
            buyer_id=str(delivery["buyer_id"]),
            proposed_mwh=int(delivery["proposed_mwh"]),
            network_approved_mwh=int(delivery["network_approved_mwh"]),
            sent_mwh=int(delivery["sent_mwh"]),
            received_mwh=int(delivery["received_mwh"]),
            loss_mwh=int(delivery["loss_mwh"]),
            network_predicted_loss_mwh=(
                None
                if delivery.get("network_predicted_loss_mwh") is None
                else int(delivery["network_predicted_loss_mwh"])
            ),
            sent_meter_id=str(delivery["sent_meter_id"]),
            received_meter_id=str(delivery["received_meter_id"]),
            sent_timestamp=str(delivery["sent_timestamp"]),
            received_timestamp=str(delivery["received_timestamp"]),
            source_kind=str(delivery["source_kind"]),
        )
    if delivery.sent_mwh != delivery.received_mwh + delivery.loss_mwh:
        raise ValueError("delivered-energy mapping violates sent/received/loss identity")

    energy_rate = _price_micro_per_kwh(unit_energy_price)
    network_rate = _price_micro_per_kwh(network_charge_per_kwh)
    seller_credit = _charge_micro(delivery.received_mwh, energy_rate)
    network_charge = _charge_micro(delivery.received_mwh, network_rate)
    buyer_payment = seller_credit + network_charge
    buyer_savings = None
    if grid_import_tariff is not None:
        avoided_grid = _charge_micro(delivery.received_mwh, _price_micro_per_kwh(grid_import_tariff))
        buyer_savings = avoided_grid - buyer_payment
    seller_premium = None
    if feed_in_tariff is not None:
        export_value = _charge_micro(delivery.received_mwh, _price_micro_per_kwh(feed_in_tariff))
        seller_premium = seller_credit - export_value

    record = SettlementRecord(
        schema_version="objective3.settlement.v1",
        trade_id=delivery.trade_id,
        seller_id=delivery.seller_id,
        buyer_id=delivery.buyer_id,
        proposed_mwh=delivery.proposed_mwh,
        network_approved_mwh=delivery.network_approved_mwh,
        sent_mwh=delivery.sent_mwh,
        received_mwh=delivery.received_mwh,
        loss_mwh=delivery.loss_mwh,
        energy_price_microcurrency_per_kwh=energy_rate,
        network_charge_microcurrency_per_kwh=network_rate,
        buyer_payment_microcurrency=buyer_payment,
        seller_credit_microcurrency=seller_credit,
        network_charge_microcurrency=network_charge,
        buyer_savings_microcurrency=buyer_savings,
        seller_premium_microcurrency=seller_premium,
    )
    if record.settlement_residual_microcurrency != 0:
        raise RuntimeError("settlement is not balanced")
    return record


@dataclass(frozen=True)
class SettlementSummary:
    trade_count: int
    proposed_mwh: int
    network_approved_mwh: int
    sent_mwh: int
    received_mwh: int
    loss_mwh: int
    buyer_payment_microcurrency: int
    seller_credit_microcurrency: int
    network_charge_microcurrency: int
    settlement_residual_microcurrency: int


def settle_batch(records: Iterable[SettlementRecord]) -> SettlementSummary:
    rows = list(records)
    summary = SettlementSummary(
        trade_count=len(rows),
        proposed_mwh=sum(row.proposed_mwh for row in rows),
        network_approved_mwh=sum(row.network_approved_mwh for row in rows),
        sent_mwh=sum(row.sent_mwh for row in rows),
        received_mwh=sum(row.received_mwh for row in rows),
        loss_mwh=sum(row.loss_mwh for row in rows),
        buyer_payment_microcurrency=sum(row.buyer_payment_microcurrency for row in rows),
        seller_credit_microcurrency=sum(row.seller_credit_microcurrency for row in rows),
        network_charge_microcurrency=sum(row.network_charge_microcurrency for row in rows),
        settlement_residual_microcurrency=sum(row.settlement_residual_microcurrency for row in rows),
    )
    if summary.sent_mwh != summary.received_mwh + summary.loss_mwh:
        raise ValueError("batch meter loss identity failed")
    if summary.settlement_residual_microcurrency != 0:
        raise ValueError("batch settlement balance failed")
    return summary
