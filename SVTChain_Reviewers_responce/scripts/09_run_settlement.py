#!/usr/bin/env python
"""Create separate meter records and settle only received/delivered energy."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from objective3.settlement import (  # noqa: E402
    MeterObservation,
    MeterSide,
    kwh_to_mwh,
    reconcile_meter_observations,
    settle_batch,
    settle_delivered_trade,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Meter and settle network-approved P2P trades")
    parser.add_argument(
        "--input",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate" / "network_validated_trades.csv",
    )
    parser.add_argument(
        "--meter-output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate" / "metered_delivery.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate" / "settlement.csv",
    )
    parser.add_argument("--energy-price", type=float, default=0.12)
    parser.add_argument("--network-charge", type=float, default=0.01)
    parser.add_argument("--grid-price", type=float, default=0.18)
    parser.add_argument("--feed-in-price", type=float, default=0.06)
    return parser


def _read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"network-validated trade input does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "timestamp",
        "scenario_id",
        "case",
        "trade_id",
        "seller_id",
        "buyer_id",
        "proposed_kwh",
        "approved_sent_kwh",
        "received_kwh",
        "loss_kwh",
    }
    if rows:
        missing = required - set(rows[0])
        if missing:
            raise ValueError(f"network input is missing columns: {sorted(missing)}")
    if rows and "network_record_type" in rows[0]:
        rows = [row for row in rows if row.get("network_record_type") == "trade"]
    return rows


def _write(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(
    input_path: Path,
    meter_output_path: Path,
    settlement_output_path: Path,
    *,
    energy_price: float,
    network_charge: float,
    grid_price: float,
    feed_in_price: float,
) -> int:
    rows = _read(input_path)
    meter_rows: list[dict[str, Any]] = []
    settlement_rows: list[dict[str, Any]] = []
    settlement_records = []
    for row in rows:
        source_kind = row.get("meter_source_kind") or "derived"
        sent_kwh = float(row.get("sent_meter_kwh") or row["approved_sent_kwh"])
        received_kwh = float(row.get("received_meter_kwh") or row["received_kwh"])
        timestamp = row["timestamp"]
        sent = MeterObservation(
            schema_version="objective3.meter.v1",
            meter_id=row.get("sent_meter_id") or f"{row['seller_id']}:sent-meter",
            trade_id=row["trade_id"],
            participant_id=row["seller_id"],
            side=MeterSide.SELLER_SENT,
            timestamp=timestamp,
            energy_mwh=kwh_to_mwh(sent_kwh),
            source_kind=source_kind,
        )
        received = MeterObservation(
            schema_version="objective3.meter.v1",
            meter_id=row.get("received_meter_id") or f"{row['buyer_id']}:received-meter",
            trade_id=row["trade_id"],
            participant_id=row["buyer_id"],
            side=MeterSide.BUYER_RECEIVED,
            timestamp=timestamp,
            energy_mwh=kwh_to_mwh(received_kwh),
            source_kind=source_kind,
        )
        delivery = reconcile_meter_observations(
            sent,
            received,
            seller_id=row["seller_id"],
            buyer_id=row["buyer_id"],
            proposed_kwh=float(row["proposed_kwh"]),
            network_approved_kwh=float(row["approved_sent_kwh"]),
            network_predicted_loss_kwh=float(row["loss_kwh"]),
        )
        unit_price = float(row.get("unit_energy_price") or row.get("p2p_trade_price") or energy_price)
        unit_network_charge = float(row.get("network_charge_per_kwh") or network_charge)
        settlement = settle_delivered_trade(
            delivery,
            unit_energy_price=unit_price,
            network_charge_per_kwh=unit_network_charge,
            grid_import_tariff=float(row.get("grid_import_tariff") or grid_price),
            feed_in_tariff=float(row.get("feed_in_tariff") or feed_in_price),
        )
        settlement_records.append(settlement)
        common = {
            "timestamp": timestamp,
            "scenario_id": row["scenario_id"],
            "case": row["case"],
            "trade_id": row["trade_id"],
            "seller_id": row["seller_id"],
            "buyer_id": row["buyer_id"],
        }
        for observation in (sent, received):
            meter_rows.append(
                {
                    **common,
                    "meter_id": observation.meter_id,
                    "participant_id": observation.participant_id,
                    "side": observation.side.value,
                    "energy_mwh": observation.energy_mwh,
                    "energy_kwh": observation.energy_kwh,
                    "unit": observation.unit,
                    "source_kind": observation.source_kind,
                    "quality_flag": observation.quality_flag,
                }
            )
        settlement_rows.append(
            {
                **common,
                "scheduled_kwh": settlement.scheduled_kwh,
                "proposed_kwh": settlement.scheduled_kwh,
                "network_approved_kwh": settlement.network_approved_kwh,
                "sent_kwh": settlement.sent_kwh,
                "received_kwh": settlement.received_kwh,
                "loss_kwh": settlement.loss_kwh,
                "loss_pct": settlement.loss_pct,
                "unit_energy_price": unit_price,
                "network_charge_per_kwh": unit_network_charge,
                "buyer_payment_microcurrency": settlement.buyer_payment_microcurrency,
                "seller_credit_microcurrency": settlement.seller_credit_microcurrency,
                "network_charge_microcurrency": settlement.network_charge_microcurrency,
                "buyer_payment": settlement.buyer_payment,
                "seller_credit": settlement.seller_credit,
                "network_charge": settlement.network_charge,
                "buyer_savings_microcurrency": settlement.buyer_savings_microcurrency,
                "seller_premium_microcurrency": settlement.seller_premium_microcurrency,
                "settlement_residual_microcurrency": settlement.settlement_residual_microcurrency,
                "settlement_residual": settlement.settlement_residual,
                "delivery_source_kind": delivery.source_kind,
            }
        )

    summary = settle_batch(settlement_records)
    _write(
        meter_output_path,
        meter_rows,
        [
            "timestamp",
            "scenario_id",
            "case",
            "trade_id",
            "seller_id",
            "buyer_id",
            "meter_id",
            "participant_id",
            "side",
            "energy_mwh",
            "energy_kwh",
            "unit",
            "source_kind",
            "quality_flag",
        ],
    )
    settlement_columns = list(settlement_rows[0]) if settlement_rows else [
        "timestamp",
        "scenario_id",
        "case",
        "trade_id",
        "seller_id",
        "buyer_id",
        "scheduled_kwh",
        "network_approved_kwh",
        "sent_kwh",
        "received_kwh",
        "loss_kwh",
        "settlement_residual_microcurrency",
    ]
    _write(settlement_output_path, settlement_rows, settlement_columns)
    print(
        f"Settled {summary.trade_count} trades; residual="
        f"{summary.settlement_residual_microcurrency} microcurrency units"
    )
    return summary.trade_count


def main() -> int:
    args = _parser().parse_args()
    run(
        args.input,
        args.meter_output,
        args.output,
        energy_price=args.energy_price,
        network_charge=args.network_charge,
        grid_price=args.grid_price,
        feed_in_price=args.feed_in_price,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
