#!/usr/bin/env python3
"""Replay revealed interval rows through the Objective 3 IoT gateway."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from typing import Any, Mapping, Sequence

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from objective3.iot.event_loop import DeterministicReplay
from objective3.iot.evcs_emulator import EVCSEmulator
from objective3.iot.feeder_emulator import FeederEmulator
from objective3.iot.gateway import IoTGateway
from objective3.iot.mqtt_broker_config import (
    InProcessMessageBus,
    MqttBrokerConfig,
    PahoMqttTransport,
    TransportUnavailable,
)
from objective3.iot.pv_emulator import PVEmulator
from objective3.iot.schemas import IoTMessage
from objective3.iot.closed_loop import GatewayStateBoundary
from objective3.iot.smart_meter_emulator import SmartMeterEmulator
from objective3.blockchain import BesuAdapter, compile_solidity_contract
from objective3.config import config_hash, load_config
from objective3.evaluation.metrics import summarize_case
from objective3.experiments import (
    FORECAST_HISTORY_POLICY,
    ForecastArtifacts,
    PreparedExperiment,
    prepare_experiment,
    run_matched_cases,
    write_case_outputs,
)
from objective3.settlement import (
    MeterObservation,
    reconcile_meter_observations,
    settle_delivered_trade,
)
from objective3.reproducibility import sha256_file, tree_hash
from objective3.scheduling import (
    encode_gateway_state_subunits,
    optimizer_state_metadata,
)


C4_C7_DECISION_TOLERANCE_KWH = 1e-12
C4_C7_DECISION_MATCH_CONTRACT = (
    "canonical_decimal_1e-12_kwh_then_integer_mWh_exact_and_"
    "absolute_kwh_difference_lte_1e-12"
)


def _current_source_tree_sha256() -> str:
    return tree_hash((REPOSITORY_ROOT / "src" / "objective3").rglob("*.py"))


def _current_scheduler_entrypoint_sha256() -> str:
    return sha256_file(REPOSITORY_ROOT / "scripts" / "06_run_scheduler.py")


class _C7MqttMeterSettlementConsumer:
    """Meter and settle each already committed market/network decision.

    This class never performs matching or AC screening. It accepts only trade
    rows linked to the PlanAnchor created for the same logical interval.
    """

    def __init__(self, transport: object, gateway: IoTGateway) -> None:
        self.transport = transport
        self.gateway = gateway
        self._meters: dict[str, SmartMeterEmulator] = {}
        self._settlement_rows: list[dict[str, object]] = []
        self._meter_messages = 0
        self._events: list[dict[str, object]] = []

    @property
    def meter_messages(self) -> int:
        return self._meter_messages

    @property
    def events(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(event) for event in self._events)

    def settlement_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._settlement_rows)

    def consume_committed_decision(
        self,
        timestamp: pd.Timestamp,
        interval_rows: pd.DataFrame,
        network_rows: pd.DataFrame,
        interval_id: str,
    ) -> None:
        del interval_rows
        logical_time = pd.Timestamp(timestamp)
        if logical_time.tzinfo is None:
            raise ValueError("C7 meter timestamp must be timezone-aware")
        required_linkage = {"plan_interval_id", "pre_delivery_decision_committed"}
        if required_linkage.difference(network_rows.columns):
            raise RuntimeError("meter consumer received an uncommitted network decision")
        if (
            set(network_rows["plan_interval_id"].dropna().astype(str)) != {interval_id}
            or not network_rows["pre_delivery_decision_committed"].astype(bool).all()
        ):
            raise RuntimeError("meter consumer PlanAnchor linkage mismatch")
        trades = network_rows.loc[
            network_rows["network_record_type"].astype(str).eq("trade")
        ].copy()
        expected: dict[tuple[str, str], object] = {}
        history_start = len(self.gateway.history)
        self._events.append(
            {
                "event": "metering_started",
                "timestamp": logical_time.tz_convert("UTC").isoformat(),
                "interval_id": interval_id,
                "monotonic_ns": perf_counter_ns(),
            }
        )
        for row in trades.sort_values("trade_id", kind="stable").itertuples():
            sent_emulator = self._meters.setdefault(
                str(row.seller_id), SmartMeterEmulator(str(row.seller_id))
            )
            received_emulator = self._meters.setdefault(
                str(row.buyer_id), SmartMeterEmulator(str(row.buyer_id))
            )
            sent = sent_emulator.observe_trade_energy(
                logical_time.to_pydatetime(),
                trade_id=str(row.trade_id),
                direction="sent",
                interval_energy_mwh=int(
                    round(float(row.approved_sent_kwh) * 1_000_000)
                ),
            )
            received = received_emulator.observe_trade_energy(
                logical_time.to_pydatetime(),
                trade_id=str(row.trade_id),
                direction="received",
                interval_energy_mwh=int(round(float(row.received_kwh) * 1_000_000)),
            )
            self.transport.publish(sent_emulator.topic, sent)
            self.transport.publish(received_emulator.topic, received)
            expected[(str(row.trade_id), "sent")] = row
            expected[(str(row.trade_id), "received")] = row
        wait = getattr(self.transport, "wait_for_delivery", None)
        if callable(wait) and not wait():
            raise RuntimeError("MQTT meter messages were not delivered to the gateway")
        observed: dict[tuple[str, str], IoTMessage] = {}
        for message in self.gateway.history[history_start:]:
            if message.measurement_type != "meter_energy":
                continue
            if pd.Timestamp(message.timestamp).tz_convert("UTC") != logical_time.tz_convert("UTC"):
                continue
            key = (
                str(message.values["trade_id"]),
                str(message.values["direction"]),
            )
            if key in expected:
                observed[key] = message
        if set(observed) != set(expected):
            missing = sorted(set(expected).difference(observed))
            raise RuntimeError(
                f"gateway lacks committed smart-meter messages: {missing[:5]}"
            )
        self._meter_messages += len(observed)
        market = load_config("market")
        for trade_id in sorted({key[0] for key in expected}):
            row = expected[(trade_id, "sent")]
            sent = MeterObservation.from_iot_message(
                observed[(trade_id, "sent")],
                participant_id=str(row.seller_id),
                source_kind="simulated",
            )
            received = MeterObservation.from_iot_message(
                observed[(trade_id, "received")],
                participant_id=str(row.buyer_id),
                source_kind="simulated",
            )
            delivery = reconcile_meter_observations(
                sent,
                received,
                seller_id=str(row.seller_id),
                buyer_id=str(row.buyer_id),
                proposed_kwh=float(row.proposed_kwh),
                network_approved_kwh=float(row.approved_sent_kwh),
                network_predicted_loss_kwh=float(row.loss_kwh),
            )
            settled = settle_delivered_trade(
                delivery,
                unit_energy_price=float(row.unit_energy_price),
                network_charge_per_kwh=float(market["network_charge_usd_per_kwh"]),
                grid_import_tariff=float(row.grid_import_tariff),
                feed_in_tariff=float(row.feed_in_tariff),
            )
            self._settlement_rows.append(
                {
                    "timestamp": logical_time,
                    "case": "C7_FULL_DIGITAL_TESTBED",
                    **settled.__dict__,
                    "buyer_payment": settled.buyer_payment,
                    "seller_credit": settled.seller_credit,
                    "network_charge": settled.network_charge,
                    "settlement_residual_microcurrency": (
                        settled.settlement_residual_microcurrency
                    ),
                    "settlement_residual": settled.settlement_residual,
                    "delivery_source_kind": delivery.source_kind,
                    "meter_transport": self.transport.transport_name,
                    "meter_is_real_mqtt": self.transport.is_real_mqtt,
                    "plan_interval_id": interval_id,
                    "decision_consumption_mode": (
                        "consume_committed_pre_delivery_market_network_decision"
                    ),
                }
            )
        self._events.append(
            {
                "event": "settlement_completed",
                "timestamp": logical_time.tz_convert("UTC").isoformat(),
                "interval_id": interval_id,
                "trade_count": len(trades),
                "monotonic_ns": perf_counter_ns(),
            }
        )


def _integer(row: Mapping[str, object], integer_name: str, decimal_name: str, scale: int) -> int | None:
    raw_integer = row.get(integer_name)
    if raw_integer not in (None, ""):
        try:
            value = int(str(raw_integer))
        except ValueError as exc:
            raise ValueError(f"{integer_name} must be an integer") from exc
        if value < 0:
            raise ValueError(f"{integer_name} cannot be negative")
        return value
    raw_decimal = row.get(decimal_name)
    if raw_decimal in (None, ""):
        return None
    try:
        scaled = Decimal(str(raw_decimal)) * scale
    except InvalidOperation as exc:
        raise ValueError(f"{decimal_name} must be decimal text") from exc
    if not scaled.is_finite() or scaled != scaled.to_integral_value():
        raise ValueError(
            f"{decimal_name} cannot be represented exactly in the configured integer unit"
        )
    value = int(scaled)
    if value < 0:
        raise ValueError(f"{decimal_name} cannot be negative")
    return value


class StandardRowMapper:
    """Map long-form JSON messages or wide interval rows to device messages."""

    def __init__(self) -> None:
        self.pv: dict[str, PVEmulator] = {}
        self.evcs: dict[tuple[str, str], EVCSEmulator] = {}
        self.feeder = FeederEmulator()

    def __call__(
        self, row: Mapping[str, object], row_index: int
    ) -> Sequence[tuple[str, IoTMessage]]:
        del row_index
        if row.get("topic") and row.get("message_json"):
            return [(str(row["topic"]), IoTMessage.from_json(str(row["message_json"])))]
        timestamp = str(row.get("timestamp") or "")
        if not timestamp:
            raise ValueError("every replay row requires timestamp")
        microgrid = str(row.get("microgrid_id") or "MG1")
        output: list[tuple[str, IoTMessage]] = []

        pv_mw = _integer(row, "pv_power_mw", "pv_power_kw", 1_000_000)
        if pv_mw is not None:
            emulator = self.pv.setdefault(microgrid, PVEmulator(microgrid))
            output.append((emulator.topic, emulator.observe(timestamp, pv_mw)))

        ev_mw = _integer(row, "ev_power_mw", "ev_power_kw", 1_000_000)
        if ev_mw is not None:
            charger = str(row.get("charger_id") or "EVCS1")
            emulator = self.evcs.setdefault(
                (microgrid, charger), EVCSEmulator(microgrid, charger)
            )
            remaining_mwh = _integer(
                row, "remaining_energy_mwh", "remaining_energy_kwh", 1_000_000
            )
            output.append(
                (
                    emulator.topic,
                    emulator.observe(
                        timestamp,
                        ev_mw,
                        connected=str(row.get("connected", "true")).lower()
                        in {"true", "1", "yes"},
                        remaining_energy_mwh=remaining_mwh or 0,
                        departure_timestamp=str(row.get("departure_timestamp") or timestamp),
                    ),
                )
            )

        min_voltage = _integer(
            row, "minimum_voltage_millipu", "minimum_voltage_pu", 1_000
        )
        max_current = _integer(row, "maximum_current_ma", "maximum_current_a", 1_000)
        loss_mwh = _integer(row, "loss_energy_mwh", "loss_energy_kwh", 1_000_000)
        if any(value is not None for value in (min_voltage, max_current, loss_mwh)):
            if any(value is None for value in (min_voltage, max_current, loss_mwh)):
                raise ValueError("feeder replay requires voltage, current, and loss together")
            output.append(
                (
                    self.feeder.topic,
                    self.feeder.observe(
                        timestamp,
                        minimum_voltage_millipu=min_voltage,
                        maximum_current_ma=max_current,
                        loss_energy_mwh=loss_mwh,
                    ),
                )
            )
        if not output:
            raise ValueError("row contains no supported measurement columns")
        return output


def _fixture_rows() -> list[dict[str, object]]:
    """Small assumed fixture for interface checks; never research evidence."""

    return [
        {
            "timestamp": "2020-01-01T00:00:00Z",
            "microgrid_id": "MG1",
            "pv_power_mw": "1000000",
            "ev_power_mw": "500000",
            "remaining_energy_mwh": "2000000",
            "connected": "true",
        },
        {
            "timestamp": "2020-01-01T00:15:00Z",
            "microgrid_id": "MG1",
            "pv_power_mw": "1250000",
            "ev_power_mw": "600000",
            "remaining_energy_mwh": "1850000",
            "connected": "true",
        },
    ]


def _load_rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_result(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _plan_failure_classification(component_status: object) -> tuple[str, int]:
    """Map only explicit infrastructure unavailability to external pending.

    Configuration errors, compiler failures, reverted receipts, and other
    unsuccessful outcomes are internal failures even though they occur in the
    external-service stage.
    """

    normalized = str(component_status).strip().casefold()
    if normalized in {"unavailable", "external_service_unavailable"}:
        return "external_service_unavailable", 3
    return "failed_internal", 4


def _write_plan_records(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _private_key(path: Path | None) -> str | None:
    if path is None:
        return None
    if not path.is_file():
        raise ValueError(f"private-key file does not exist: {path}")
    value = path.read_text(encoding="utf-8").strip().removeprefix("0x")
    if len(value) != 64:
        raise ValueError("private-key file must contain exactly 32 hexadecimal bytes")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError("private-key file contains non-hexadecimal text") from exc
    return value


def _load_contract_abi(path: Path | None) -> list[Mapping[str, Any]] | None:
    if path is None:
        return None
    if not path.is_file():
        raise ValueError(f"contract ABI artifact does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    abi = payload.get("abi") if isinstance(payload, Mapping) else payload
    if not isinstance(abi, list):
        raise ValueError("contract ABI artifact must contain an ABI list")
    return abi


def _configure_plan_anchoring(
    args: argparse.Namespace,
) -> tuple[BesuAdapter | None, dict[str, object]]:
    requested = bool(
        args.require_plan_receipts
        or args.deploy_plan_contract
        or args.contract_address
        or args.contract_abi
    )
    base: dict[str, object] = {
        "schema_version": "objective3-c7-contract-deployment/1.0",
        "requested": requested,
        "besu_rpc": args.besu_rpc,
        "contract_source": str(args.contract_source),
        "contract_source_sha256": (
            sha256_file(args.contract_source) if args.contract_source.is_file() else None
        ),
        "private_key_policy": (
            "configured_file_not_persisted" if args.private_key_file else "not_configured"
        ),
    }
    if not requested:
        payload = {**base, "status": "not_requested", "contract_address": None}
        _write_result(args.contract_deployment_output, payload)
        return None, payload
    try:
        private_key = _private_key(args.private_key_file)
        abi = _load_contract_abi(args.contract_abi)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        payload = {
            **base,
            "status": "configuration_error",
            "contract_address": None,
            "error": str(exc),
        }
        _write_result(args.contract_deployment_output, payload)
        return None, payload

    compilation = None
    if args.deploy_plan_contract:
        compilation = compile_solidity_contract(
            args.contract_source,
            solc_version=args.solc_version,
        )
        if compilation.successful:
            abi = list(compilation.abi)
            _write_result(
                args.contract_artifact_output,
                {
                    "contractName": "ForecastTradeAudit",
                    "compilerVersion": compilation.compiler_version,
                    "sourceSha256": base["contract_source_sha256"],
                    "abi": abi,
                    "bytecode": compilation.bytecode,
                },
            )
        else:
            compilation_status = (
                "failed"
                if compilation.status == "unavailable"
                and str(compilation.error or "").startswith("source not found:")
                else compilation.status
            )
            payload = {
                **base,
                "status": compilation_status,
                "component_status": compilation.status,
                "failure_stage": "solidity_compilation",
                "contract_address": None,
                "compiler_version": compilation.compiler_version,
                "error": compilation.error,
            }
            _write_result(args.contract_deployment_output, payload)
            return None, payload

    if abi is None:
        payload = {
            **base,
            "status": "configuration_error",
            "contract_address": args.contract_address,
            "error": "an ABI artifact is required unless --deploy-plan-contract is used",
        }
        _write_result(args.contract_deployment_output, payload)
        return None, payload
    adapter = BesuAdapter(
        args.besu_rpc,
        contract_address=args.contract_address,
        abi=abi,
        account=args.account,
        private_key=private_key,
    )
    deployment = None
    if args.deploy_plan_contract:
        deployment = adapter.deploy(abi, str(compilation.bytecode))
        if not deployment.successful or not deployment.contract_address:
            payload = {
                **base,
                "status": deployment.status,
                "contract_address": deployment.contract_address,
                "transaction_hash": deployment.transaction_hash,
                "gas_used": deployment.gas_used,
                "latency_ms": deployment.latency_ms,
                "block_number": deployment.block_number,
                "compiler_version": compilation.compiler_version,
                "artifact_path": str(args.contract_artifact_output),
                "artifact_sha256": (
                    sha256_file(args.contract_artifact_output)
                    if args.contract_artifact_output.is_file()
                    else None
                ),
                "error": deployment.error,
            }
            _write_result(args.contract_deployment_output, payload)
            return None, payload
    healthy, reason = adapter.probe()
    ready = bool(healthy and adapter.contract is not None)
    payload = {
        **base,
        "status": "success" if ready else "unavailable",
        "contract_address": adapter.contract_address,
        "transaction_hash": deployment.transaction_hash if deployment else None,
        "gas_used": deployment.gas_used if deployment else None,
        "latency_ms": deployment.latency_ms if deployment else None,
        "block_number": deployment.block_number if deployment else None,
        "compiler_version": compilation.compiler_version if compilation else None,
        "artifact_path": str(
            args.contract_artifact_output if args.deploy_plan_contract else args.contract_abi
        ),
        "artifact_sha256": (
            sha256_file(
                args.contract_artifact_output
                if args.deploy_plan_contract
                else args.contract_abi
            )
            if (
                args.contract_artifact_output
                if args.deploy_plan_contract
                else args.contract_abi
            )
            and (
                args.contract_artifact_output
                if args.deploy_plan_contract
                else args.contract_abi
            ).is_file()
            else None
        ),
        "error": None if ready else reason,
    }
    _write_result(args.contract_deployment_output, payload)
    return (adapter if ready else None), payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("replay", "closed-loop"),
        default="replay",
        help="closed-loop runs C7 from gateway state; replay is the legacy schema/latency path",
    )
    parser.add_argument("--input", type=Path, help="CSV of revealed interval observations")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "iot_testbed_metrics.json",
    )
    parser.add_argument("--transport", choices=("in-process", "mqtt"), default="in-process")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--qos", type=int, default=1)
    parser.add_argument("--acceleration", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=int(load_config("base")["project_seed"]))
    parser.add_argument(
        "--forecast-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate",
        help="directory containing the matched C4 interval result",
    )
    parser.add_argument(
        "--case-output-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate" / "c7_digital_testbed",
    )
    parser.add_argument("--besu-rpc", default="http://127.0.0.1:8545")
    parser.add_argument("--contract-address")
    parser.add_argument("--contract-abi", type=Path)
    parser.add_argument("--account")
    parser.add_argument(
        "--private-key-file",
        type=Path,
        help="32-byte hex signing-key file; key material is never written to results",
    )
    parser.add_argument(
        "--deploy-plan-contract",
        action="store_true",
        help="compile and deploy ForecastTradeAudit before the first C7 control action",
    )
    parser.add_argument(
        "--require-plan-receipts",
        action="store_true",
        help="fail closed before physical delivery unless every plan receives a status-1 receipt",
    )
    parser.add_argument("--solc-version", default="0.8.24")
    parser.add_argument(
        "--contract-source",
        type=Path,
        default=REPOSITORY_ROOT / "contracts" / "ForecastTradeAudit.sol",
    )
    parser.add_argument(
        "--contract-artifact-output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "ForecastTradeAudit.json",
    )
    parser.add_argument(
        "--contract-deployment-output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "c7_contract_deployment.json",
    )
    parser.add_argument(
        "--plan-output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "c7_plan_commitments.jsonl",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="use an assumed two-row interface fixture, not research evidence",
    )
    return parser.parse_args()


def _transport(args: argparse.Namespace):
    if args.transport == "in-process":
        return InProcessMessageBus(), "not_run_in_process_fallback_is_not_mqtt"
    transport = PahoMqttTransport(
        MqttBrokerConfig(host=args.host, port=args.port, qos=args.qos)
    )
    transport.connect()
    return transport, "connected"


def _scheduler_forecasts(
    path: Path,
    prepared: PreparedExperiment,
) -> ForecastArtifacts:
    source = path / "rolling_origin_forecasts.csv"
    if not source.is_file():
        raise FileNotFoundError(source)
    metadata_path = path / "forecast_run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "seed": int(prepared.scenario.seed),
        "history_policy": FORECAST_HISTORY_POLICY,
        "scenario_fingerprint_sha256": prepared.scenario.metadata.get(
            "fingerprint_sha256"
        ),
        "config_sha256": config_hash("base", "scenarios", "forecasting"),
    }
    mismatches = {
        key: {"expected": value, "observed": metadata.get(key)}
        for key, value in expected.items()
        if value is None or metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "forecast artifact provenance differs from the current scored scenario: "
            + json.dumps(mismatches, sort_keys=True)
        )
    required = [
        "forecast_origin",
        "horizon_step",
        "target",
        "prediction",
        "safe_prediction",
        "microgrid_id",
    ]
    predictions = pd.read_csv(source, usecols=required)
    predictions["forecast_origin"] = pd.to_datetime(predictions["forecast_origin"], utc=True)
    if predictions.empty:
        raise ValueError("C7 forecast input is empty")
    return ForecastArtifacts({}, {}, predictions, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())


def _mqtt_meter_and_settle(
    network: pd.DataFrame,
    transport: object,
    gateway: IoTGateway,
) -> tuple[pd.DataFrame, int]:
    """Publish separate sent/received virtual meters and settle their MQTT values."""

    if network.empty:
        return pd.DataFrame(), 0
    trade_rows = network.copy()
    if "network_record_type" in trade_rows:
        unknown = set(trade_rows["network_record_type"].dropna().astype(str)) - {
            "interval_state",
            "trade",
        }
        if unknown:
            raise ValueError(f"unknown network record types: {sorted(unknown)}")
        trade_rows = trade_rows.loc[trade_rows["network_record_type"].eq("trade")].copy()
    if trade_rows.empty:
        return pd.DataFrame(), 0
    required = {
        "timestamp",
        "trade_id",
        "seller_id",
        "buyer_id",
        "proposed_kwh",
        "approved_sent_kwh",
        "received_kwh",
        "loss_kwh",
        "unit_energy_price",
    }
    missing = required - set(trade_rows)
    if missing:
        raise ValueError(f"network trade rows are missing columns: {sorted(missing)}")
    if (
        trade_rows["trade_id"].astype(str).str.strip().eq("").any()
        or trade_rows["seller_id"].astype(str).str.strip().eq("").any()
        or trade_rows["buyer_id"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("network trade rows require non-empty trade/seller/buyer identifiers")
    meters: dict[str, SmartMeterEmulator] = {}
    expected: dict[tuple[str, str], dict[str, object]] = {}
    for row in trade_rows.sort_values(["timestamp", "trade_id"], kind="stable").itertuples():
        sent = meters.setdefault(row.seller_id, SmartMeterEmulator(row.seller_id)).observe_trade_energy(
            row.timestamp,
            trade_id=row.trade_id,
            direction="sent",
            interval_energy_mwh=int(round(float(row.approved_sent_kwh) * 1_000_000)),
        )
        received = meters.setdefault(row.buyer_id, SmartMeterEmulator(row.buyer_id)).observe_trade_energy(
            row.timestamp,
            trade_id=row.trade_id,
            direction="received",
            interval_energy_mwh=int(round(float(row.received_kwh) * 1_000_000)),
        )
        transport.publish(meters[row.seller_id].topic, sent)
        transport.publish(meters[row.buyer_id].topic, received)
        expected[(str(row.trade_id), "sent")] = {"row": row, "participant": row.seller_id}
        expected[(str(row.trade_id), "received")] = {"row": row, "participant": row.buyer_id}
    wait = getattr(transport, "wait_for_delivery", None)
    if callable(wait) and not wait():
        raise RuntimeError("MQTT meter messages were not delivered to the gateway")
    observed: dict[tuple[str, str], IoTMessage] = {}
    for message in gateway.history:
        if message.measurement_type != "meter_energy":
            continue
        key = (str(message.values["trade_id"]), str(message.values["direction"]))
        if key in expected:
            observed[key] = message
    if set(observed) != set(expected):
        missing = sorted(set(expected) - set(observed))
        raise RuntimeError(f"gateway lacks expected smart-meter messages: {missing[:5]}")

    market = load_config("market")
    settlement_rows: list[dict[str, object]] = []
    for trade_id in sorted({key[0] for key in expected}):
        row = expected[(trade_id, "sent")]["row"]
        sent = MeterObservation.from_iot_message(
            observed[(trade_id, "sent")],
            participant_id=str(row.seller_id),
            source_kind="simulated",
        )
        received = MeterObservation.from_iot_message(
            observed[(trade_id, "received")],
            participant_id=str(row.buyer_id),
            source_kind="simulated",
        )
        delivery = reconcile_meter_observations(
            sent,
            received,
            seller_id=str(row.seller_id),
            buyer_id=str(row.buyer_id),
            proposed_kwh=float(row.proposed_kwh),
            network_approved_kwh=float(row.approved_sent_kwh),
            network_predicted_loss_kwh=float(row.loss_kwh),
        )
        settled = settle_delivered_trade(
            delivery,
            unit_energy_price=float(row.unit_energy_price),
            network_charge_per_kwh=float(market["network_charge_usd_per_kwh"]),
            grid_import_tariff=float(market["grid_tariff_usd_per_kwh"]["shoulder"]),
            feed_in_tariff=float(market["feed_in_tariff_usd_per_kwh"]),
        )
        settlement_rows.append(
            {
                "timestamp": row.timestamp,
                "case": "C7_FULL_DIGITAL_TESTBED",
                **settled.__dict__,
                "buyer_payment": settled.buyer_payment,
                "seller_credit": settled.seller_credit,
                "network_charge": settled.network_charge,
                "settlement_residual_microcurrency": settled.settlement_residual_microcurrency,
                "settlement_residual": settled.settlement_residual,
                "delivery_source_kind": delivery.source_kind,
                "meter_transport": transport.transport_name,
                "meter_is_real_mqtt": transport.is_real_mqtt,
            }
        )
    return pd.DataFrame(settlement_rows), len(observed)


def _c4_decision_match(
    c7: pd.DataFrame,
    directory: Path,
    prepared: PreparedExperiment,
) -> tuple[bool, float | None, int]:
    path = directory / "case_interval_results.csv"
    if not path.is_file():
        raise FileNotFoundError(f"matched C4 reference is unavailable: {path}")
    metadata_path = directory / "matched_case_run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"matched C4 provenance is unavailable: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_fingerprint = prepared.scenario.metadata.get("fingerprint_sha256")
    if (
        metadata.get("schema_version") != "objective3.matched-cases.v2"
        or int(metadata.get("seed", -1)) != int(prepared.scenario.seed)
        or metadata.get("scenario_fingerprint_sha256") != expected_fingerprint
        or metadata.get("history_policy") != FORECAST_HISTORY_POLICY
        or metadata.get("source_tree_sha256") != _current_source_tree_sha256()
        or metadata.get("entrypoint_sha256")
        != _current_scheduler_entrypoint_sha256()
    ):
        raise ValueError("matched C4 reference provenance differs from the C7 scored scenario")
    state_contract = optimizer_state_metadata()
    if any(metadata.get(field) != value for field, value in state_contract.items()):
        raise ValueError(
            "matched C4 reference does not use the current optimizer-state contract"
        )
    reference = pd.read_csv(path)
    reference = reference.loc[reference["case"].eq("C4_PROPOSED")].copy()
    if reference.empty:
        raise ValueError("matched C4 reference contains no C4_PROPOSED rows")
    if set(pd.to_numeric(reference["seed"], errors="raise").astype(int)) != {
        int(prepared.scenario.seed)
    }:
        raise ValueError("C4 reference rows have a different scenario seed")
    if set(reference["scenario_id"].astype(str)) != {prepared.scenario.scenario_id}:
        raise ValueError("C4 reference rows have a different scenario identifier")
    for label, frame in (("C4 reference", reference), ("C7 output", c7)):
        for field, expected in state_contract.items():
            if field not in frame:
                raise ValueError(f"{label} rows omit optimizer-state field {field}")
            if isinstance(expected, float):
                observed = pd.to_numeric(frame[field], errors="coerce")
                matches = observed.notna().all() and observed.eq(expected).all()
            else:
                matches = frame[field].astype(str).eq(str(expected)).all()
            if not matches:
                raise ValueError(
                    f"{label} rows differ from optimizer-state field {field}"
                )
    keys = ["timestamp", "microgrid_id"]
    left = reference[keys + ["scheduled_kwh"]].rename(columns={"scheduled_kwh": "c4_kwh"})
    right = c7[keys + ["scheduled_kwh"]].rename(columns={"scheduled_kwh": "c7_kwh"})
    left["timestamp"] = pd.to_datetime(left["timestamp"], utc=True)
    right["timestamp"] = pd.to_datetime(right["timestamp"], utc=True)
    paired = left.merge(right, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all():
        return False, None, len(paired)
    c4_values = pd.to_numeric(paired["c4_kwh"], errors="raise")
    c7_values = pd.to_numeric(paired["c7_kwh"], errors="raise")
    wire_exact = all(
        encode_gateway_state_subunits(c4_value)
        == encode_gateway_state_subunits(c7_value)
        for c4_value, c7_value in zip(c4_values, c7_values)
    )
    difference = (c4_values - c7_values).abs()
    maximum = float(difference.max()) if len(difference) else 0.0
    return (
        bool(wire_exact and maximum <= C4_C7_DECISION_TOLERANCE_KWH),
        maximum,
        len(paired),
    )


def _run_closed_loop(args: argparse.Namespace) -> int:
    if args.self_test:
        raise ValueError("--self-test applies only to replay mode")
    gateway = IoTGateway(strict_sequence=True)
    source_tree_sha256 = _current_source_tree_sha256()
    try:
        transport, mqtt_status = _transport(args)
    except TransportUnavailable as exc:
        payload = {
            "status": "external_service_unavailable",
            "service": "mqtt",
            "mode": "closed-loop",
            "case": "C7_FULL_DIGITAL_TESTBED",
            "reason": str(exc),
            "is_research_evidence": False,
            "is_real_mqtt": False,
        }
        _write_result(args.output, payload)
        print(json.dumps(payload, sort_keys=True))
        return 3
    boundary: GatewayStateBoundary | None = None
    deployment_metadata: dict[str, object] = {}
    try:
        plan_adapter, deployment_metadata = _configure_plan_anchoring(args)
        if args.require_plan_receipts and plan_adapter is None:
            component_status = deployment_metadata.get("status")
            stage_status, exit_code = _plan_failure_classification(component_status)
            payload = {
                "status": stage_status,
                "service": "besu_plan_commitment",
                "mode": "closed-loop",
                "case": "C7_FULL_DIGITAL_TESTBED",
                "reason": deployment_metadata.get("error")
                or deployment_metadata.get("status"),
                "is_research_evidence": False,
                "is_real_mqtt": transport.is_real_mqtt,
                "contract_deployment_status": component_status,
            }
            _write_result(args.output, payload)
            print(json.dumps(payload, sort_keys=True))
            return exit_code
        boundary = GatewayStateBoundary(
            transport,
            gateway,
            plan_submitter=plan_adapter.submit_plan if plan_adapter else None,
            require_successful_plan_commitment=args.require_plan_receipts,
        )
        meter_consumer = _C7MqttMeterSettlementConsumer(transport, gateway)
        prepared = prepare_experiment(args.seed)
        forecasts = _scheduler_forecasts(args.forecast_dir, prepared)
        try:
            artifacts = run_matched_cases(
                prepared,
                forecasts,
                cases=("C7_FULL_DIGITAL_TESTBED",),
                c7_state_boundary=boundary,
                c7_post_delivery_consumer=meter_consumer,
            )
        except RuntimeError as exc:
            if args.require_plan_receipts and "pre-delivery Besu plan commitment" in str(exc):
                latest_plan = boundary.plan_records[-1] if boundary.plan_records else {}
                submission_status = latest_plan.get("submission_status")
                stage_status, exit_code = _plan_failure_classification(submission_status)
                payload = {
                    "status": stage_status,
                    "service": "besu_plan_commitment",
                    "mode": "closed-loop",
                    "case": "C7_FULL_DIGITAL_TESTBED",
                    "reason": latest_plan.get("error") or str(exc),
                    "is_research_evidence": False,
                    "is_real_mqtt": transport.is_real_mqtt,
                    "contract_deployment_status": deployment_metadata.get("status"),
                    "plan_submission_status": submission_status,
                    "pre_delivery_plan_commitments": len(boundary.plan_records),
                    "successful_plan_receipts": boundary.metrics.successful_plan_receipts,
                }
                _write_result(args.output, payload)
                print(json.dumps(payload, sort_keys=True))
                return exit_code
            raise
        summary = summarize_case(
            "C7_FULL_DIGITAL_TESTBED",
            artifacts.intervals,
            artifacts.sessions,
            artifacts.runtime,
            artifacts.settlement if not artifacts.settlement.empty else None,
            artifacts.network if not artifacts.network.empty else None,
        )
        summary.update(
            {
                "scenario_id": prepared.scenario.scenario_id,
                "seed": prepared.scenario.seed,
                "network_screening_executed": True,
                "eligibility_reason": (
                    "all_local_gates_pass"
                    if summary["feasible_gate"]
                    else "one_or_more_local_gates_failed"
                ),
                **optimizer_state_metadata(),
            }
        )
        artifacts.metrics = pd.DataFrame([summary])
        decisions_match, max_difference, compared_rows = _c4_decision_match(
            artifacts.intervals, args.reference_dir, prepared
        )
        write_case_outputs(artifacts, args.case_output_dir)
        boundary_metrics = boundary.metrics
        plan_records = boundary.plan_records
        all_plan_receipts_successful = bool(
            plan_records
            and len(plan_records) == boundary_metrics.intervals
            and boundary_metrics.successful_plan_receipts == len(plan_records)
        )
        plan_delivery_order_valid = bool(
            plan_records
            and len(plan_records) == boundary_metrics.intervals
            and all(
                record.get("delivery_started_after_commitment") is True
                and record.get("delivery_completed") is True
                and int(record["commitment_completed_monotonic_ns"])
                <= int(record["delivery_started_monotonic_ns"])
                <= int(record["delivery_completed_monotonic_ns"])
                for record in plan_records
            )
        )
        settlement_consumed_committed_decisions = bool(
            len(meter_consumer.events) == 2 * boundary_metrics.intervals
            and (
                artifacts.settlement.empty
                or (
                    artifacts.settlement["decision_consumption_mode"]
                    .astype(str)
                    .eq("consume_committed_pre_delivery_market_network_decision")
                    .all()
                    and artifacts.settlement["plan_interval_id"].notna().all()
                )
            )
        )
        latency = gateway.metrics(
            transport=transport.transport_name,
            is_real_mqtt=transport.is_real_mqtt,
        )
        payload = {
            "status": "success" if transport.is_real_mqtt else "success_in_process_not_c7_acceptance",
            "mode": "closed-loop",
            "case": "C7_FULL_DIGITAL_TESTBED",
            "input_classification": "current deterministic scenario state published interval-by-interval",
            "scenario_id": prepared.scenario.scenario_id,
            "scenario_fingerprint_sha256": prepared.scenario.metadata.get("fingerprint_sha256"),
            "source_tree_sha256": source_tree_sha256,
            "forecast_history_policy": FORECAST_HISTORY_POLICY,
            "provenance_validated_before_execution": True,
            "is_research_evidence": bool(transport.is_real_mqtt and decisions_match),
            "mqtt_status": mqtt_status,
            "transport": transport.transport_name,
            "is_real_mqtt": transport.is_real_mqtt,
            "gateway_to_scheduler_state_path": True,
            "future_rows_visible_to_scheduler": False,
            "energy_decisions_match_c4": decisions_match,
            "maximum_c4_c7_scheduled_difference_kwh": max_difference,
            "compared_decision_rows": compared_rows,
            "c4_c7_decision_tolerance_kwh": C4_C7_DECISION_TOLERANCE_KWH,
            "c4_c7_decision_match_contract": C4_C7_DECISION_MATCH_CONTRACT,
            **optimizer_state_metadata(),
            "state_intervals": boundary_metrics.intervals,
            "state_messages": boundary_metrics.published_messages,
            "pre_delivery_plan_commitment_required": bool(args.require_plan_receipts),
            "pre_delivery_plan_commitments": len(plan_records),
            "successful_plan_receipts": boundary_metrics.successful_plan_receipts,
            "all_plan_receipts_successful": all_plan_receipts_successful,
            "plan_commitment_timing": "before_physical_session_delivery",
            "plan_delivery_order_valid": plan_delivery_order_valid,
            "market_network_decision_committed_before_delivery": plan_delivery_order_valid,
            "settlement_consumed_committed_decisions": (
                settlement_consumed_committed_decisions
            ),
            "causal_execution_order": (
                "forecast>schedule>market>network>plan_commitment>delivery>meter>settlement"
            ),
            "plan_commitment_output": str(args.plan_output),
            "plan_anchor_contract_address": deployment_metadata.get("contract_address"),
            "contract_deployment_status": deployment_metadata.get("status"),
            "meter_messages": meter_consumer.meter_messages,
            "accepted_messages": gateway.accepted_count,
            "rejected_messages": gateway.rejected_count,
            "latency_metrics": latency,
            "case_output_dir": str(args.case_output_dir),
        }
        _write_result(args.output, payload)
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return 0 if decisions_match else 4
    finally:
        if boundary is not None:
            _write_plan_records(args.plan_output, boundary.plan_records)
        close = getattr(transport, "close", None)
        if callable(close):
            close()


def main() -> int:
    args = parse_args()
    if args.mode == "closed-loop":
        return _run_closed_loop(args)
    if args.self_test:
        rows = _fixture_rows()
        input_classification = "assumed_interface_test_fixture_not_research_evidence"
    elif args.input is None or not args.input.is_file():
        payload = {
            "status": "blocked_missing_input",
            "reason": "provide --input CSV or use --self-test for an interface-only check",
            "is_research_evidence": False,
        }
        _write_result(args.output, payload)
        print(json.dumps(payload, sort_keys=True))
        return 2
    else:
        rows = _load_rows(args.input)
        input_classification = "provided_replay_observations"

    gateway = IoTGateway(strict_sequence=True)
    try:
        transport, real_mqtt_status = _transport(args)
    except TransportUnavailable as exc:
        payload = {
            "status": "external_service_unavailable",
            "service": "mqtt",
            "reason": str(exc),
            "is_research_evidence": False,
        }
        _write_result(args.output, payload)
        print(json.dumps(payload, sort_keys=True))
        return 3

    try:
        report = DeterministicReplay(
            transport,
            gateway,
            StandardRowMapper(),
            acceleration=args.acceleration,
        ).run(rows)
    finally:
        close = getattr(transport, "close", None)
        if callable(close):
            close()

    payload = {
        "status": "success",
        "input_classification": input_classification,
        "is_research_evidence": not args.self_test,
        "mqtt_status": real_mqtt_status,
        "transport": report.transport,
        "is_real_mqtt": report.is_real_mqtt,
        "input_rows": report.input_rows,
        "published_messages": report.published_messages,
        "accepted_messages": report.accepted_messages,
        "rejected_messages": report.rejected_messages,
        "logical_start": report.logical_start,
        "logical_end": report.logical_end,
        "replay_sha256": report.replay_sha256,
        "wall_runtime_ms": report.wall_runtime_ms,
        "latency_metrics": dict(report.latency_metrics),
        "gateway_state_sha256": gateway.snapshot().state_sha256,
    }
    _write_result(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
