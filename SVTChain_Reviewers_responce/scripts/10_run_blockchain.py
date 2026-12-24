#!/usr/bin/env python3
"""Build Merkle batches and optionally persist/anchor them on real IPFS/Besu."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from objective3.blockchain.besu import (
    BatchAnchor,
    BesuAdapter,
    compile_solidity_contract,
)
from objective3.blockchain.canonical import canonical_bytes, canonical_hash
from objective3.blockchain.ipfs import IPFSClient
from objective3.blockchain.merkle import MerkleTree, benchmark_batch_sizes
from objective3.blockchain.results_evidence import build_results_evidence
from objective3.blockchain.evidence import EvidenceEnvelope, validate_complete_evidence
from objective3.config import config_hash


DIGITAL_TESTBED_CASES = {
    "C7_FULL_DIGITAL_TESTBED",
    "C12_RISK_DIGITAL_TESTBED",
}
DEFAULT_CONFIG_NAMES = (
    "base",
    "scenarios",
    "forecasting",
    "scheduler",
    "market",
    "network",
    "iot",
    "blockchain",
)


def _resolved_config_hash(raw_names: str) -> str:
    names = tuple(name.strip() for name in str(raw_names).split(",") if name.strip())
    if not names:
        raise ValueError("at least one config name is required")
    if len(names) != len(set(names)):
        raise ValueError("config names must be unique")
    return config_hash(*names)


def _fixture_records() -> list[dict[str, object]]:
    return [
        {
            "schema_version": "objective3-self-test/1.0",
            "interval_id": f"test-{index}",
            "sent_energy_mwh": 1000 + index,
            "delivered_energy_mwh": 990 + index,
            "settlement_micro_currency": 100 + index,
            "classification": "assumed_interface_test_fixture_not_research_evidence",
        }
        for index in range(60)
    ]


def _load_records(path: Path) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, Mapping) or set(raw) != {"record", "commitment_sha256"}:
                raise ValueError(f"line {line_number} is not a canonical evidence envelope")
            envelope = EvidenceEnvelope.from_json_line(line)
            record = envelope.record
            validate_complete_evidence(record)
            records.append(record)
    if not records:
        raise ValueError("evidence JSONL contains no records")
    return records


def _integer_summary(records: list[Mapping[str, Any]], key: str) -> int | None:
    values: list[int] = []
    for record in records:
        value = record.get(key)
        if value is None and isinstance(record.get("settlement"), Mapping):
            value = record["settlement"].get(key)
        if isinstance(value, bool) or (value is not None and not isinstance(value, int)):
            return None
        if value is not None:
            values.append(value)
    return sum(values) if len(values) == len(records) else None


def _load_abi(path: Path | None) -> list[Mapping[str, Any]] | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["abi"] if isinstance(payload, Mapping) and "abi" in payload else payload


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--case", default="C4_PROPOSED")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "intermediate",
        help="generated scheduler/network/settlement directory used when --evidence is omitted",
    )
    parser.add_argument(
        "--prepared-evidence-output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "interval_evidence.jsonl",
    )
    parser.add_argument(
        "--forecast-path",
        type=Path,
        help="separately bound rolling forecast CSV (needed when C7 outputs use their own directory)",
    )
    parser.add_argument(
        "--replay-output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "audit_replay.csv",
    )
    parser.add_argument(
        "--plan-commitments",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "c7_plan_commitments.jsonl",
        help="optional C7 pre-delivery plan records to verify and link into replay",
    )
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--ipfs-url", default="http://127.0.0.1:5001")
    parser.add_argument("--skip-ipfs", action="store_true")
    parser.add_argument("--besu-rpc", default="http://127.0.0.1:8545")
    parser.add_argument("--contract-address", default=os.getenv("OBJECTIVE3_CONTRACT_ADDRESS"))
    parser.add_argument("--contract-abi", type=Path)
    parser.add_argument("--account", default=os.getenv("OBJECTIVE3_BESU_ACCOUNT"))
    parser.add_argument(
        "--private-key-file",
        type=Path,
        help="32-byte hex transaction-signing key file; the key is never printed or persisted in results",
    )
    parser.add_argument(
        "--compile-contract",
        action="store_true",
        help="compile ForecastTradeAudit.sol with an already-installed pinned solc",
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="compile and deploy to the configured real Besu endpoint",
    )
    parser.add_argument("--solc-version", default="0.8.24")
    parser.add_argument(
        "--artifact-output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "ForecastTradeAudit.json",
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "audit" / "blockchain_metrics.json",
    )
    parser.add_argument(
        "--config-names",
        default=",".join(DEFAULT_CONFIG_NAMES),
        help=(
            "comma-separated config stems included in the evidence provenance hash; "
            "the default preserves the accepted C0-C7 behavior"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    # Replace any prior run's metrics immediately so an unexpected exception
    # cannot be misclassified from stale success/unavailable evidence.
    _write(
        args.output,
        {
            "status": "running",
            "classification": "stage_started_no_outcome_yet",
            "gas_used": None,
            "besu_latency_ms": None,
            "ipfs_cid": None,
        },
    )
    evidence_summary = None
    if args.self_test:
        records = _fixture_records()
        classification = "assumed_interface_test_fixture_not_research_evidence"
    elif args.evidence is not None and not args.evidence.is_file():
        payload = {
            "status": "blocked_missing_evidence",
            "reason": f"explicit --evidence path does not exist: {args.evidence}",
            "gas_used": None,
            "besu_latency_ms": None,
            "ipfs_cid": None,
        }
        _write(args.output, payload)
        print(json.dumps(payload, sort_keys=True))
        return 2
    else:
        evidence_path = args.evidence
        if evidence_path is None:
            try:
                evidence_summary = build_results_evidence(
                    args.results_dir,
                    args.prepared_evidence_output,
                    args.replay_output,
                    config_sha256=_resolved_config_hash(args.config_names),
                    case=args.case,
                    plan_commitments_path=None,
                    forecast_path=args.forecast_path,
                )
            except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
                payload = {
                    "status": "blocked_missing_or_invalid_generated_evidence",
                    "reason": str(exc),
                    "gas_used": None,
                    "besu_latency_ms": None,
                    "ipfs_cid": None,
                }
                _write(args.output, payload)
                print(json.dumps(payload, sort_keys=True))
                return 2
            evidence_path = evidence_summary.evidence_path
            classification = f"generated_canonical_{args.case}_offline_research_replay"
        else:
            classification = "provided_canonical_evidence"
        records = _load_records(evidence_path)

    private_key = None
    if args.private_key_file is not None:
        if not args.private_key_file.is_file():
            raise SystemExit(f"--private-key-file does not exist: {args.private_key_file}")
        private_key = args.private_key_file.read_text(encoding="utf-8").strip()
        if private_key.startswith("0x"):
            private_key = private_key[2:]
        if len(private_key) != 64:
            raise SystemExit("--private-key-file must contain exactly 32 hexadecimal bytes")
        try:
            bytes.fromhex(private_key)
        except ValueError as exc:
            raise SystemExit("--private-key-file contains non-hexadecimal text") from exc

    abi = _load_abi(args.contract_abi)
    compilation = None
    if args.compile_contract or args.deploy:
        compilation = compile_solidity_contract(
            REPOSITORY_ROOT / "contracts" / "ForecastTradeAudit.sol",
            solc_version=args.solc_version,
        )
        if compilation.successful:
            abi = list(compilation.abi)
            _write(
                args.artifact_output,
                {
                    "contractName": "ForecastTradeAudit",
                    "compilerVersion": compilation.compiler_version,
                    "abi": abi,
                    "bytecode": compilation.bytecode,
                },
            )
    besu = BesuAdapter(
        args.besu_rpc,
        contract_address=args.contract_address,
        abi=abi,
        account=args.account,
        private_key=private_key,
    )
    deployment = None
    if args.deploy:
        if compilation is not None and compilation.successful:
            deployment = besu.deploy(list(compilation.abi), compilation.bytecode)
        else:
            deployment = None
    internal_failures: list[str] = []
    external_unavailable_reasons: list[str] = []
    if args.compile_contract or args.deploy:
        if compilation is None:
            internal_failures.append("contract compilation was requested but no compiler result was produced")
        elif compilation.status == "failed":
            internal_failures.append(compilation.error or "Solidity compilation failed")
        elif compilation.status == "unavailable":
            compiler_reason = compilation.error or "Solidity compiler unavailable"
            if "not installed" in compiler_reason.casefold():
                external_unavailable_reasons.append(compiler_reason)
            else:
                internal_failures.append(compiler_reason)
    if args.deploy:
        if deployment is None:
            # Compilation has already supplied the more precise cause.
            if compilation is not None and compilation.successful:
                internal_failures.append("contract deployment was requested but no deployment result was produced")
        elif deployment.status == "unavailable":
            external_unavailable_reasons.append(
                deployment.error or "Besu contract deployment service unavailable"
            )
        elif not deployment.successful:
            internal_failures.append(deployment.error or "Besu contract deployment failed")
    if (
        not args.self_test
        and args.evidence is None
        and args.case in DIGITAL_TESTBED_CASES
        and args.plan_commitments.is_file()
    ):
        evidence_summary = build_results_evidence(
            args.results_dir,
            args.prepared_evidence_output,
            args.replay_output,
            config_sha256=_resolved_config_hash(args.config_names),
            case=args.case,
            plan_commitments_path=args.plan_commitments,
            forecast_path=args.forecast_path,
            plan_query=besu.query_plan,
        )
        records = _load_records(evidence_summary.evidence_path)
        classification = f"generated_canonical_{args.case}_on_chain_plan_linked_research_replay"
        if not evidence_summary.pre_delivery_plan_replay_verified:
            internal_failures.append(
                f"{args.case} pre-delivery plan replay did not verify against persisted payloads, "
                "status-1 receipts, commitment timing, and on-chain getPlan state"
            )
    elif (
        not args.self_test
        and args.evidence is None
        and args.case in DIGITAL_TESTBED_CASES
    ):
        internal_failures.append(
            f"{args.case} pre-delivery plan commitments are unavailable: {args.plan_commitments}"
        )
    elif not args.self_test and args.case in DIGITAL_TESTBED_CASES:
        internal_failures.append(
            f"provided {args.case} evidence lacks a producer-verified pre-delivery plan replay"
        )
    ipfs = IPFSClient(args.ipfs_url)
    batches: list[dict[str, Any]] = []
    successful_besu = 0
    for offset in range(0, len(records), args.batch_size):
        batch_records = records[offset : offset + args.batch_size]
        tree = MerkleTree.from_records(batch_records)
        proofs_valid = all(
            tree.verify_record(record, index) for index, record in enumerate(batch_records)
        )
        ipfs_payload = {
            "schema_version": "objective3-ipfs-batch/1.0",
            "merkle_root": tree.root_hex,
            "records": batch_records,
        }
        if args.skip_ipfs:
            ipfs_result = None
            cid = None
            ipfs_status = "not_requested"
        else:
            ipfs_result = ipfs.add_json(ipfs_payload, filename=f"batch-{offset // args.batch_size}.json")
            cid = ipfs_result.cid
            ipfs_status = ipfs_result.status
            if not ipfs_result.available:
                external_unavailable_reasons.append(
                    ipfs_result.error or f"IPFS batch {offset // args.batch_size} unavailable"
                )

        sent = _integer_summary(batch_records, "sent_energy_mwh")
        delivered = _integer_summary(batch_records, "delivered_energy_mwh")
        settlement = _integer_summary(batch_records, "settlement_micro_currency")
        batch_id = canonical_hash(
            {
                "schema_version": "objective3-batch-id/1.0",
                "offset": offset,
                "merkle_root": tree.root_hex,
            },
            require_schema_version=True,
        )
        if cid is None:
            besu_result = None
            besu_status = "not_attempted_without_real_ipfs_cid"
        elif besu.contract is None:
            besu_result = None
            besu_status = "not_configured_contract_address_or_abi"
        elif sent is None or delivered is None or settlement is None:
            besu_result = None
            besu_status = "not_attempted_missing_integer_settlement_summary"
            internal_failures.append(
                f"batch {offset // args.batch_size} lacks integer settlement summary fields"
            )
        else:
            anchor = BatchAnchor(
                batch_id=batch_id,
                merkle_root=tree.root_hex,
                ipfs_cid=cid,
                sent_energy_mwh=sent,
                delivered_energy_mwh=delivered,
                settlement_micro_currency=settlement,
                logical_timestamp=offset,
            )
            besu_result = besu.submit_batch(anchor)
            besu_status = besu_result.status
            successful_besu += int(besu_result.successful)
            if besu_result.status == "unavailable":
                external_unavailable_reasons.append(
                    besu_result.error
                    or f"Besu batch {offset // args.batch_size} submission unavailable"
                )
            elif not besu_result.successful:
                internal_failures.append(
                    besu_result.error
                    or f"Besu batch {offset // args.batch_size} submission failed"
                )

        if cid is not None and besu.contract is None:
            external_unavailable_reasons.append(
                "real IPFS CID produced, but Besu contract address/ABI is not configured"
            )

        batches.append(
            {
                "batch_index": offset // args.batch_size,
                "record_count": len(batch_records),
                "batch_id": batch_id,
                "merkle_root": tree.root_hex,
                "proofs_verified": proofs_valid,
                "ipfs_status": ipfs_status,
                "ipfs_cid": cid,
                "ipfs_record_size_bytes": ipfs_result.size_bytes if ipfs_result else None,
                "ipfs_latency_ms": ipfs_result.elapsed_ms if ipfs_result else None,
                "ipfs_error": ipfs_result.error if ipfs_result else None,
                "besu_status": besu_status,
                "transaction_hash": besu_result.transaction_hash if besu_result else None,
                "gas_used": besu_result.gas_used if besu_result else None,
                "effective_gas_per_record": (
                    besu_result.gas_used / len(batch_records)
                    if besu_result and besu_result.successful
                    else None
                ),
                "besu_latency_ms": besu_result.latency_ms if besu_result else None,
                "throughput_records_per_second": (
                    len(batch_records) * 1000 / besu_result.latency_ms
                    if besu_result and besu_result.successful and besu_result.latency_ms > 0
                    else None
                ),
                "block_number": besu_result.block_number if besu_result else None,
                "besu_error": besu_result.error if besu_result else None,
            }
        )

    if internal_failures:
        stage_status = "failed_internal"
        exit_code = 4
    elif external_unavailable_reasons:
        stage_status = "external_service_unavailable"
        exit_code = 3
    else:
        stage_status = "success_local_merkle"
        exit_code = 0

    if args.self_test:
        evidence_scope = "interface-only fixture"
    elif (
        args.case in DIGITAL_TESTBED_CASES
        and evidence_summary is not None
        and evidence_summary.pre_delivery_plan_replay_verified
    ):
        evidence_scope = (
            f"canonical {args.case} pre-delivery on-chain plan-linked research replay with "
            "post-delivery meter/settlement linkage; not proof of physical meter provenance"
        )
    elif args.case in DIGITAL_TESTBED_CASES:
        evidence_scope = (
            f"{args.case} canonical replay without verified pre-delivery on-chain plan linkage; "
            "not acceptance evidence"
        )
    else:
        evidence_scope = (
            "offline deterministic C4 research replay; not a pre-delivery Besu commitment "
            "and not proof of physical meter provenance"
        )

    payload = {
        "status": stage_status,
        "classification": classification,
        "case": args.case if not args.self_test else "SELF_TEST_FIXTURE",
        "is_research_evidence": not args.self_test,
        "evidence_scope": evidence_scope,
        "audit_replay_verified": (
            evidence_summary.replay_verified if evidence_summary is not None else None
        ),
        "audit_replay_record_count": (
            evidence_summary.record_count if evidence_summary is not None else None
        ),
        "pre_delivery_plan_record_count": (
            evidence_summary.pre_delivery_plan_record_count
            if evidence_summary is not None
            else 0
        ),
        "pre_delivery_plan_replay_verified": (
            evidence_summary.pre_delivery_plan_replay_verified
            if evidence_summary is not None
            else False
        ),
        "record_count": len(records),
        "batch_size": args.batch_size,
        "batch_count": len(batches),
        "successful_besu_transactions": successful_besu,
        "solidity_compilation": {
            "status": compilation.status if compilation else "not_requested",
            "compiler_version": compilation.compiler_version if compilation else None,
            "error": compilation.error if compilation else None,
        },
        "contract_deployment": {
            "status": deployment.status if deployment else "not_requested_or_compile_unavailable",
            "contract_address": deployment.contract_address if deployment else None,
            "transaction_hash": deployment.transaction_hash if deployment else None,
            "gas_used": deployment.gas_used if deployment else None,
            "latency_ms": deployment.latency_ms if deployment else None,
            "block_number": deployment.block_number if deployment else None,
            "error": deployment.error if deployment else None,
        },
        "gas_latency_policy": "reported_only_for_status_1_transaction_receipts",
        "transaction_signing": (
            "configured_private_key_file_not_persisted"
            if private_key is not None
            else "unlocked_node_account_or_not_configured"
        ),
        "cid_policy": "reported_only_from_successful_IPFS_API_add_responses",
        "internal_failures": list(dict.fromkeys(internal_failures)),
        "external_unavailable_reasons": list(dict.fromkeys(external_unavailable_reasons)),
        "reason": (
            "; ".join(dict.fromkeys(internal_failures))
            if internal_failures
            else "; ".join(dict.fromkeys(external_unavailable_reasons))
            if external_unavailable_reasons
            else None
        ),
        "batches": batches,
        "local_merkle_benchmark": benchmark_batch_sizes(records),
    }
    _write(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
