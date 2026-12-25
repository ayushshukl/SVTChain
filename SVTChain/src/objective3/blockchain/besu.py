"""Hyperledger Besu adapter with receipt-only gas and latency reporting."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from .ipfs import is_valid_cid


def _validate_bytes32(name: str, value: str) -> None:
    if not isinstance(value, str) or len(value.removeprefix("0x")) != 64:
        raise ValueError(f"{name} must be a 32-byte hexadecimal value")
    try:
        bytes.fromhex(value.removeprefix("0x"))
    except ValueError as exc:
        raise ValueError(f"{name} must be hexadecimal") from exc


@dataclass(frozen=True, slots=True)
class PlanAnchor:
    interval_id: str
    state_commitment: str
    pv_forecast_commitment: str
    ev_forecast_commitment: str
    uncertainty_commitment: str
    schedule_commitment: str
    logical_timestamp: int

    def __post_init__(self) -> None:
        for name in (
            "interval_id",
            "state_commitment",
            "pv_forecast_commitment",
            "ev_forecast_commitment",
            "uncertainty_commitment",
            "schedule_commitment",
        ):
            _validate_bytes32(name, getattr(self, name))
        if (
            isinstance(self.logical_timestamp, bool)
            or not isinstance(self.logical_timestamp, int)
            or self.logical_timestamp < 0
        ):
            raise ValueError("logical_timestamp must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class BatchAnchor:
    batch_id: str
    merkle_root: str
    ipfs_cid: str
    sent_energy_mwh: int
    delivered_energy_mwh: int
    settlement_micro_currency: int
    logical_timestamp: int
    # ``mwh`` is milliwatt-hours, never megawatt-hours: 1 kWh = 1,000,000 mWh.
    schema_version: str = "objective3-anchor/2.0"

    def __post_init__(self) -> None:
        for name in ("batch_id", "merkle_root"):
            _validate_bytes32(name, getattr(self, name))
        if not is_valid_cid(self.ipfs_cid):
            raise ValueError("ipfs_cid must be a genuine CID returned by IPFS")
        for name in (
            "sent_energy_mwh",
            "delivered_energy_mwh",
            "logical_timestamp",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if isinstance(self.settlement_micro_currency, bool) or not isinstance(
            self.settlement_micro_currency, int
        ):
            raise ValueError("settlement_micro_currency must be an integer")


@dataclass(frozen=True, slots=True)
class BesuSubmissionResult:
    status: str
    transaction_hash: str | None = None
    gas_used: int | None = None
    latency_ms: float | None = None
    block_number: int | None = None
    contract_address: str | None = None
    error: str | None = None

    @property
    def successful(self) -> bool:
        return (
            self.status == "success"
            and self.transaction_hash is not None
            and self.gas_used is not None
            and self.latency_ms is not None
        )


@dataclass(frozen=True, slots=True)
class SolidityCompilationResult:
    status: str
    compiler_version: str | None = None
    abi: tuple[Mapping[str, Any], ...] | None = None
    bytecode: str | None = None
    error: str | None = None

    @property
    def successful(self) -> bool:
        return self.status == "success" and self.abi is not None and bool(self.bytecode)


def compile_solidity_contract(
    source_path: str | Path,
    *,
    contract_name: str = "ForecastTradeAudit",
    solc_version: str = "0.8.24",
) -> SolidityCompilationResult:
    """Compile with an already-installed pinned solc; never download silently."""

    path = Path(source_path)
    if not path.is_file():
        return SolidityCompilationResult("unavailable", error=f"source not found: {path}")
    try:
        import solcx
    except ImportError:
        return SolidityCompilationResult("unavailable", error="py-solc-x is not installed")
    try:
        installed = {str(version) for version in solcx.get_installed_solc_versions()}
        if solc_version not in installed:
            return SolidityCompilationResult(
                "unavailable",
                error=(
                    f"solc {solc_version} is not installed; install it explicitly before the "
                    "external contract experiment"
                ),
            )
        solcx.set_solc_version(solc_version)
        compiled = solcx.compile_source(
            path.read_text(encoding="utf-8"),
            output_values=["abi", "bin"],
            solc_version=solc_version,
        )
        match = next(
            (artifact for name, artifact in compiled.items() if name.endswith(f":{contract_name}")),
            None,
        )
        if match is None:
            return SolidityCompilationResult(
                "failed", compiler_version=solc_version, error=f"contract {contract_name} not found"
            )
        bytecode = str(match.get("bin") or "")
        abi = match.get("abi")
        if not bytecode or not isinstance(abi, list):
            return SolidityCompilationResult(
                "failed", compiler_version=solc_version, error="compiler returned no ABI/bytecode"
            )
        return SolidityCompilationResult(
            "success", solc_version, tuple(abi), "0x" + bytecode, None
        )
    except Exception as exc:
        return SolidityCompilationResult(
            "failed", compiler_version=solc_version, error=f"Solidity compilation failed: {exc}"
        )


def _receipt_value(receipt: Any, key: str, default: Any = None) -> Any:
    if isinstance(receipt, Mapping):
        return receipt.get(key, default)
    return getattr(receipt, key, default)


def _hex(value: Any) -> str:
    if isinstance(value, str):
        return value
    if hasattr(value, "hex"):
        rendered = value.hex()
        return rendered if rendered.startswith("0x") else "0x" + rendered
    return str(value)


class BesuAdapter:
    """Connect to a deployed ``ForecastTradeAudit`` contract via Web3."""

    def __init__(
        self,
        rpc_url: str = "http://127.0.0.1:8545",
        *,
        contract_address: str | None = None,
        abi: Sequence[Mapping[str, Any]] | None = None,
        account: str | None = None,
        private_key: str | None = None,
        web3: Any | None = None,
        receipt_timeout_seconds: float = 60.0,
    ) -> None:
        self.rpc_url = rpc_url
        self.receipt_timeout_seconds = receipt_timeout_seconds
        self._init_error: str | None = None
        if web3 is None:
            try:
                from web3 import Web3

                web3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 5}))
                # QBFT/IBFT block headers carry consensus seals in ``extraData``.
                # Web3.py otherwise rejects those headers as exceeding the
                # Ethereum mainnet 32-byte limit while estimating a transaction.
                from web3.middleware import ExtraDataToPOAMiddleware

                web3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
            except (ImportError, Exception) as exc:
                self._init_error = f"Web3 provider unavailable: {exc}"
        self.web3 = web3
        self.account = account
        self._private_key = private_key.removeprefix("0x") if private_key else None
        if self._private_key is not None:
            if len(self._private_key) != 64:
                raise ValueError("private_key must contain exactly 32 bytes")
            try:
                bytes.fromhex(self._private_key)
            except ValueError as exc:
                raise ValueError("private_key must be hexadecimal") from exc
        self.contract_address = contract_address
        self.abi = list(abi) if abi is not None else None
        self.contract = None
        if self.web3 is not None and contract_address and abi is not None:
            try:
                checksum = (
                    self.web3.to_checksum_address(contract_address)
                    if hasattr(self.web3, "to_checksum_address")
                    else contract_address
                )
                self.contract = self.web3.eth.contract(address=checksum, abi=list(abi))
            except Exception as exc:
                self._init_error = f"cannot initialize contract adapter: {exc}"

    @classmethod
    def from_artifact(
        cls,
        artifact_path: str | Path,
        *,
        contract_address: str,
        rpc_url: str = "http://127.0.0.1:8545",
        account: str | None = None,
        private_key: str | None = None,
    ) -> "BesuAdapter":
        artifact = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
        return cls(
            rpc_url,
            contract_address=contract_address,
            abi=artifact["abi"],
            account=account,
            private_key=private_key,
        )

    def probe(self) -> tuple[bool, str]:
        if self.web3 is None:
            return False, self._init_error or "Web3 is unavailable"
        try:
            connected = (
                self.web3.is_connected()
                if hasattr(self.web3, "is_connected")
                else self.web3.isConnected()
            )
            if not connected:
                return False, "Besu JSON-RPC endpoint is unreachable"
            chain_id = int(self.web3.eth.chain_id)
            return True, f"connected to chain_id={chain_id}"
        except Exception as exc:
            return False, f"Besu JSON-RPC probe failed: {exc}"

    def _sender(self) -> str:
        if self._private_key:
            if self.web3 is None:
                raise RuntimeError("Web3 is unavailable for private-key signing")
            derived = str(self.web3.eth.account.from_key(self._private_key).address)
            if self.account and derived.casefold() != str(self.account).casefold():
                raise RuntimeError("configured account does not match the signing key")
            return derived
        if self.account:
            return self.account
        accounts = list(self.web3.eth.accounts)
        if not accounts:
            raise RuntimeError("Besu exposes no unlocked account; configure account/signing")
        return accounts[0]

    def _send_transaction(self, function: Any) -> Any:
        sender = self._sender()
        if not self._private_key:
            return function.transact({"from": sender})
        transaction = function.build_transaction(
            {
                "from": sender,
                "nonce": int(self.web3.eth.get_transaction_count(sender, "pending")),
                "chainId": int(self.web3.eth.chain_id),
            }
        )
        signed = self.web3.eth.account.sign_transaction(
            transaction,
            private_key=self._private_key,
        )
        raw = getattr(signed, "raw_transaction", getattr(signed, "rawTransaction", None))
        if raw is None:
            raise RuntimeError("Web3 signer returned no raw transaction")
        return self.web3.eth.send_raw_transaction(raw)

    def deploy(self, abi: Sequence[Mapping[str, Any]], bytecode: str) -> BesuSubmissionResult:
        healthy, reason = self.probe()
        if not healthy:
            return BesuSubmissionResult("unavailable", error=reason)
        start = time.perf_counter_ns()
        try:
            factory = self.web3.eth.contract(abi=list(abi), bytecode=bytecode)
            tx_hash = self._send_transaction(factory.constructor())
            receipt = self.web3.eth.wait_for_transaction_receipt(
                tx_hash, timeout=self.receipt_timeout_seconds
            )
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            if int(_receipt_value(receipt, "status", 0)) != 1:
                return BesuSubmissionResult(
                    "failed", transaction_hash=_hex(tx_hash), error="deployment receipt reverted"
                )
            gas = int(_receipt_value(receipt, "gasUsed"))
            address = _receipt_value(receipt, "contractAddress")
            block = int(_receipt_value(receipt, "blockNumber"))
            self.contract_address = address
            self.abi = list(abi)
            self.contract = self.web3.eth.contract(address=address, abi=list(abi))
            return BesuSubmissionResult(
                "success", _hex(tx_hash), gas, elapsed, block, address, None
            )
        except Exception as exc:
            return BesuSubmissionResult("failed", error=f"deployment failed: {exc}")

    def submit_batch(self, anchor: BatchAnchor) -> BesuSubmissionResult:
        healthy, reason = self.probe()
        if not healthy:
            return BesuSubmissionResult("unavailable", error=reason)
        if self.contract is None:
            return BesuSubmissionResult(
                "unavailable", error=self._init_error or "contract address/ABI is not configured"
            )
        start = time.perf_counter_ns()
        try:
            call = self.contract.functions.recordBatch(
                bytes.fromhex(anchor.batch_id.removeprefix("0x")),
                bytes.fromhex(anchor.merkle_root.removeprefix("0x")),
                anchor.ipfs_cid,
                anchor.sent_energy_mwh,
                anchor.delivered_energy_mwh,
                anchor.settlement_micro_currency,
                anchor.logical_timestamp,
                anchor.schema_version,
            )
            tx_hash = self._send_transaction(call)
            receipt = self.web3.eth.wait_for_transaction_receipt(
                tx_hash, timeout=self.receipt_timeout_seconds
            )
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            status = int(_receipt_value(receipt, "status", 0))
            if status != 1:
                return BesuSubmissionResult(
                    "failed",
                    transaction_hash=_hex(tx_hash),
                    error="batch transaction receipt has status != 1",
                )
            gas_used = int(_receipt_value(receipt, "gasUsed"))
            block_number = int(_receipt_value(receipt, "blockNumber"))
            return BesuSubmissionResult(
                "success",
                transaction_hash=_hex(tx_hash),
                gas_used=gas_used,
                latency_ms=elapsed,
                block_number=block_number,
            )
        except Exception as exc:
            return BesuSubmissionResult("failed", error=f"batch submission failed: {exc}")

    def submit_plan(self, anchor: PlanAnchor) -> BesuSubmissionResult:
        """Commit state/forecasts/schedule before delivery outcomes are available."""

        healthy, reason = self.probe()
        if not healthy:
            return BesuSubmissionResult("unavailable", error=reason)
        if self.contract is None:
            return BesuSubmissionResult(
                "unavailable", error=self._init_error or "contract address/ABI is not configured"
            )
        start = time.perf_counter_ns()
        try:
            as_bytes = lambda value: bytes.fromhex(value.removeprefix("0x"))
            call = self.contract.functions.commitPlan(
                as_bytes(anchor.interval_id),
                as_bytes(anchor.state_commitment),
                as_bytes(anchor.pv_forecast_commitment),
                as_bytes(anchor.ev_forecast_commitment),
                as_bytes(anchor.uncertainty_commitment),
                as_bytes(anchor.schedule_commitment),
                anchor.logical_timestamp,
            )
            tx_hash = self._send_transaction(call)
            receipt = self.web3.eth.wait_for_transaction_receipt(
                tx_hash, timeout=self.receipt_timeout_seconds
            )
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            if int(_receipt_value(receipt, "status", 0)) != 1:
                return BesuSubmissionResult(
                    "failed",
                    transaction_hash=_hex(tx_hash),
                    error="plan transaction receipt has status != 1",
                )
            return BesuSubmissionResult(
                "success",
                transaction_hash=_hex(tx_hash),
                gas_used=int(_receipt_value(receipt, "gasUsed")),
                latency_ms=elapsed,
                block_number=int(_receipt_value(receipt, "blockNumber")),
            )
        except Exception as exc:
            return BesuSubmissionResult("failed", error=f"plan submission failed: {exc}")

    def query_batch(self, batch_id: str) -> Any:
        if self.contract is None:
            raise RuntimeError("contract address/ABI is not configured")
        value = bytes.fromhex(batch_id.removeprefix("0x"))
        return self.contract.functions.getBatch(value).call()

    def query_plan(self, interval_id: str) -> Any:
        if self.contract is None:
            raise RuntimeError("contract address/ABI is not configured")
        value = bytes.fromhex(interval_id.removeprefix("0x"))
        return self.contract.functions.getPlan(value).call()
