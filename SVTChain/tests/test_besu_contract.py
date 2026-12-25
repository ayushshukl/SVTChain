import os
import base64
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest

from _bootstrap import ROOT
from objective3.blockchain.besu import (
    BatchAnchor,
    BesuAdapter,
    PlanAnchor,
    compile_solidity_contract,
)

VALID_API_CID = "b" + base64.b32encode(
    b"\x01\x55\x12\x20" + hashlib.sha256(b"objective3-test-content").digest()
).decode("ascii").lower().rstrip("=")


class FakeFunction:
    def __init__(self, receipt_status=1):
        self.receipt_status = receipt_status

    def transact(self, transaction):
        assert transaction["from"] == "0xaccount"
        return bytes.fromhex("11" * 32)

    def call(self):
        return ("stored",)

    def build_transaction(self, transaction):
        return {**transaction, "gas": 100_000, "gasPrice": 0}


class FakeFunctions:
    def __init__(self):
        self.arguments = None

    def recordBatch(self, *arguments):
        self.arguments = arguments
        return FakeFunction()

    def commitPlan(self, *arguments):
        self.arguments = arguments
        return FakeFunction()

    def getBatch(self, *arguments):
        self.arguments = arguments
        return FakeFunction()

    def getPlan(self, *arguments):
        self.arguments = arguments
        return FakeFunction()


class FakeContract:
    def __init__(self):
        self.functions = FakeFunctions()


class FakeFactory:
    def constructor(self):
        return FakeFunction()


class FakeEth:
    chain_id = 1337
    accounts = ["0xaccount"]

    def __init__(self):
        self.instance = FakeContract()

    def contract(self, **kwargs):
        if "bytecode" in kwargs:
            return FakeFactory()
        return self.instance

    def wait_for_transaction_receipt(self, transaction_hash, timeout):
        return {
            "status": 1,
            "gasUsed": 54321,
            "blockNumber": 9,
            "contractAddress": "0xdeployed",
        }


class FakeWeb3:
    def __init__(self):
        self.eth = FakeEth()

    def is_connected(self):
        return True

    def to_checksum_address(self, address):
        return address


class FakeSigningAccount:
    def __init__(self):
        self.signed = False

    def from_key(self, _private_key):
        return SimpleNamespace(address="0xsigner")

    def sign_transaction(self, transaction, private_key):
        assert transaction["from"] == "0xsigner"
        assert private_key == "01" * 32
        self.signed = True
        return SimpleNamespace(raw_transaction=b"signed-transaction")


class FakeSigningEth(FakeEth):
    def __init__(self):
        super().__init__()
        self.account = FakeSigningAccount()
        self.raw_sent = None

    def get_transaction_count(self, sender, state):
        assert sender == "0xsigner" and state == "pending"
        return 3

    def send_raw_transaction(self, raw):
        self.raw_sent = raw
        return bytes.fromhex("11" * 32)


class FakeSigningWeb3(FakeWeb3):
    def __init__(self):
        self.eth = FakeSigningEth()


class BesuContractTest(unittest.TestCase):
    def anchor(self):
        return BatchAnchor(
            batch_id="01" * 32,
            merkle_root="02" * 32,
            ipfs_cid=VALID_API_CID,
            sent_energy_mwh=100,
            delivered_energy_mwh=98,
            settlement_micro_currency=49,
            logical_timestamp=1,
        )

    def test_success_metrics_come_from_status_one_receipt(self):
        adapter = BesuAdapter(
            contract_address="0xcontract", abi=[], web3=FakeWeb3(), account="0xaccount"
        )
        result = adapter.submit_batch(self.anchor())
        self.assertTrue(result.successful)
        self.assertEqual(result.gas_used, 54321)
        self.assertEqual(result.block_number, 9)
        self.assertIsNotNone(result.latency_ms)

    def test_unavailable_adapter_has_no_gas_or_latency(self):
        class OfflineWeb3(FakeWeb3):
            def is_connected(self):
                return False

        result = BesuAdapter(web3=OfflineWeb3()).submit_batch(self.anchor())
        self.assertEqual(result.status, "unavailable")
        self.assertIsNone(result.gas_used)
        self.assertIsNone(result.latency_ms)

    def test_private_key_path_signs_and_submits_raw_transaction(self):
        web3 = FakeSigningWeb3()
        adapter = BesuAdapter(
            contract_address="0xcontract",
            abi=[],
            web3=web3,
            private_key="01" * 32,
        )
        result = adapter.submit_batch(self.anchor())
        self.assertTrue(result.successful)
        self.assertTrue(web3.eth.account.signed)
        self.assertEqual(web3.eth.raw_sent, b"signed-transaction")

    def test_deploy_submit_and_query_adapter_paths(self):
        adapter = BesuAdapter(web3=FakeWeb3(), account="0xaccount")
        deployment = adapter.deploy([], "0x6000")
        self.assertTrue(deployment.successful)
        self.assertEqual(deployment.contract_address, "0xdeployed")
        self.assertEqual(adapter.query_batch("01" * 32), ("stored",))
        plan = PlanAnchor(
            interval_id="01" * 32,
            state_commitment="02" * 32,
            pv_forecast_commitment="03" * 32,
            ev_forecast_commitment="04" * 32,
            uncertainty_commitment="05" * 32,
            schedule_commitment="06" * 32,
            logical_timestamp=1,
        )
        self.assertTrue(adapter.submit_plan(plan).successful)
        self.assertEqual(adapter.query_plan("01" * 32), ("stored",))

    def test_compiler_is_real_or_explicitly_skipped(self):
        result = compile_solidity_contract(
            ROOT / "contracts" / "ForecastTradeAudit.sol", solc_version="0.8.24"
        )
        if result.status == "unavailable":
            self.skipTest(result.error)
        self.assertTrue(result.successful, result.error)
        self.assertTrue(result.bytecode.startswith("0x"))

    def test_contract_keeps_algorithms_off_chain(self):
        source = (ROOT / "contracts" / "ForecastTradeAudit.sol").read_text(encoding="utf-8")
        self.assertIn("function commitPlan", source)
        self.assertIn("function recordBatch", source)
        self.assertIn("sentEnergyMilliwattHours", source)
        self.assertNotIn("sentEnergyMWh", source)
        self.assertNotIn("estimated_gas", source)
        self.assertNotIn("loadFlow", source)

    def test_checked_in_qbft_genesis_supports_compiled_contracts(self):
        import json

        genesis = json.loads(
            (ROOT / "docker" / "besu" / "genesis.json").read_text(encoding="utf-8")
        )
        config = genesis["config"]
        self.assertEqual(config["chainId"], 1337)
        self.assertTrue(config["zeroBaseFee"])
        self.assertEqual(config["shanghaiTime"], 0)
        qbft = config["qbft"]
        self.assertEqual(qbft["blockperiodseconds"], 1)
        self.assertGreaterEqual(
            qbft["requesttimeoutseconds"], 2 * qbft["blockperiodseconds"]
        )
        self.assertEqual(len(bytes.fromhex(genesis["mixHash"].removeprefix("0x"))), 32)
        extra_data = bytes.fromhex(genesis["extraData"].removeprefix("0x"))
        self.assertEqual(len(extra_data), 124)
        self.assertTrue(extra_data.endswith(bytes.fromhex("c080c0")))
        for address in (
            "7e5f4552091a69125d5dfcb7b8c2659029395bdf",
            "2b5ad5c4795c026514f8317c7a215e218dccd6cf",
            "6813eb9362372eef6200f3b1dbc3f819671cba69",
            "1eff47bc3a10a45d4b230b5d10e37751fe6aa718",
        ):
            self.assertIn(bytes.fromhex(address), extra_data)

    @unittest.skipUnless(
        os.getenv("OBJECTIVE3_TEST_BESU") == "1",
        "real Besu integration disabled; set OBJECTIVE3_TEST_BESU=1 with QBFT running",
    )
    def test_real_besu_probe(self):
        adapter = BesuAdapter(os.getenv("OBJECTIVE3_BESU_RPC", "http://127.0.0.1:8545"))
        available, detail = adapter.probe()
        self.assertTrue(available, detail)

    @unittest.skipUnless(
        os.getenv("OBJECTIVE3_TEST_BESU") == "1",
        "real Besu integration disabled; set OBJECTIVE3_TEST_BESU=1 with QBFT running",
    )
    def test_real_besu_contract_deployment(self):
        compilation = compile_solidity_contract(
            ROOT / "contracts" / "ForecastTradeAudit.sol", solc_version="0.8.24"
        )
        self.assertTrue(compilation.successful, compilation.error)
        private_key = (
            ROOT / "docker" / "besu" / "keys" / "transaction.key"
        ).read_text(encoding="utf-8").strip()
        adapter = BesuAdapter(
            os.getenv("OBJECTIVE3_BESU_RPC", "http://127.0.0.1:8545"),
            private_key=private_key,
        )
        deployment = adapter.deploy(list(compilation.abi), compilation.bytecode)
        self.assertTrue(deployment.successful, deployment.error)
        self.assertIsNotNone(deployment.contract_address)


if __name__ == "__main__":
    unittest.main()
