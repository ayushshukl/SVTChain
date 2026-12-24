import unittest

from _bootstrap import ROOT  # noqa: F401
from objective3.blockchain.merkle import MerkleTree, benchmark_batch_sizes, verify_proof


class MerkleProofTest(unittest.TestCase):
    def test_every_proof_verifies_for_odd_leaf_count(self):
        records = [
            {"schema_version": "1", "sequence": index, "energy_mwh": index * 10}
            for index in range(5)
        ]
        tree = MerkleTree.from_records(records)
        for index, record in enumerate(records):
            self.assertTrue(tree.verify_record(record, index))
            self.assertTrue(verify_proof(record, tree.proof(index), tree.root_hex))

    def test_tampered_record_or_proof_fails(self):
        records = [{"schema_version": "1", "value": 1}, {"schema_version": "1", "value": 2}]
        tree = MerkleTree.from_records(records)
        self.assertFalse(tree.verify_record({"schema_version": "1", "value": 9}, 0))

    def test_single_leaf_and_benchmark_unavailable_gas(self):
        record = {"schema_version": "1", "value": 1}
        tree = MerkleTree.from_records([record])
        self.assertEqual(tree.proof(0), ())
        self.assertTrue(tree.verify_record(record, 0))
        metrics = benchmark_batch_sizes([record] * 60)
        self.assertEqual([row["actual_batch_size"] for row in metrics], [1, 5, 15, 60])
        self.assertTrue(all(row["gas_used"] is None for row in metrics))


if __name__ == "__main__":
    unittest.main()
