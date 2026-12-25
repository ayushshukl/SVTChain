import math
import unittest

from _bootstrap import ROOT  # noqa: F401
from objective3.blockchain.canonical import (
    CanonicalizationError,
    canonical_bytes,
    canonical_hash,
    to_scaled_integer,
)


class CanonicalHashTest(unittest.TestCase):
    def test_key_order_does_not_change_hash(self):
        left = {"schema_version": "1", "energy_mwh": 1000, "id": "x"}
        right = {"id": "x", "energy_mwh": 1000, "schema_version": "1"}
        self.assertEqual(canonical_bytes(left), canonical_bytes(right))
        self.assertEqual(canonical_hash(left), canonical_hash(right))
        self.assertEqual(len(canonical_hash(left)), 64)

    def test_floats_nan_and_infinity_are_rejected(self):
        for value in (1.25, math.nan, math.inf, -math.inf):
            with self.assertRaises(CanonicalizationError):
                canonical_hash({"schema_version": "1", "value": value})

    def test_explicit_decimal_scaling(self):
        self.assertEqual(to_scaled_integer("1.234", scale=1000), 1234)
        with self.assertRaises(CanonicalizationError):
            to_scaled_integer(1.234, scale=1000)

    def test_audit_schema_version_can_be_required(self):
        with self.assertRaises(CanonicalizationError):
            canonical_bytes({"energy_mwh": 1}, require_schema_version=True)


if __name__ == "__main__":
    unittest.main()
