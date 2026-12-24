import json
import os
import base64
import hashlib
import unittest
from urllib.error import URLError

from _bootstrap import ROOT  # noqa: F401
from objective3.blockchain.ipfs import IPFSClient, is_valid_cid

VALID_API_CID = "b" + base64.b32encode(
    b"\x01\x55\x12\x20" + hashlib.sha256(b"objective3-test-content").digest()
).decode("ascii").lower().rstrip("=")


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return self.payload


class IPFSClientTest(unittest.TestCase):
    def test_unavailable_api_returns_null_cid(self):
        def unavailable(*args, **kwargs):
            raise URLError("not running")

        result = IPFSClient(opener=unavailable).add_json({"schema_version": "1", "value": 1})
        self.assertEqual(result.status, "unavailable")
        self.assertIsNone(result.cid)
        self.assertIsNone(result.elapsed_ms)

    def test_cid_is_accepted_only_from_api_response(self):
        def api_response(*args, **kwargs):
            return FakeResponse(json.dumps({"Hash": VALID_API_CID}).encode())

        result = IPFSClient(opener=api_response).add_json({"schema_version": "1", "value": 1})
        self.assertTrue(result.available)
        self.assertEqual(result.cid, VALID_API_CID)
        self.assertTrue(is_valid_cid(result.cid))

    def test_invalid_hash_response_is_not_labelled_cid(self):
        def bad_response(*args, **kwargs):
            return FakeResponse(b'{"Hash":"0123456789abcdef"}')

        result = IPFSClient(opener=bad_response).add_json({"schema_version": "1", "value": 1})
        self.assertEqual(result.status, "unavailable")
        self.assertIsNone(result.cid)

    @unittest.skipUnless(
        os.getenv("OBJECTIVE3_TEST_IPFS") == "1",
        "real IPFS integration disabled; set OBJECTIVE3_TEST_IPFS=1 with Kubo running",
    )
    def test_real_kubo_add_and_cat(self):
        client = IPFSClient(os.getenv("OBJECTIVE3_IPFS_URL", "http://127.0.0.1:5001"))
        available, detail = client.version()
        self.assertTrue(available, detail)
        content = {"schema_version": "objective3-test/1", "value": 7}
        added = client.add_json(content, require=True)
        self.assertTrue(added.available)
        fetched = client.cat(added.cid, require=True)
        self.assertEqual(fetched.content, b'{"schema_version":"objective3-test/1","value":7}')


if __name__ == "__main__":
    unittest.main()
