"""Small Kubo HTTP API adapter that never manufactures a CID."""

from __future__ import annotations

from dataclasses import dataclass
import base64
import binascii
import json
import re
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .canonical import canonical_bytes

_CID_V0 = re.compile(r"^Qm[1-9A-HJ-NP-Za-km-z]{44}$")
_CID_V1_BASE32 = re.compile(r"^b[a-z2-7]{20,}$")


class IPFSUnavailable(RuntimeError):
    """Raised only when a caller explicitly requires a live IPFS operation."""


@dataclass(frozen=True, slots=True)
class IPFSAddResult:
    status: str
    cid: str | None
    size_bytes: int
    elapsed_ms: float | None
    api_url: str
    error: str | None = None

    @property
    def available(self) -> bool:
        return self.status == "success" and self.cid is not None


@dataclass(frozen=True, slots=True)
class IPFSCatResult:
    status: str
    content: bytes | None
    elapsed_ms: float | None
    error: str | None = None


def is_valid_cid(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        if _CID_V0.fullmatch(value):
            alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
            number = 0
            for character in value:
                number = number * 58 + alphabet.index(character)
            decoded = number.to_bytes((number.bit_length() + 7) // 8, "big")
            leading_zeroes = len(value) - len(value.lstrip("1"))
            decoded = b"\x00" * leading_zeroes + decoded
            return len(decoded) == 34 and decoded[:2] == b"\x12\x20"
        if _CID_V1_BASE32.fullmatch(value):
            payload = value[1:].upper()
            payload += "=" * ((8 - len(payload) % 8) % 8)
            decoded = base64.b32decode(payload, casefold=True)

            def varint(position: int) -> tuple[int, int]:
                number = 0
                shift = 0
                while position < len(decoded) and shift <= 63:
                    byte = decoded[position]
                    position += 1
                    number |= (byte & 0x7F) << shift
                    if byte & 0x80 == 0:
                        return number, position
                    shift += 7
                raise ValueError("invalid CID varint")

            version, offset = varint(0)
            codec, offset = varint(offset)
            multihash_code, offset = varint(offset)
            digest_length, offset = varint(offset)
            return (
                version == 1
                and codec > 0
                and multihash_code > 0
                and digest_length > 0
                and len(decoded) - offset == digest_length
            )
    except (ValueError, IndexError, binascii.Error):
        return False
    return False


class IPFSClient:
    def __init__(
        self,
        api_url: str = "http://127.0.0.1:5001",
        *,
        timeout_seconds: float = 5.0,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._opener = opener

    def _endpoint(self, operation: str, **query: object) -> str:
        suffix = f"?{urlencode(query)}" if query else ""
        return f"{self.api_url}/api/v0/{operation}{suffix}"

    def version(self) -> tuple[bool, str]:
        request = Request(self._endpoint("version"), method="POST")
        try:
            with self._opener(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read())
            version = payload.get("Version")
            if not isinstance(version, str) or not version:
                return False, "IPFS API returned no Version"
            return True, version
        except (OSError, HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            return False, f"IPFS API unavailable: {exc}"

    def add_bytes(
        self,
        content: bytes,
        *,
        filename: str = "evidence.json",
        pin: bool = True,
        require: bool = False,
    ) -> IPFSAddResult:
        if not isinstance(content, bytes):
            raise TypeError("IPFS content must be bytes")
        boundary = "objective3-ipfs-boundary"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("ascii")
        request = Request(
            self._endpoint("add", pin=str(pin).lower(), **{"cid-version": 1}),
            data=body,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        start = time.perf_counter_ns()
        try:
            with self._opener(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            lines = [line for line in raw.splitlines() if line.strip()]
            payload = json.loads(lines[-1]) if lines else {}
            cid = payload.get("Hash")
            if not is_valid_cid(cid):
                raise ValueError("IPFS API did not return a valid CIDv0/CIDv1")
            return IPFSAddResult("success", cid, len(content), elapsed, self.api_url)
        except (OSError, HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            message = f"IPFS add unavailable/failed: {exc}"
            if require:
                raise IPFSUnavailable(message) from exc
            return IPFSAddResult(
                "unavailable", None, len(content), None, self.api_url, message
            )

    def add_json(
        self, value: Any, *, filename: str = "evidence.json", require: bool = False
    ) -> IPFSAddResult:
        return self.add_bytes(
            canonical_bytes(value), filename=filename, pin=True, require=require
        )

    def cat(self, cid: str, *, require: bool = False) -> IPFSCatResult:
        if not is_valid_cid(cid):
            raise ValueError("refusing to query a value that is not a valid CID")
        request = Request(self._endpoint("cat", arg=cid), method="POST")
        start = time.perf_counter_ns()
        try:
            with self._opener(request, timeout=self.timeout_seconds) as response:
                content = response.read()
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            return IPFSCatResult("success", content, elapsed)
        except (OSError, HTTPError, URLError, TimeoutError) as exc:
            message = f"IPFS cat unavailable/failed: {exc}"
            if require:
                raise IPFSUnavailable(message) from exc
            return IPFSCatResult("unavailable", None, None, message)
