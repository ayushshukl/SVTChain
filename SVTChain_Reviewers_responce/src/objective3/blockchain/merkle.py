"""Domain-separated deterministic Merkle trees and inclusion proofs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Iterable, Sequence

from .canonical import canonical_bytes

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


def _ensure_digest(value: str | bytes) -> bytes:
    if isinstance(value, str):
        if len(value) != 64:
            raise ValueError("digest must contain 64 hexadecimal characters")
        try:
            raw = bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError("digest must be hexadecimal") from exc
    else:
        raw = bytes(value)
    if len(raw) != 32:
        raise ValueError("digest must be 32 bytes")
    return raw


def leaf_hash(record: Any) -> str:
    return hashlib.sha256(LEAF_PREFIX + canonical_bytes(record)).hexdigest()


def _parent(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


@dataclass(frozen=True, slots=True)
class MerkleProofStep:
    sibling_hash: str
    sibling_side: str

    def __post_init__(self) -> None:
        _ensure_digest(self.sibling_hash)
        if self.sibling_side not in {"left", "right"}:
            raise ValueError("sibling_side must be 'left' or 'right'")

    def to_dict(self) -> dict[str, str]:
        return {"sibling_hash": self.sibling_hash, "sibling_side": self.sibling_side}


class MerkleTree:
    """Binary tree; an unpaired node is duplicated at each level."""

    def __init__(self, leaf_hashes: Sequence[str | bytes]) -> None:
        if not leaf_hashes:
            raise ValueError("a Merkle tree requires at least one leaf")
        first_level = tuple(_ensure_digest(item) for item in leaf_hashes)
        levels: list[tuple[bytes, ...]] = [first_level]
        level = first_level
        while len(level) > 1:
            parents = []
            for index in range(0, len(level), 2):
                left = level[index]
                right = level[index + 1] if index + 1 < len(level) else left
                parents.append(_parent(left, right))
            level = tuple(parents)
            levels.append(level)
        self._levels = tuple(levels)

    @classmethod
    def from_records(cls, records: Iterable[Any]) -> "MerkleTree":
        return cls([leaf_hash(record) for record in records])

    @property
    def root_hex(self) -> str:
        return self._levels[-1][0].hex()

    @property
    def root(self) -> str:
        return self.root_hex

    @property
    def leaf_count(self) -> int:
        return len(self._levels[0])

    @property
    def leaf_hashes(self) -> tuple[str, ...]:
        return tuple(value.hex() for value in self._levels[0])

    def proof(self, index: int) -> tuple[MerkleProofStep, ...]:
        if index < 0 or index >= self.leaf_count:
            raise IndexError("leaf index is outside the tree")
        proof: list[MerkleProofStep] = []
        position = index
        for level in self._levels[:-1]:
            if position % 2:
                sibling_index = position - 1
                side = "left"
            else:
                sibling_index = position + 1 if position + 1 < len(level) else position
                side = "right"
            proof.append(MerkleProofStep(level[sibling_index].hex(), side))
            position //= 2
        return tuple(proof)

    def verify_record(self, record: Any, index: int) -> bool:
        return verify_proof(record, self.proof(index), self.root_hex)


def verify_proof(
    record: Any,
    proof: Iterable[MerkleProofStep | dict[str, str]],
    expected_root: str | bytes,
    *,
    prehashed_leaf: bool = False,
) -> bool:
    current = _ensure_digest(record) if prehashed_leaf else bytes.fromhex(leaf_hash(record))
    try:
        for raw_step in proof:
            step = raw_step if isinstance(raw_step, MerkleProofStep) else MerkleProofStep(**raw_step)
            sibling = _ensure_digest(step.sibling_hash)
            current = (
                _parent(sibling, current)
                if step.sibling_side == "left"
                else _parent(current, sibling)
            )
        return current == _ensure_digest(expected_root)
    except (TypeError, ValueError):
        return False


def merkle_root(records: Iterable[Any]) -> str:
    return MerkleTree.from_records(records).root_hex


def generate_proof(records: Sequence[Any], index: int) -> tuple[MerkleProofStep, ...]:
    return MerkleTree.from_records(records).proof(index)


def benchmark_batch_sizes(
    records: Sequence[Any], batch_sizes: Sequence[int] = (1, 5, 15, 60)
) -> list[dict[str, int | float | str | None]]:
    """Measure local tree/proof work; blockchain fields remain unavailable."""

    output: list[dict[str, int | float | str | None]] = []
    for requested_size in batch_sizes:
        if requested_size <= 0:
            raise ValueError("batch sizes must be positive")
        batch = list(records[:requested_size])
        if not batch:
            continue
        build_start = time.perf_counter_ns()
        tree = MerkleTree.from_records(batch)
        build_ns = time.perf_counter_ns() - build_start
        verify_start = time.perf_counter_ns()
        verified = all(tree.verify_record(record, index) for index, record in enumerate(batch))
        verify_ns = time.perf_counter_ns() - verify_start
        output.append(
            {
                "requested_batch_size": requested_size,
                "actual_batch_size": len(batch),
                "merkle_root": tree.root_hex,
                "build_time_ns": build_ns,
                "verification_time_ns": verify_ns,
                "proofs_verified": verified,
                "gas_used": None,
                "blockchain_latency_ms": None,
                "blockchain_metrics_status": "unavailable_until_successful_besu_receipt",
            }
        )
    return output
