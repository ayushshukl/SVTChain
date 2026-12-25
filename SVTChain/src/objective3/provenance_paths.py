"""Resolve archived path references and verify original bytes after a naming migration.

Current files are always digest-checked before reconstructing historical source bytes.
No historical input or result is manufactured when it is absent from this distribution.
"""
from __future__ import annotations

import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def _ledger():
    path = ROOT / "docs/reproducibility/path_migration.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    old = {row["original_path"]: row for row in data["files"]}
    new = {row["current_path"]: row for row in data["files"]}
    return data, old, new


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if p.is_file():
        return p
    try:
        relative = p.relative_to(ROOT).as_posix()
    except ValueError:
        return p
    data, old, _ = _ledger()
    if relative in old:
        return ROOT / old[relative]["current_path"]
    for before, after in data["path_replacements"]:
        relative = relative.replace(before, after)
    return ROOT / relative


def historical_relative_path(path: str | Path) -> str:
    p = resolve_path(path)
    relative = p.relative_to(ROOT).as_posix()
    _, _, new = _ledger()
    return new.get(relative, {}).get("original_path", relative)


def historical_bytes(path: str | Path) -> bytes:
    p = resolve_path(path)
    relative = p.relative_to(ROOT).as_posix()
    _, _, new = _ledger()
    current = p.read_bytes()
    row = new.get(relative)
    if not row:
        return current
    if _sha(current) != row["current_sha256"]:
        raise ValueError(f"Current file differs from migrated release: {relative}")
    if row["current_sha256"] == row["original_sha256"]:
        return current
    if "reverse_patch" not in row:
        raise ValueError(f"No historical source reconstruction for {relative}")
    for edit in reversed(row["reverse_patch"]):
        current = (current[:edit["start"]] + base64.b64decode(edit["old_b64"])
                   + current[edit["end"]:])
    if _sha(current) != row["original_sha256"]:
        raise ValueError(f"Historical source digest mismatch: {relative}")
    return current


def matches_archived_sha256(path: str | Path, expected: str) -> bool:
    p = resolve_path(path)
    if not p.is_file():
        return False
    if _sha(p.read_bytes()) == expected:
        return True
    try:
        return _sha(historical_bytes(p)) == expected
    except (ValueError, OSError):
        return False


def archived_config_hash_matches(name: str, expected: str) -> bool:
    from objective3.config import config_hash, config_path
    if config_hash(name) == expected:
        return True
    path = config_path(name)
    # An external override cannot borrow the released configuration's provenance.
    try:
        old_name = Path(historical_relative_path(path)).stem
        old_value = json.loads(historical_bytes(path))
    except (ValueError, OSError):
        return False
    payload = json.dumps({old_name: old_value}, sort_keys=True, separators=(",", ":"))
    return _sha(payload.encode("utf-8")) == expected
