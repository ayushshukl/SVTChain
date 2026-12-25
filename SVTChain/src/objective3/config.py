from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_ROOT = ROOT / "configs"


def _candidate_paths(name: str) -> tuple[Path, ...]:
    filename = name if name.endswith(".yaml") else f"{name}.yaml"
    override = os.environ.get("OBJECTIVE3_CONFIG_ROOT")
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser().resolve() / filename)
    candidates.append(_DEFAULT_CONFIG_ROOT / filename)
    return tuple(candidates)


def config_path(name: str) -> Path:
    for path in _candidate_paths(name):
        if path.is_file():
            return path
    attempted = ", ".join(str(path) for path in _candidate_paths(name))
    raise FileNotFoundError(f"configuration {name!r} not found; attempted: {attempted}")


def load_config(name: str) -> dict[str, Any]:
    """Load JSON-compatible YAML, optionally from a partial profile directory.

    ``OBJECTIVE3_CONFIG_ROOT`` may point at a profile directory.  A missing
    profile file falls back to the repository ``configs`` directory, so smoke
    profiles only need to override values they intentionally change.
    """

    path = config_path(name)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"configuration {path} must contain a JSON object")
    return payload


def merged_config(*names: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in names:
        result[name.removesuffix(".yaml")] = load_config(name)
    return result


def config_hash(*names: str) -> str:
    payload = json.dumps(merged_config(*names), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
