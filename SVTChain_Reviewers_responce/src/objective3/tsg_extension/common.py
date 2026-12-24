from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def authoritative_root() -> Path:
    return Path(os.environ.get(
        "OBJECTIVE3_AUTHORITATIVE_ROOT",
        ROOT / "results_transaction_authoritative",
    )).expanduser().resolve()


def extension_root() -> Path:
    return Path(os.environ.get(
        "OBJECTIVE3_TSG_RESULTS_ROOT",
        ROOT / "results_tsg_extension",
    )).expanduser().resolve()


def config_root() -> Path:
    return ROOT / "configs" / "tsg_extension"


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return data


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_int_list(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not result:
        raise ValueError("at least one integer is required")
    return list(dict.fromkeys(result))


def parse_str_list(value: str) -> list[str]:
    result = [item.strip() for item in value.split(",") if item.strip()]
    if not result:
        raise ValueError("at least one value is required")
    return list(dict.fromkeys(result))


def require_authoritative_status(root: Path | None = None) -> dict[str, Any]:
    base = root or authoritative_root()
    path = base / "final" / "novelty_pipeline_status.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    status = read_json(path)
    required = {
        "pipeline_status": "SUCCESS",
        "profile_classification": "FULL_RESEARCH_PROFILE",
        "technical_gate_count": 16,
        "passing_technical_gate_count": 16,
    }
    failed = {k: (status.get(k), v) for k, v in required.items() if status.get(k) != v}
    if failed:
        raise RuntimeError(f"authoritative Objective 3 evidence is not frozen-successful: {failed}")
    return status


def find_csv_with_columns(root: Path, required: set[str], case: str | None = None) -> Path:
    matches: list[Path] = []
    for path in root.rglob("*.csv"):
        try:
            header = pd.read_csv(path, nrows=0)
        except Exception:
            continue
        if not required.issubset(set(header.columns)):
            continue
        if case is not None:
            found = False
            try:
                for chunk in pd.read_csv(path, usecols=["case"], chunksize=100_000, low_memory=False):
                    if chunk["case"].astype(str).eq(case).any():
                        found = True
                        break
            except Exception:
                continue
            if not found:
                continue
        matches.append(path)
    if len(matches) != 1:
        raise RuntimeError(f"expected one CSV under {root} with {sorted(required)} case={case}; found={matches}")
    return matches[0]


@contextmanager
def temporary_config_profile(overrides: dict[str, dict[str, Any]], parent: Path) -> Iterator[Path]:
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="profile_", dir=parent))
    try:
        for name, payload in overrides.items():
            filename = name if name.endswith(".yaml") else f"{name}.yaml"
            write_json(directory / filename, payload)
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
