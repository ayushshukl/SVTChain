from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

from .paths import ROOT


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hash(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.as_posix()):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def command_version(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        text = (result.stdout or result.stderr).strip()
        return text.splitlines()[0] if text else None
    except (OSError, subprocess.SubprocessError):
        return None


def environment_report(seed: int) -> dict[str, object]:
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "statsmodels", "requests", "web3", "paho-mqtt"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    git_status = "UNAVAILABLE"
    try:
        git_result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        commit = git_result.stdout.strip() if git_result.returncode == 0 else None
        if commit:
            status_result = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            git_status = (
                "DIRTY" if status_result.returncode == 0 and status_result.stdout.strip() else "CLEAN"
            )
        else:
            git_status = "UNCOMMITTED_NO_HEAD"
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        "schema_version": "objective3.environment.v1",
        "python": sys.version,
        "python_executable": sys.executable,
        "os": platform.platform(),
        "packages": packages,
        "docker": command_version(["docker", "--version"]),
        "ipfs_kubo": command_version(["ipfs", "version"]),
        "besu": command_version(["besu", "--version"]),
        "solidity_compiler": command_version(["solc", "--version"]),
        "git_commit": commit,
        "git_worktree_status": git_status,
        "random_seed": seed,
    }


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
