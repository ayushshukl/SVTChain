"""Verify or regenerate the focused repository SHA-256 manifest."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "MANIFEST.sha256"


def package_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path == MANIFEST:
            continue
        relative_parts = path.relative_to(ROOT).parts
        if any(part in {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"} for part in relative_parts) or path.suffix in {".pyc", ".pyo"}:
            continue
        files.append(path)
    return sorted(files, key=lambda item: item.relative_to(ROOT).as_posix())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest() -> None:
    lines = [
        f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}"
        for path in package_files()
    ]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {MANIFEST.name}: {len(lines)} files")


def read_manifest() -> dict[str, str]:
    if not MANIFEST.is_file():
        raise SystemExit(f"Missing {MANIFEST.name}; obtain an unmodified package.")
    expected: dict[str, str] = {}
    for number, raw in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            digest, relative = raw.split("  ", 1)
        except ValueError as exc:
            raise SystemExit(f"Malformed manifest line {number}") from exc
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise SystemExit(f"Invalid digest on manifest line {number}")
        if relative in expected:
            raise SystemExit(f"Duplicate manifest path: {relative}")
        expected[relative] = digest
    return expected


def verify() -> None:
    expected = read_manifest()
    actual_paths = {
        path.relative_to(ROOT).as_posix(): path for path in package_files()
    }
    missing = sorted(set(expected) - set(actual_paths))
    unexpected = sorted(set(actual_paths) - set(expected))
    changed = sorted(
        relative
        for relative in set(expected) & set(actual_paths)
        if sha256(actual_paths[relative]) != expected[relative]
    )
    if missing or unexpected or changed:
        if missing:
            print("Missing files:")
            print("\n".join(f"  {path}" for path in missing))
        if unexpected:
            print("Unexpected files:")
            print("\n".join(f"  {path}" for path in unexpected))
        if changed:
            print("Digest mismatches:")
            print("\n".join(f"  {path}" for path in changed))
        raise SystemExit(1)
    print(f"PASS: {len(expected)} files match {MANIFEST.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Regenerate MANIFEST.sha256 for the package author.",
    )
    args = parser.parse_args()
    if args.write_manifest:
        write_manifest()
    else:
        verify()


if __name__ == "__main__":
    main()
