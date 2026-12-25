"""Generate the exhaustive dataset inventory and human-readable audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from objective3.data.dataset_audit import write_dataset_audit  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=ROOT)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    inventory_path, report_path, inventory = write_dataset_audit(
        args.repository_root,
        inventory_path=args.inventory,
        report_path=args.report,
    )
    unusable = int(
        inventory["status"].isin(
            ["unusable", "unavailable_empty", "excluded_data_quality"]
        ).sum()
    )
    print(f"audited_files={len(inventory)}")
    print(f"unusable_or_empty_files={unusable}")
    print(f"inventory={inventory_path.resolve()}")
    print(f"report={report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
