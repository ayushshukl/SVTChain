#!/usr/bin/env python3
"""Run reviewer-requested IoT-fault and imperfect-meter experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import ROOT

from objective3.reviewer_revision.iot_meter_robustness import run_revision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "reviewer_revision_iot_meter.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results_reviewer_revision" / "iot_meter",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_revision(config_path=args.config, output_dir=args.output_dir, root=ROOT)
    fault = result["fault_summary"]
    meter = result["meter_summary"]
    print(f"iot_fault_conditions={len(fault)}")
    print(f"meter_conditions={len(meter)}")
    print(f"output_dir={args.output_dir.resolve()}")
    print(
        "all_audit_integrity_100pct="
        f"{bool((fault['audit_integrity_pct'] == 100.0).all() and (meter['audit_integrity_pct'] == 100.0).all())}"
    )
    print(
        "all_accounting_invariants_pass="
        f"{bool((fault['energy_identity_failures'] == 0).all() and (fault['settlement_balance_failures'] == 0).all() and (meter['energy_identity_failures'] == 0).all() and (meter['settlement_balance_failures'] == 0).all())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
