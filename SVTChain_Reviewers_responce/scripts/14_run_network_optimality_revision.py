#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import ROOT
from objective3.reviewer_revision.network_optimality import (
    read_config,
    run_network_optimality_revision,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run initially-feasible binding-network and corrective-redispatch revision evidence."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "reviewer_revision_network.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results_reviewer_revision" / "network",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    raw, summary, trades = run_network_optimality_revision(
        config=read_config(config_path),
        output_dir=args.output_dir,
        config_path=config_path,
    )
    print(
        f"raw_rows={len(raw)} summary_rows={len(summary)} trade_rows={len(trades)} "
        f"output={args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
