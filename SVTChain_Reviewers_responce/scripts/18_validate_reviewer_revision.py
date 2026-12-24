#!/usr/bin/env python3
"""Validate all reviewer-requested evidence and emit the claim registry."""
from __future__ import annotations

import argparse
import json

from _bootstrap import ROOT  # noqa: F401

from objective3.reviewer_revision.revision_reporting import (
    load_validation_config,
    write_revision_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/reviewer_revision.yaml",
        help="Repository-relative or absolute validation configuration.",
    )
    args = parser.parse_args()
    summary = write_revision_report(load_validation_config(args.config))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
