from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import ROOT  # noqa: F401

from objective3.reviewer_revision.synchronized_replay import (  # noqa: E402
    run_synchronized_replay,
    write_synchronized_replay_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the exploratory native-calendar ACN and solar replay."
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    artifacts = run_synchronized_replay(seed=args.seed)
    output = write_synchronized_replay_outputs(artifacts, args.output)
    print(output)


if __name__ == "__main__":
    main()

