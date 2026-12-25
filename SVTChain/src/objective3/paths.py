from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"

_result_override = os.environ.get("OBJECTIVE3_RESULTS_ROOT")
RESULTS = (
    Path(_result_override).expanduser().resolve()
    if _result_override
    else ROOT / "results"
)
INTERMEDIATE = RESULTS / "intermediate"
FINAL = RESULTS / "final"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
AUDIT = RESULTS / "audit"


def ensure_result_dirs() -> None:
    for path in (RESULTS, INTERMEDIATE, FINAL, FIGURES, TABLES, AUDIT):
        path.mkdir(parents=True, exist_ok=True)
