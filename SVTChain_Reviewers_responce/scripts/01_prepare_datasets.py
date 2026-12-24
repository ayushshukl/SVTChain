"""Persist the exact causal, control-grid-aligned scored experiment inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from objective3.data.acn_loader import load_acn_sessions  # noqa: E402
from objective3.experiments import FORECAST_HISTORY_POLICY, prepare_experiment  # noqa: E402
from objective3.reproducibility import sha256_file  # noqa: E402


def _load_json_config(path: Path) -> dict:
    # Repository YAML files intentionally use the JSON subset of YAML, keeping
    # this data-preparation entry point independent of an optional YAML parser.
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    base = _load_json_config(ROOT / "configs" / "base.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "intermediate" / "prepared")
    parser.add_argument("--start", default="2019-01-01T00:00:00-08:00")
    parser.add_argument("--days", type=int, default=int(base["evaluation_days"]))
    parser.add_argument("--seed", type=int, default=int(base["project_seed"]))
    parser.add_argument("--resolution-minutes", type=int, default=int(base["slot_minutes"]))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repository = args.repository_root.resolve()
    if repository != ROOT.resolve():
        raise RuntimeError("--repository-root must identify this checked-out Objective 3 repository")
    base = _load_json_config(repository / "configs" / "base.yaml")
    start = pd.Timestamp(args.start)
    end = start + pd.Timedelta(days=args.days)

    sessions, issues = load_acn_sessions(repository / "datasets", return_issues=True)
    if args.resolution_minutes != 15:
        raise RuntimeError(
            "The locally available primary PV input is native 15-minute NSRDB. "
            "The acquired DOI 10.25984/2441306 Windsor file has one-minute raw "
            "rows but only five-minute-modal usable AC power, so a measured "
            "one-minute scored preparation remains pending external data."
        )
    configured_start = pd.Timestamp("2019-01-01T00:00:00-08:00")
    configured_end = configured_start + pd.Timedelta(days=int(base["evaluation_days"]))
    if start != configured_start or end != configured_end:
        raise RuntimeError(
            "the scored preparation window is fixed by the causal experiment policy; "
            "use the configured start/evaluation_days"
        )
    if args.resolution_minutes != int(base["slot_minutes"]):
        raise RuntimeError("prepared artifacts must use the configured control resolution")
    prepared = prepare_experiment(args.seed)
    scenario = prepared.scenario

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sessions.to_csv(output / "canonical_ev_sessions.csv", index=False, lineterminator="\n")
    scenario.sessions.to_csv(output / "scenario_sessions.csv", index=False, lineterminator="\n")
    scenario.ev.to_csv(output / "scenario_ev.csv", index=False, lineterminator="\n")
    scenario.pv.to_csv(output / "scenario_pv.csv", index=False, lineterminator="\n")
    prepared.excluded_sessions.to_csv(
        output / "excluded_control_grid_sessions.csv", index=False, lineterminator="\n"
    )
    (output / "scenario_metadata.json").write_text(
        json.dumps(scenario.metadata, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    artifact_paths = {
        name: output / name
        for name in (
            "canonical_ev_sessions.csv",
            "scenario_sessions.csv",
            "scenario_ev.csv",
            "scenario_pv.csv",
            "excluded_control_grid_sessions.csv",
            "scenario_metadata.json",
        )
    }
    (output / "prepared_artifact_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "objective3.prepared-artifacts.v2",
                "seed": int(args.seed),
                "scenario_id": scenario.scenario_id,
                "scenario_fingerprint_sha256": scenario.metadata["fingerprint_sha256"],
                "forecast_history_policy": FORECAST_HISTORY_POLICY,
                "included_session_count": len(prepared.sessions),
                "excluded_session_count": len(prepared.excluded_sessions),
                "files_sha256": {
                    name: sha256_file(path) for name, path in artifact_paths.items()
                },
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"canonical_sessions={len(sessions)}")
    print(f"unusable_acn_traces={len(issues)}")
    print(f"scenario_sessions={len(scenario.sessions)}")
    print(f"excluded_control_grid_sessions={len(prepared.excluded_sessions)}")
    print(f"scenario_requested_energy_kwh={scenario.metadata['requested_energy_kwh']:.9f}")
    print(f"scenario_fingerprint_sha256={scenario.metadata['fingerprint_sha256']}")
    print(f"output_dir={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
