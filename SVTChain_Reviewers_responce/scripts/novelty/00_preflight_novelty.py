#!/usr/bin/env python3
"""Fail-fast validation for the complete DC-JPF-RMPC novelty supplement."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from _bootstrap import ROOT


REQUIRED_FILES = (
    "configs/novelty.yaml",
    "configs/probabilistic_forecasting.yaml",
    "configs/risk_scheduler.yaml",
    "configs/risk_market.yaml",
    "configs/profiles/novelty_smoke/base.yaml",
    "configs/profiles/novelty_smoke/forecasting.yaml",
    "configs/profiles/novelty_smoke/novelty.yaml",
    "configs/profiles/novelty_smoke/probabilistic_forecasting.yaml",
    "configs/profiles/novelty_smoke/risk_scheduler.yaml",
    "configs/profiles/novelty_smoke/risk_market.yaml",
    "scripts/novelty/03_train_probabilistic_forecasters.py",
    "scripts/novelty/04_evaluate_probabilistic_forecasts.py",
    "scripts/novelty/06_run_risk_scheduler.py",
    "scripts/novelty/08_run_novelty_iot_testbed.py",
    "scripts/novelty/11_run_risk_stress_tests.py",
    "scripts/novelty/12_run_risk_statistics.py",
    "scripts/novelty/14_generate_novelty_results.py",
    "scripts/novelty/run_novelty.py",
    "scripts/novelty/run_novelty_smoke.ps1",
    "scripts/novelty/run_complete_novelty_external.ps1",
    "src/objective3/novelty_experiments.py",
    "src/objective3/forecasting/probabilistic.py",
    "src/objective3/forecasting/structured_ev.py",
    "src/objective3/forecasting/structured_ev_demand.py",
    "src/objective3/forecasting/decision_focused.py",
    "src/objective3/uncertainty/conformal.py",
    "src/objective3/uncertainty/scenario_generator.py",
    "src/objective3/scheduling/risk_optimizer.py",
    "src/objective3/scheduling/terminal_feasibility.py",
    "src/objective3/market/confidence_roles.py",
    "src/objective3/market/mpc_consistent.py",
    "src/objective3/evaluation/novelty_gates.py",
    "tests/test_novelty_probabilistic.py",
    "tests/test_novelty_risk_optimizer.py",
    "tests/test_novelty_market.py",
    "tests/test_novelty_case_integration.py",
    "tests/test_novelty_gateway_commitment.py",
    "tests/test_novelty_structured_ev_demand.py",
    "tests/test_novelty_config_profile.py",
    "tests/test_novelty_acceptance_gates.py",
    "tests/test_novelty_scenario_hash.py",
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=ROOT / "results_novelty")
    p.add_argument("--config-root", type=Path)
    return p


def main() -> int:
    args = parser().parse_args()
    missing = [name for name in REQUIRED_FILES if not (ROOT / name).is_file()]
    if missing:
        print("NOVELTY PREFLIGHT: FAIL", file=sys.stderr)
        for name in missing:
            print(f"  missing: {name}", file=sys.stderr)
        return 2

    from objective3.config import load_config
    from objective3.forecasting.model_registry import (
        create_event_classifier,
        create_quantile_model,
    )
    import objective3.novelty_experiments as novelty_experiments

    if args.results_root.resolve() == (ROOT / "results").resolve():
        raise SystemExit("novelty results root must not be the accepted baseline results directory")
    for name in ("novelty", "probabilistic_forecasting", "risk_scheduler", "risk_market"):
        payload = load_config(name)
        if not isinstance(payload, dict) or not payload.get("schema_version"):
            raise SystemExit(f"invalid novelty config: {name}")
    create_quantile_model("gradient_boosting_quantile", 0.5, 1)
    create_event_classifier("logistic_regression", 1)
    if len(novelty_experiments.NOVELTY_CASE_NAMES) != 5:
        raise SystemExit("C8-C12 novelty case registry is incomplete")
    print("NOVELTY PREFLIGHT: PASS")
    print(f"repository={ROOT}")
    print(f"results_root={args.results_root.resolve()}")
    print("cases=" + ",".join(novelty_experiments.NOVELTY_CASE_NAMES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
