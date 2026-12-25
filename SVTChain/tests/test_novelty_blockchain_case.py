from __future__ import annotations

import importlib.util
from pathlib import Path


def _module():
    path = Path("scripts/10_run_blockchain.py").resolve()
    spec = importlib.util.spec_from_file_location("objective3_blockchain_entrypoint_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_c12_is_a_plan_linked_digital_evidence_case():
    module = _module()
    assert "C7_FULL_DIGITAL_TESTBED" in module.DIGITAL_TESTBED_CASES
    assert "C12_RISK_DIGITAL_TESTBED" in module.DIGITAL_TESTBED_CASES
    digest = module._resolved_config_hash(
        "base,scenarios,forecasting,scheduler,market,network,iot,blockchain,"
        "probabilistic_forecasting,risk_scheduler,risk_market,novelty"
    )
    assert len(digest) == 64
