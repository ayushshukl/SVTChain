#!/usr/bin/env python3
"""Capped-utility extension to the binding-network replay."""
from _bootstrap import ROOT
from objective3.reviewer_revision.network_service import run_chronology

if __name__ == "__main__":
    result = run_chronology(ROOT/"configs/targeted_network_service.yaml", ROOT/"results_targeted/network")
    print(result.to_string(index=False))
