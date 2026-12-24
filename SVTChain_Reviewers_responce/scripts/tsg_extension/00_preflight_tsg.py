#!/usr/bin/env python3
from __future__ import annotations
from _bootstrap import ROOT
from objective3.tsg_extension.common import authoritative_root, extension_root, require_authoritative_status

status=require_authoritative_status()
required=[
 ROOT/"docs"/"TSG_THEORETICAL_PROPERTIES.md",
 ROOT/"configs"/"tsg_extension"/"market_ablation.yaml",
 ROOT/"configs"/"tsg_extension"/"risk_pareto.yaml",
 ROOT/"configs"/"tsg_extension"/"ieee33.yaml",
 ROOT/"configs"/"tsg_extension"/"scalability.yaml",
 ROOT/"configs"/"tsg_extension"/"tamper.yaml",
]
missing=[str(p) for p in required if not p.is_file()]
if missing: raise SystemExit(f"TSG PREFLIGHT FAIL missing={missing}")
print("TSG EXTENSION PREFLIGHT: PASS")
print(f"authoritative_root={authoritative_root()}")
print(f"extension_root={extension_root()}")
print(f"baseline_pipeline={status['pipeline_status']} technical={status['passing_technical_gate_count']}/{status['technical_gate_count']}")
