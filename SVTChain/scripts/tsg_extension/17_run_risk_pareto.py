#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
from _bootstrap import ROOT
from objective3.tsg_extension.common import authoritative_root, config_root, extension_root, read_json
from objective3.tsg_extension.risk_pareto import run_risk_pareto
p=argparse.ArgumentParser(); p.add_argument("--output-dir",type=Path,default=extension_root()/"risk_pareto"); p.add_argument("--authoritative-root",type=Path,default=authoritative_root()); p.add_argument("--force",action="store_true"); p.add_argument("--smoke",action="store_true")
a=p.parse_args(); cfg=read_json(config_root()/"risk_pareto.yaml")
if a.smoke:
    ref=dict(cfg["reference"]); cfg={**cfg,"cvar_weights":[ref["cvar_weight"]],"cvar_alphas":[ref["cvar_alpha"]],"scenario_counts":[ref["scenario_count"]]}
result=run_risk_pareto(config=cfg,output_dir=a.output_dir.resolve(),authoritative=a.authoritative_root.resolve(),force=a.force); print(f"pareto_rows={len(result)} output={a.output_dir.resolve()}")
