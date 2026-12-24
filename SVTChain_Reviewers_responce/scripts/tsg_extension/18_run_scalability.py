#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
from _bootstrap import ROOT
from objective3.tsg_extension.common import config_root, extension_root, read_json
from objective3.tsg_extension.scalability import run_scalability
p=argparse.ArgumentParser(); p.add_argument("--output-dir",type=Path,default=extension_root()/"scalability"); p.add_argument("--smoke",action="store_true")
a=p.parse_args(); cfg=read_json(config_root()/"scalability.yaml")
if a.smoke:
    cfg={**cfg,"repetitions":1,"microgrid_study":{"microgrids":[5],"scenarios":10,"horizon":4},"scenario_study":{"microgrids":5,"scenarios":[10],"horizon":4},"horizon_study":{"microgrids":5,"scenarios":10,"horizon":[4]}}
result=run_scalability(config=cfg,output_dir=a.output_dir.resolve()); print(f"scalability_rows={len(result)} output={a.output_dir.resolve()}")
