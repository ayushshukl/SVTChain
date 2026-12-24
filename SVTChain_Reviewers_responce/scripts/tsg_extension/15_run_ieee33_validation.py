#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
from _bootstrap import ROOT
from objective3.tsg_extension.common import authoritative_root, config_root, extension_root, read_json
from objective3.tsg_extension.ieee33 import run_ieee33_replay
p=argparse.ArgumentParser(); p.add_argument("--output-dir",type=Path,default=extension_root()/"ieee33"); p.add_argument("--authoritative-root",type=Path,default=authoritative_root()); p.add_argument("--baseline-root",type=Path,default=ROOT/"results"/"intermediate"); p.add_argument("--smoke",action="store_true")
a=p.parse_args(); cfg=read_json(config_root()/"ieee33.yaml")
if a.smoke:
    cfg={**cfg,"cases":["C10_DC_JOINT_RISK_P2P"],"loading_scales":[0.5],"evaluation_days":1}
states,summary=run_ieee33_replay(config=cfg,output_dir=a.output_dir.resolve(),authoritative=a.authoritative_root.resolve(),baseline=a.baseline_root.resolve()); print(f"interval_rows={len(states)} summary_rows={len(summary)} output={a.output_dir.resolve()}")
