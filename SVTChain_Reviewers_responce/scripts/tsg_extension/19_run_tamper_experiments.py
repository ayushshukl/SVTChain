#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
from _bootstrap import ROOT
from objective3.tsg_extension.common import authoritative_root, config_root, extension_root, read_json
from objective3.tsg_extension.tamper import run_tamper_experiments
p=argparse.ArgumentParser(); p.add_argument("--output-dir",type=Path,default=extension_root()/"tamper"); p.add_argument("--authoritative-root",type=Path,default=authoritative_root()); p.add_argument("--smoke",action="store_true")
a=p.parse_args(); cfg=read_json(config_root()/"tamper.yaml")
if a.smoke: cfg={**cfg,"record_trials_per_attack":10,"merkle_batch_limit":2}
result=run_tamper_experiments(config=cfg,output_dir=a.output_dir.resolve(),authoritative=a.authoritative_root.resolve()); print(f"tamper_rows={len(result)} output={a.output_dir.resolve()}")
