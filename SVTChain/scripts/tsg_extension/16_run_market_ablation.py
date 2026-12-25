#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
from _bootstrap import ROOT
from objective3.tsg_extension.common import config_root, extension_root, parse_int_list, parse_str_list, read_json
from objective3.tsg_extension.market_ablation import run_market_ablation
cfg=read_json(config_root()/"market_ablation.yaml")
p=argparse.ArgumentParser(); p.add_argument("--seeds",default=",".join(map(str,cfg["seeds"]))); p.add_argument("--scenarios",default=",".join(cfg["stress_scenarios"])); p.add_argument("--days",type=int,default=int(cfg["evaluation_days"])); p.add_argument("--output-dir",type=Path,default=extension_root()/"market_ablation"); p.add_argument("--force",action="store_true")
a=p.parse_args(); result=run_market_ablation(seeds=parse_int_list(a.seeds),scenarios=parse_str_list(a.scenarios),days=a.days,output_dir=a.output_dir.resolve(),force=a.force); print(f"market_ablation_rows={len(result)} output={a.output_dir.resolve()}")
