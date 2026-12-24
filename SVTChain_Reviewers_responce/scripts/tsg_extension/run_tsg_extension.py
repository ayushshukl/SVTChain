#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, subprocess, sys
from pathlib import Path
from _bootstrap import ROOT
p=argparse.ArgumentParser(); p.add_argument("--smoke",action="store_true"); p.add_argument("--force",action="store_true")
a=p.parse_args(); env=os.environ.copy(); env.setdefault("OBJECTIVE3_AUTHORITATIVE_ROOT",str(ROOT/"results_transaction_authoritative")); env.setdefault("OBJECTIVE3_TSG_RESULTS_ROOT",str(ROOT/"results_tsg_extension"))
final=Path(env["OBJECTIVE3_TSG_RESULTS_ROOT"])/"final"; final.mkdir(parents=True,exist_ok=True); (final/"TESTS_PASS.txt").unlink(missing_ok=True)
steps=[[sys.executable,"scripts/tsg_extension/00_preflight_tsg.py"]]
if a.smoke:
    steps += [[sys.executable,"scripts/tsg_extension/16_run_market_ablation.py","--seeds","20260812","--scenarios","normal","--days","1","--force"],
              [sys.executable,"scripts/tsg_extension/17_run_risk_pareto.py","--smoke","--force"],
              [sys.executable,"scripts/tsg_extension/15_run_ieee33_validation.py","--smoke"],
              [sys.executable,"scripts/tsg_extension/18_run_scalability.py","--smoke"],
              [sys.executable,"scripts/tsg_extension/19_run_tamper_experiments.py","--smoke"]]
else:
    steps += [[sys.executable,"scripts/tsg_extension/16_run_market_ablation.py"] + (["--force"] if a.force else []),
              [sys.executable,"scripts/tsg_extension/17_run_risk_pareto.py"] + (["--force"] if a.force else []),
              [sys.executable,"scripts/tsg_extension/15_run_ieee33_validation.py"],
              [sys.executable,"scripts/tsg_extension/18_run_scalability.py"],
              [sys.executable,"scripts/tsg_extension/19_run_tamper_experiments.py"]]
for command in steps:
    print("RUN",subprocess.list2cmdline(command),flush=True); completed=subprocess.run(command,cwd=ROOT,env=env)
    if completed.returncode: raise SystemExit(completed.returncode)
test=subprocess.run([sys.executable,"-m","pytest","-q","tests/tsg_extension"],cwd=ROOT,env=env)
if test.returncode: raise SystemExit(test.returncode)
(final/"TESTS_PASS.txt").write_text("TSG extension tests passed\n",encoding="utf-8")
report=subprocess.run([sys.executable,"scripts/tsg_extension/20_generate_tsg_results.py"],cwd=ROOT,env=env); raise SystemExit(report.returncode)
