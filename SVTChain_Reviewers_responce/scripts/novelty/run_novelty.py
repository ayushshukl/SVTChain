#!/usr/bin/env python3
"""Orchestrate the separate DC-JPF-RMPC C8-C12 novelty pipeline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-root",type=Path,default=ROOT/"results_novelty")
    p.add_argument(
        "--config-root",
        type=Path,
        help="optional partial config-profile directory; missing files fall back to configs/",
    )
    p.add_argument("--clean-output",action="store_true")
    p.add_argument("--force",action="store_true")
    p.add_argument("--external",action="store_true",help="run C12 with real MQTT/IPFS/Besu")
    p.add_argument("--mqtt-host",default="127.0.0.1")
    p.add_argument("--mqtt-port",type=int,default=1883)
    p.add_argument("--ipfs-url",default="http://127.0.0.1:5001")
    p.add_argument("--besu-rpc",default="http://127.0.0.1:8545")
    p.add_argument("--besu-private-key-file",type=Path,default=ROOT/"docker"/"besu"/"keys"/"transaction.key")
    p.add_argument("--stress-days",type=int,default=2)
    p.add_argument("--stress-seeds",default="20260812,20260813,20260814,20260815,20260816")
    p.add_argument("--stress-max-scenarios",type=int)
    p.add_argument("--skip-stress",action="store_true")
    p.add_argument("--skip-tests",action="store_true")
    return p


def run(label: str, command: list[str], env: dict[str,str]) -> None:
    print(f"[{label}] RUN {' '.join(command)}",flush=True)
    completed=subprocess.run(command,cwd=ROOT,env=env,check=False)
    if completed.returncode:
        raise SystemExit(f"[{label}] FAILED returncode={completed.returncode}")
    print(f"[{label}] SUCCESS",flush=True)


def main() -> int:
    args=parser().parse_args()
    results=args.results_root.resolve()
    if results == (ROOT/"results").resolve():
        raise SystemExit("Novelty output must not overwrite the accepted baseline results directory")
    if args.clean_output and results.exists(): shutil.rmtree(results)
    results.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy(); env["OBJECTIVE3_RESULTS_ROOT"]=str(results)
    if args.config_root is not None:
        env["OBJECTIVE3_CONFIG_ROOT"] = str(args.config_root.resolve())
    if args.config_root is not None:
        config_root = args.config_root.resolve()
        if not config_root.is_dir():
            raise SystemExit(f"config profile directory does not exist: {config_root}")
        env["OBJECTIVE3_CONFIG_ROOT"] = str(config_root)
    python=sys.executable
    force=["--force"] if args.force else []
    run("03_probabilistic",[python,"scripts/novelty/03_train_probabilistic_forecasters.py",*force],env)
    run("04_probabilistic_eval",[python,"scripts/novelty/04_evaluate_probabilistic_forecasts.py"],env)
    run("06_risk_scheduler",[python,"scripts/novelty/06_run_risk_scheduler.py",*force],env)
    if args.external:
        c12=[
            python,"scripts/novelty/08_run_novelty_iot_testbed.py",
            "--transport","mqtt","--host",args.mqtt_host,"--port",str(args.mqtt_port),
            "--besu-rpc",args.besu_rpc,"--deploy-plan-contract","--require-plan-receipts",
            "--private-key-file",str(args.besu_private_key_file),
        ]
        run("08_C12_MQTT_Besu_plan",c12,env)
        deployment=json.loads((results/"audit"/"c12_contract_deployment.json").read_text(encoding="utf-8"))
        address=deployment.get("contract_address")
        if not address: raise SystemExit("C12 deployment did not produce a contract address")
        blockchain=[
            python,"scripts/10_run_blockchain.py",
            "--case","C12_RISK_DIGITAL_TESTBED",
            "--results-dir",str(results/"intermediate"/"c12_risk_digital_testbed"),
            "--prepared-evidence-output",str(results/"audit"/"novelty_interval_evidence.jsonl"),
            "--forecast-path",str(results/"intermediate"/"novelty_audit_forecasts.csv"),
            "--replay-output",str(results/"audit"/"novelty_audit_replay.csv"),
            "--plan-commitments",str(results/"audit"/"c12_plan_commitments.jsonl"),
            "--config-names",(
                "base,scenarios,forecasting,scheduler,market,network,iot,blockchain,"
                "probabilistic_forecasting,risk_scheduler,risk_market,novelty"
            ),
            "--batch-size","15","--ipfs-url",args.ipfs_url,"--besu-rpc",args.besu_rpc,
            "--contract-address",str(address),
            "--contract-abi",str(results/"audit"/"NoveltyForecastTradeAudit.json"),
            "--private-key-file",str(args.besu_private_key_file),
            "--output",str(results/"audit"/"novelty_blockchain_metrics.json"),
        ]
        run("10_C12_IPFS_Merkle_Besu",blockchain,env)
    if not args.skip_stress:
        stress=[
            python,"scripts/novelty/11_run_risk_stress_tests.py","--days",str(args.stress_days),
            "--seeds",args.stress_seeds,
        ]
        if args.force: stress.append("--force")
        if args.stress_max_scenarios is not None:
            stress.extend(["--max-scenarios",str(args.stress_max_scenarios)])
        run("11_risk_stress",stress,env)
        run("12_risk_statistics",[python,"scripts/novelty/12_run_risk_statistics.py"],env)
    if not args.skip_tests:
        run("tests",[python,"-m","pytest","-q"],env)
    run("14_novelty_report",[python,"scripts/novelty/14_generate_novelty_results.py"],env)
    status=results/"final"/"novelty_pipeline_status.json"
    print(status.read_text(encoding="utf-8") if status.is_file() else "novelty status file missing")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
