"""Refit the original 20260812 probabilistic forecast inputs once for the corrected stress run."""
from pathlib import Path
import argparse
import runpy
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/novelty')]
from objective3.experiments import prepare_experiment
from objective3.novelty_experiments import train_probabilistic_forecasts, write_novelty_forecast_outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-stress',action='store_true',help='Also run the four corrected conditions for seed 20260812')
    args=parser.parse_args()
    t=time.monotonic()
    prepared=prepare_experiment(20260812)
    print('prepared',prepared.scenario.metadata['fingerprint_sha256'],time.monotonic()-t,flush=True)
    forecast=train_probabilistic_forecasts(prepared)
    print('trained',time.monotonic()-t,flush=True)
    dest=ROOT/'results_targeted/reference/intermediate'
    dest.mkdir(exist_ok=True,parents=True)
    write_novelty_forecast_outputs(forecast,dest)
    print('saved reference forecasts',time.monotonic()-t,flush=True)
    if args.run_stress:
        study=runpy.run_path(str(ROOT/'scripts/novelty/21_targeted_stress.py'))
        study['run_seed'](prepared,forecast)


if __name__=='__main__':
    main()
