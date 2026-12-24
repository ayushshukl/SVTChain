"""Independently verify October raw measurements, both cases and all C10 scenario draws."""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from check_r06 import demand, verify_metrics, verify_sources
from objective3.config import load_config,config_hash
from native_2020 import CFG,profile


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(directory):
    entries=pd.read_csv(directory/'manifest.csv')
    files={p.name for p in directory.iterdir() if p.is_file() and p.name!='manifest.csv'}
    demand(entries.relative_path.is_unique and set(entries.relative_path)==files,'untracked outputs')
    for r in entries.itertuples():
        p=directory/r.relative_path
        demand(sha(p)==r.sha256 and r.bytes==p.stat().st_size,p.name)
    print('Matched',len(entries),'output digests')
    meta=json.loads((directory/'metadata.json').read_text())
    cfg=load_config(CFG)
    demand(config_hash(CFG)==meta['config_sha256'],'configuration mismatch')
    for name,fields in profile(cfg).items():
        demand(json.loads((directory/'profile'/(name+'.yaml')).read_text())==fields,name+' mismatch')
    scenario=meta['scenario']
    demand(scenario['settings_file']==CFG and scenario['resolution_minutes']==30 and cfg['horizon_slots']==4,
           'study resolution changed')
    demand(scenario['calendar_bootstrap_used'] is False and scenario['overlap_count']==0,
           'unsupported cohort selection')
    demand(scenario['solar_location_verified'] and scenario['source_timing_verified']
           and not scenario['solar_interpolation'] and not scenario['physical_colocation_claim'],
           'source or scope mismatch')
    demand(sha(ROOT/scenario['solar_file'])==scenario['solar_file_sha256'],'solar snapshot mismatch')
    train=pd.read_csv(directory/'history_sessions.csv')
    scored=pd.read_csv(directory/'native_sessions.csv')
    cutoff=pd.Timestamp(cfg['window_start'],tz=cfg['zone'])
    demand(not set(train.session_id)&set(scored.session_id)
           and pd.to_datetime(train.source_departure,utc=True).max()<cutoff, 'leakage')
    demand(scored.session_id.nunique()==len(scored)==scenario['included_session_count']==14,
           'October denominator changed')
    demand(len(train)==scenario['history_included'] and len(scored)+len(pd.read_csv(directory/'scored_excluded.csv'))
           ==scenario['scored_candidates']==20,'candidate count mismatch')
    demand(len(pd.read_csv(directory/'native_pv.csv'))==1488,'incomplete calendar')
    verify_sources(directory,scenario)
    verify_metrics(directory,scenario)
    print('R06B passed. No interpolated solar values or shared history and test IDs.')

if __name__=='__main__':
    verify(ROOT/'results_targeted/native_2020')
