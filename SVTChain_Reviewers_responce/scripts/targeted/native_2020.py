"""R06B paired replay at the native half-hour cadence of NSRDB station 206293."""
from pathlib import Path
import sys,os,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import pandas as pd, numpy as np
from objective3.config import load_config
from objective3.data.acn_loader import load_acn_sessions
from objective3.data.nsrdb_loader import load_nsrdb
from objective3.data.scenario_builder import Scenario, MICROGRID_IDS, scenario_fingerprint
from objective3.experiments import train_forecasts,run_matched_cases
from objective3.novelty_experiments import train_probabilistic_forecasts,run_novelty_cases
from objective3.paths import DATASETS
from objective3.reproducibility import seed_everything,sha256_file
from objective3.scheduling.baselines import uncontrolled_profile
from objective3.scheduling.state import align_sessions_to_control_grid,sessions_from_frame
from objective3.reviewer_revision.synchronized_replay import (
    NativeReplay, SynchronizedReplayArtifacts, assign_logical_zones, _native_pv_frame,
    write_synchronized_replay_outputs,
)
CFG='targeted_native_2020'
def profile(cfg):
    n=int(cfg['horizon_slots'])
    return {
      'base':{**load_config('base'),'slot_minutes':cfg['slot_minutes'],'horizon_slots':n,'evaluation_days':31,'mode':'verified_pasadena'},
      'forecasting':{**load_config('forecasting'),'ev_history_days':cfg['history_days'],
                    'scheduler_horizon_steps':list(range(1,n+1)),'reported_horizon_minutes':[30,60,120]},
      'probabilistic_forecasting':{**load_config('probabilistic_forecasting'),'pv_training_window_days':cfg['pv_training_window_days']},
    }

def build_inputs(cfg):
    tz=cfg['zone']; slot=cfg['slot_minutes'];seed=cfg['seed']
    seed_everything(seed)
    start,end,solar_start=[pd.Timestamp(cfg[key],tz=tz) for key in ('window_start','window_end_exclusive','solar_history_start')]
    ev_start=start-pd.Timedelta(days=cfg['history_days'])
    def times(left,right):return pd.date_range(left,right,freq=f'{slot}min',inclusive='left')
    timeline=times(start,end)
    s=load_nsrdb(DATASETS,mode=cfg['solar_mode'])
    md=s.attrs['raw_metadata']
    assert (str(md['Location ID']),md['Latitude'],md['Longitude'])==(cfg['solar_source_id'],cfg['solar_latitude'],cfg['solar_longitude'])
    assert int(md['Time Zone'])==int(md['Local Time Zone'])==cfg['solar_source_utc_offset_hours']
    assert s.timestamp.iloc[0].utcoffset()==pd.Timedelta(hours=int(md['Time Zone']))
    assert s.timestamp.is_unique and s.timestamp.diff().median()==pd.Timedelta(minutes=slot)
    source=Path(s.attrs['source_file'])
    caps={k:float(v) for k,v in load_config('scenarios')['pv_capacity_kw'].items()}
    pv,history_pv=[_native_pv_frame(s,t,caps) for t in (timeline,times(solar_start,start))]
    for f in [pv,history_pv]:
        f.attrs['provenance']='NSRDB embedded coordinates and fixed LST offset, GHI scaled by installed kW'
    sessions=load_acn_sessions(DATASETS)
    sessions=sessions[sessions.source_site.isin(cfg['source_sites'])].copy()
    assert sessions.session_id.is_unique
    prior=sessions[(sessions.arrival>=ev_start)&(sessions.departure<start)]
    scored=sessions[(sessions.arrival>=start)&(sessions.departure<=end)]
    assert not set(prior.session_id)&set(scored.session_id)
    hist,rejected=align_sessions_to_control_grid(assign_logical_zones(prior),slot)
    keep,excluded=align_sessions_to_control_grid(assign_logical_zones(scored),slot)
    assert keep.microgrid_id.nunique()==5 and len(hist)>0 and hist.source_departure.max()<start
    history_ev=uncontrolled_profile(sessions_from_frame(hist),times(ev_start,start),list(MICROGRID_IDS),slot)
    ev=uncontrolled_profile(sessions_from_frame(keep),timeline,list(MICROGRID_IDS),slot)
    meta={
        'scenario_id':cfg['scenario_id'],'seed':seed,'window_start':start.isoformat(),'window_end':end.isoformat(),
        'settings_file':CFG,'resolution_minutes':slot,'native_history_required':True,'calendar_bootstrap_used':False,
        'solar_location_verified':True,'source_timing_verified':True,'solar_file':source.relative_to(ROOT).as_posix(),
        'solar_location':s.attrs['location'],'solar_file_sha256':sha256_file(source),'solar_source_timezone':s.attrs['timezone'],
        'solar_interpolation':False,'solar_history_start':solar_start.isoformat(),'solar_end_exclusive':end.isoformat(),
        'local_timezone':tz,'ev_history_start':ev_start.isoformat(),'latest_raw_history_departure':hist.source_departure.max().isoformat(),
        'overlap_count':0,'history_candidates':len(prior),'history_included':len(hist),'scored_candidates':len(scored),
        'included_session_count':len(keep),'excluded_session_count':len(excluded),'requested_energy_kwh':float(keep.requested_energy_kwh.sum()),
        'requested_energy_basis':'ACN recorded delivery proxy','source_sites':cfg['source_sites'],
        'zone_assignment':'Temporal order round robin within each block. Five logical zones.',
        'operating_assumptions':'Only supplied charging traces are represented. No recorded event implies zero modeled load.',
        'pv_capacity_kw_by_mg':caps,'pv_measurement_scope':'NSRDB irradiance proxy scaled by capacity. No metered PV generation.',
        'physical_colocation_claim':False,'hardware_in_the_loop_claim':False,
        'figure_title':'October 2020 • ACN and NSRDB at native half-hour intervals',
        'experimental_status':'time_aligned_public_sources_geotagged_irradiance',
    }
    meta['fingerprint_sha256']=scenario_fingerprint(keep,pv,meta,ev)
    scene=Scenario(scenario_id=cfg['scenario_id'],seed=seed,start=start,end=end,resolution_minutes=slot,
                   sessions=keep.copy(),ev=ev.copy(),pv=pv.copy(),metadata=meta)
    return NativeReplay(scene,keep,excluded,timeline,ev,history_pv,history_ev,hist,rejected)

def main():
    cfg=load_config(CFG)
    dest=ROOT/'results_targeted/native_2020';dest.mkdir(exist_ok=True,parents=True)
    prof=dest/'profile';prof.mkdir(exist_ok=True)
    for k,v in profile(cfg).items():(prof/(k+'.yaml')).write_text(json.dumps(v,indent=2)+'\n')
    os.environ['OBJECTIVE3_CONFIG_ROOT']=str(prof)
    prep=build_inputs(cfg)
    print('Source checks',prep.scenario.metadata,flush=True)
    print('Train point models',flush=True)
    point=train_forecasts(prep,retain_bundles=False,isolated_workers=False)
    print('Train scenario inputs',flush=True)
    prob=train_probabilistic_forecasts(prep)
    print('Solve C4',flush=True)
    c4=run_matched_cases(prep,point,cases=('C4_PROPOSED',))
    print('Solve C10',flush=True)
    c10=run_novelty_cases(prep,prob,cases=('C10_DC_JOINT_RISK_P2P',))
    r=SynchronizedReplayArtifacts(prep,c4,c10,point.coverage,prob.coverage,point.selection,prob.selection,prob.conformal_calibration)
    write_synchronized_replay_outputs(r,dest)
    print('Completed',flush=True)
if __name__=='__main__':main()
