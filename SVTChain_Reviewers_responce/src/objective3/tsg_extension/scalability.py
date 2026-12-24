from __future__ import annotations

from datetime import timezone
from pathlib import Path
import tracemalloc
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from objective3.scheduling.risk_optimizer import RiskHorizonInputs, solve_scenario_cvar_lp
from objective3.scheduling.state import EVSession

from .common import write_json


def _counts(S:int,M:int,H:int,J:int)->dict[str,int]:
    variables=S*J*H+6*S*M*H+S*J+1+S+1+2*J
    equalities=S*(2*M*H+H)+(S-1)*(J+6*M)+J
    inequalities=S*(M*H+2*J+1)
    # Exact-ish nonzero accounting for the implemented sparse row construction.
    nnz_eq=S*(J*H+6*M*H+2*M*H+2*M*H)+(S-1)*(2*J+12*M)+3*J
    nnz_ub=S*(2*M*H+J*H+J*(H+1)+(J+3*M*H+2))
    return {"variables":variables,"equalities":equalities,"inequalities":inequalities,"estimated_sparse_nonzeros":nnz_eq+nnz_ub}


def _inputs(M:int,S:int,H:int,sessions_per_mg:int,seed:int)->RiskHorizonInputs:
    rng=np.random.default_rng(seed)
    origin=pd.Timestamp("2026-01-01T12:00:00Z")
    mgs=[f"MG{i+1}" for i in range(M)]
    sessions=[]
    for m,mg in enumerate(mgs):
        for j in range(sessions_per_mg):
            requested=2.0+0.4*(j%3)
            sessions.append(EVSession(
                session_id=f"{mg}_EV{j+1}",microgrid_id=mg,
                arrival=origin-pd.Timedelta(minutes=15),departure=origin+pd.Timedelta(hours=4),
                requested_energy_kwh=requested,observed_delivered_energy_kwh=requested,
                max_charging_kw=7.2,timezone="UTC",source_file="synthetic_scalability",
            ))
    k=np.arange(H)[None,None,:]
    base_pv=np.maximum(0.0,8.0*np.sin((k+1)/(H+1)*np.pi))
    pv=np.repeat(base_pv,S*M,axis=0).reshape(S,M,H)
    pv=np.clip(pv*(1+rng.normal(0,0.08,size=(S,M,H))),0,None)
    ev=np.clip(rng.normal(0.8,0.2,size=(S,M,H)),0,None)
    # The current measured state is common across scenarios.  Only future
    # horizon slots differ; otherwise exact first-stage nonanticipativity
    # would correctly make the synthetic benchmark infeasible.
    pv[:, :, 0] = pv[0, :, 0]
    ev[:, :, 0] = ev[0, :, 0]
    probs=np.full(S,1/S)
    price=np.linspace(0.12,0.28,H)
    return RiskHorizonInputs(
        origin=origin,slot_minutes=15,horizon_slots=H,microgrids=mgs,active_sessions=sessions,
        pv_scenarios_kw=pv,future_ev_scenarios_kw=ev,scenario_probabilities=probs,price_per_kwh=price,
        grid_limit_kw=100.0,exchange_limit_kw=100.0,cvar_alpha=0.95,cvar_weight=0.25,
        solver_time_limit_seconds=60.0,
    )


def run_scalability(*, config:dict[str,Any], output_dir:Path)->pd.DataFrame:
    output_dir.mkdir(parents=True,exist_ok=True)
    studies=[]
    mg=config["microgrid_study"]
    studies += [("microgrids",int(M),int(mg["scenarios"]),int(mg["horizon"])) for M in mg["microgrids"]]
    sc=config["scenario_study"]
    studies += [("scenarios",int(sc["microgrids"]),int(S),int(sc["horizon"])) for S in sc["scenarios"]]
    hz=config["horizon_study"]
    studies += [("horizon",int(hz["microgrids"]),int(hz["scenarios"]),int(H)) for H in hz["horizon"]]
    rows=[]
    for study,M,S,H in studies:
        for rep in range(int(config["repetitions"])):
            inputs=_inputs(M,S,H,int(config["sessions_per_microgrid"]),int(config["seed"])+rep)
            tracemalloc.start(); started=perf_counter()
            solution=solve_scenario_cvar_lp(inputs)
            elapsed=(perf_counter()-started)*1000.0
            _current,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
            counts=_counts(S,M,H,len(inputs.active_sessions))
            rows.append({
                "study":study,"microgrids":M,"scenarios":S,"horizon":H,"active_sessions":len(inputs.active_sessions),
                "repetition":rep,"success":solution.success,"status":solution.status,
                "solver_reported_runtime_ms":solution.runtime_ms,"wall_runtime_ms":elapsed,"python_peak_memory_mb":peak/1024**2,
                **counts,
            })
            print(f"study={study} M={M} S={S} H={H} rep={rep} success={solution.success} runtime_ms={elapsed:.3f}")
    raw=pd.DataFrame(rows)
    raw.to_csv(output_dir/"scalability_raw.csv",index=False)
    summary=(raw.groupby(["study","microgrids","scenarios","horizon"],as_index=False)
             .agg(runs=("success","size"),successful_runs=("success","sum"),runtime_mean_ms=("wall_runtime_ms","mean"),
                  runtime_p95_ms=("wall_runtime_ms",lambda x:float(x.quantile(0.95))),runtime_max_ms=("wall_runtime_ms","max"),
                  peak_memory_max_mb=("python_peak_memory_mb","max"),variables=("variables","max"),equalities=("equalities","max"),
                  inequalities=("inequalities","max"),estimated_sparse_nonzeros=("estimated_sparse_nonzeros","max")))
    summary["control_interval_gate_pass"] = summary["runtime_p95_ms"] < float(config["runtime_gate_seconds"])*1000.0
    summary["strong_10pct_target_pass"] = summary["runtime_p95_ms"] < float(config["strong_runtime_target_seconds"])*1000.0
    summary.to_csv(output_dir/"scalability_summary.csv",index=False)
    write_json(output_dir/"scalability_metadata.json",{"schema_version":"objective3.tsg-scalability-summary.v1","raw_rows":len(raw),"summary_rows":len(summary)})
    return summary
