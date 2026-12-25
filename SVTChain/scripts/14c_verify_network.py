#!/usr/bin/env python3
"""Independent radial backward/forward validation and reaggregation of network tables."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
from math import sqrt, acos, tan
import pandas as pd
from _bootstrap import ROOT
from objective3.provenance_paths import matches_archived_sha256
from objective3.validation.network_optimality import _build_network, _base_state

PAPER = ROOT / "results_validation/network"
CHRONO = ROOT / "results_targeted/network"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(condition, desc):
    if not condition:
        raise RuntimeError(desc)


def sweep(net, p, q, limits):
    # Independent of the project's Gauss-Seidel Y-bus formulation.
    load_bus = {m: -complex(p.get(m,0.),q.get(m,0.)) / net.base_power_kva for m in net.bus_ids}
    voltages = dict.fromkeys(net.bus_ids, 1+0j)
    z = {b.branch_id: complex(b.resistance_ohm,b.reactance_ohm) / net.base_impedance_ohm
         for b in net.branches}
    for _ in range(200):
        currents = {m:(s/voltages[m]).conjugate() for m,s in load_bus.items()}
        branches = {}
        for line in reversed(net.branches):
            branches[line.branch_id] = currents[line.to_bus]
            currents[line.from_bus] += currents[line.to_bus]
        vnew = {net.slack_bus:1+0j}
        for line in net.branches:
            vnew[line.to_bus] = vnew[line.from_bus] - z[line.branch_id] * branches[line.branch_id]
        error = max(abs(vnew[m]-v) for m,v in voltages.items())
        voltages = vnew
        if error < 1e-14:
            break
    check(error<1e-14, "radial sweep failed to converge")
    ibase = net.base_power_kva * 1000/(sqrt(3.)*net.base_voltage_line_line_v)
    branch_i = {k:abs(v)*ibase for k,v in branches.items()}
    slack_kw = currents[net.slack_bus].real * net.base_power_kva
    loss_kw = sum(3*line.resistance_ohm*branch_i[line.branch_id]**2/1000 for line in net.branches)
    check(abs(sum(p.values())+slack_kw-loss_kw)<1e-8, "independent slack loss reconciliation failed")
    return dict(vmin=min(map(abs,voltages.values())),vmax=max(map(abs,voltages.values())),
                imax=max(branch_i.values()),loss=loss_kw,slack=slack_kw,
                margin=min(limits[k]-v for k,v in branch_i.items()))


def check_hashes(d,meta,key):
    for name,digest in meta[key].items():
        check(matches_archived_sha256(d/name, digest),f'changed: {name}')


def validate_binding(cfg):
    meta=load(PAPER/"network_optimality_metadata.json")
    check_hashes(PAPER,meta,"artifact_sha256")
    for fname,digest in [(ROOT/meta["config_path"],meta["config_sha256"]),
                         (ROOT/"src/objective3/validation/network_optimality.py",meta["module_sha256"]),
                         (ROOT/meta["source_csv"],meta["source_csv_sha256"])]:
        check(matches_archived_sha256(fname, digest),f"binding source changed: {fname}")
    raw=pd.read_csv(PAPER/"network_optimality_raw.csv")
    summary=pd.read_csv(PAPER/"network_optimality_summary.csv")
    trades=pd.read_csv(PAPER/"network_optimality_trade_results.csv")
    src=cfg["source"]
    dt=src["interval_hours"]
    with (ROOT/src["network_trade_csv"]).open(encoding="utf-8-sig") as stream:
        item=next(r for r in csv.DictReader(stream) if r["case"]==src["case"] and
                  r["timestamp"]==src["timestamp"] and r["network_record_type"]=="interval_state")
    state={k:json.loads(item[k+"_json"]) for k in ("base_active_kw","base_reactive_kvar")}
    check(len(raw)==12 and len(trades)==48 and len(summary)==6,"binding dimensions")
    out=[]
    for r in raw.itertuples(index=False):
        net,mapping=_build_network(r.topology,cfg["network_cases"][r.topology])
        p,q=_base_state(r.topology,cfg["network_cases"][r.topology],mapping,state,cfg["aggregation_scale"])
        group=trades[(trades.scenario_id==r.scenario_id)&(trades.method==r.method)]
        base=sweep(net,p,q,net.branch_limits_a)
        full=p.copy()
        for tr in group.itertuples(index=False):
            bus=mapping[tr.seller_id]
            p[bus]+=tr.approved_sent_kwh/dt
            full[bus]+=tr.proposed_kwh/dt
        pre=sweep(net,full,q,net.branch_limits_a)
        post=sweep(net,p,q,net.branch_limits_a)
        check(base['margin']>=0 and base['vmin']>=net.limits.vmin_pu and base['vmax']<=net.limits.vmax_pu,"infeasible base")
        check(pre['margin']<0,"full proposal was not binding")
        check(post['margin']>=cfg['thermal_reserve_a']-1e-7 and
              post['vmin']>=net.limits.vmin_pu+cfg['voltage_reserve_pu']-1e-9 and
              post['vmax']<=net.limits.vmax_pu-cfg['voltage_reserve_pu']+1e-9,"post reserve")
        check(abs(post['loss']*dt-r.post_physical_loss_kwh)<1e-6,"loss comparison")
        check(abs(group.approved_received_kwh.sum()-r.approved_received_kwh)<1e-7,"trade totals")
        check(abs(r.approved_received_kwh+r.grid_replacement_kwh+r.local_pv_used_kwh-r.ev_requested_kwh)<1e-7,"service identity")
        check(max(json.loads(r.grid_kw_by_site_json).values())<=r.grid_limit_kw_per_site+1e-7,"grid cap")
        cost=cfg["grid_tariff"]*r.grid_replacement_kwh+sum(
            (group.unit_energy_price+cfg["network_charge_per_delivered_kwh"])*group.approved_received_kwh)
        check(abs(cost-r.procurement_objective_cost)<1e-7,"fee-inclusive comparison")
        out.append(dict(scenario_id=r.scenario_id,method=r.method,base_headroom_a=base['margin'],
                        pre_headroom_a=pre['margin'],independent_post_headroom_a=post['margin'],
                        current_error_a=abs(r.post_max_current_a-post['imax']),
                        voltage_error_pu=max(abs(r.post_min_voltage_pu-post['vmin']),abs(r.post_max_voltage_pu-post['vmax'])),
                        loss_error_kwh=abs(post['loss']*dt-r.post_physical_loss_kwh)))
    for r in summary.itertuples(index=False):
        bills=raw[raw.scenario_id==r.scenario_id].set_index("method")
        for objective,value in [("procurement_objective_cost",r.observed_sequential_cost_penalty_pct),
                                ("energy_only_procurement_cost",r.energy_only_penalty_pct_same_dispatch)]:
            check(abs(value-100*(bills.at["sequential_common_backoff",objective]/
                                 bills.at["ac_corrective_redispatch",objective]-1))<1e-7,"penalty reaggregation")
    z=pd.DataFrame(out)
    check(z.current_error_a.max()<1e-6 and z.voltage_error_pu.max()<1e-8,"binding independent AC mismatch")
    print("Binding test",z.to_string(index=False))
    return z


def validate_chronology(cfg):
    meta=load(CHRONO/"metadata.json")
    check_hashes(CHRONO,meta,"artifacts")
    check_hashes(ROOT,meta,"inputs")
    config=load(ROOT/"configs/targeted_network_service.yaml")
    net=_build_network("five_bus",dict(network_config=config["base_network"],branch_limits_a={}))[0]
    tan_phi=tan(acos(config["site_power_factor_lagging"]))
    dt=meta["interval_hours"]
    s=pd.read_csv(CHRONO/"sites.csv")
    i=pd.read_csv(CHRONO/"intervals.csv")
    tr=pd.read_csv(CHRONO/"trades.csv")
    d=pd.read_csv(CHRONO/"departures.csv")
    ev=pd.read_csv(CHRONO/"session_steps.csv")
    co=pd.read_csv(CHRONO/"sessions.csv").set_index("session_id")
    summary=pd.read_csv(CHRONO/"summary.csv").set_index("case")
    case_time=["case","timestamp"]
    case_ev=["case","session_id"]
    check(len(i)==len(summary)*meta["intervals_per_run"] and not i.duplicated(case_time).any(),"incomplete time coverage")
    check((s.groupby(case_time).microgrid_id.nunique()==5).all(),"missing site")
    check((s.grid_kwh<=s.grid_cap_kw*dt+1e-8).all() and s.grid_kwh.min()>=-1e-8,"grid limits")
    check(abs(s.pv_kwh+s.grid_kwh+s.received_kwh-s.sent_kwh-s.curtailment_kwh-s.served_kwh).max()<1e-7,"site residual")
    check((s.curtailment_kwh>=-1e-7).all(),"negative curtailment")
    check(abs(tr.sent_kwh-tr.received_kwh-tr.allocated_loss_kwh).max()<1e-7,"loss identity")
    check((tr.sent_kwh<=tr.proposed_kwh+1e-7).all(),"proposal bound")
    tr["bill"]=(tr.unit_price+tr.network_fee_per_kwh)*tr.received_kwh
    totals=tr.groupby(case_time)[["sent_kwh","received_kwh","bill"]].sum()
    idx=i.set_index(case_time)
    t=totals.reindex(idx.index,fill_value=0)
    check(abs(t.sent_kwh-idx.sent_kwh).max()<1e-7 and abs(t.received_kwh-idx.received_kwh).max()<1e-7,"trade totals")
    check(abs(t.bill+idx.grid_kwh*idx.grid_unit_price-idx.fee_inclusive_cost).max()<1e-7,"effective procurement cost")
    check((ev.served_kwh<=ev.max_slot_kwh+1e-7).all() and ev.served_kwh.min()>=-1e-7,"EV rate")
    check(abs(ev.remaining_before_kwh-ev.served_kwh-ev.remaining_after_kwh).max()<1e-7,"EV residual")
    check(abs(ev.carried_before_kwh+ev.nominal_kwh-ev.served_kwh-ev.carried_after_kwh).max()<1e-7,"deferral")
    check(not ev.duplicated(case_ev+["timestamp"]).any(),"duplicate vehicle time")
    follow=ev.sort_values("timestamp").groupby(case_ev)
    check(abs(follow.remaining_after_kwh.shift()-ev.remaining_before_kwh).dropna().max()<1e-7,"residual carry")
    check(abs(follow.carried_after_kwh.shift()-ev.carried_before_kwh).dropna().max()<1e-7,"debt carry")
    when=pd.to_datetime(ev.timestamp,utc=True)
    check((when>=pd.to_datetime(ev.session_id.map(co.arrival),utc=True)).all(),"premature EV service")
    check((when<pd.to_datetime(ev.session_id.map(co.departure),utc=True)).all(),"late EV service")
    check((ev.deadline==(when+pd.Timedelta(hours=dt)==pd.to_datetime(ev.session_id.map(co.departure),utc=True))).all(),"wrong deadline")
    check(abs(ev.max_slot_kwh-ev.session_id.map(co.cohort_max_kw)*dt).max()<1e-7,"rate provenance")
    check(abs(d.requested_kwh-d.session_id.map(co.cohort_request_kwh)).max()<1e-7,"request provenance")
    check((d.deadline_met==(d.unmet_kwh<=config["service_tolerance_kwh"])).all(),"deadline status")
    check(len(d)==len(summary)*len(co) and not d.duplicated(case_ev).any(),"cohort denominator")
    check(abs(follow.served_kwh.sum()-d.set_index(case_ev).served_kwh).max()<1e-7,"EV totals")
    check(abs(d.requested_kwh-d.served_kwh-d.unmet_kwh).max()<1e-7,"EV energy")
    check(abs(d.groupby("case").unmet_kwh.sum()-summary.unmet_kwh).max()<1e-7,"unmet totals")
    check((d.groupby("case").deadline_met.sum().reindex(summary.index)==summary.completed_cohorts).all(),"deadline totals")
    check((i.groupby("case").grid_cap_binding.sum().reindex(summary.index)==summary.grid_binding_intervals).all(),"binding totals")
    check(((~i.pre_proposal_ac_feasible).groupby(i.case).sum().reindex(summary.index)==summary.pre_proposal_violations).all(),"pre totals")
    reduced=i.sent_kwh+config["service_tolerance_kwh"]<i.proposed_kwh
    check((reduced.groupby(i.case).sum().reindex(summary.index)==summary.backoff_intervals).all(),"backoff totals")
    check(abs(i.groupby("case").fee_inclusive_cost.sum()-summary.fee_inclusive_cost).max()<1e-7,"cost totals")
    check(abs(ev.groupby(case_time).served_kwh.sum().reindex(idx.index,fill_value=0)-idx.served_kwh).max()<1e-7,"recomputed site sum")
    site_keys=case_time+["microgrid_id"]
    sites=s.set_index(site_keys)
    check(sites.index.is_unique, "duplicate site-time")
    site_offer={}
    for metric,role in [("proposed_kwh","seller_id"),("sent_kwh","seller_id"),("received_kwh","buyer_id")]:
        values=tr.rename(columns={role:"microgrid_id"}).groupby(site_keys)[metric].sum().reindex(sites.index,fill_value=0)
        if metric=="proposed_kwh":
            site_offer=values.to_dict()
        else:
            check(abs(values-sites[metric]).max()<1e-7,metric+" reconciliation by site")
    for metric in ("served_kwh","target_kwh"):
        values=ev.groupby(site_keys)[metric].sum().reindex(sites.index,fill_value=0)
        check(abs(values-sites[metric]).max()<1e-7,metric+" EV reconciliation by site")
    check(abs(s[["pv_kwh","served_kwh"]].min(axis=1)-s.pv_local_kwh).max()<1e-7,"local solar priority")
    cap_site=s[s.microgrid_id==config["cap_site"]].set_index(case_time).reindex(idx.index)
    cap=cap_site.cap_setting_kw.where(cap_site.event,cfg["unscaled_site_grid_limit_kw"]*cfg["aggregation_scale"])
    check(abs(cap_site.grid_cap_kw-cap).max()<1e-7,"cap intervention")
    check(((abs(cap_site.grid_kwh/dt-cap)<1e-7)==idx.grid_cap_binding).all(),"cap binding flag")
    checked=[]
    for key,group in s.groupby(case_time):
        r=idx.loc[key]
        limits=dict(net.branch_limits_a)
        if r.derated:
            limits.update(config["derated_branch_limits_a"])
        z=group.set_index("microgrid_id")
        before={m:min(0.,(pv-target)/dt) for m,pv,target in zip(z.index,z.pv_kwh,z.target_kwh,strict=True)}
        before_q=(-z.target_kwh*tan_phi/dt).to_dict()
        full={m:v+site_offer[key+(m,)]/dt for m,v in before.items()}
        baseline=sweep(net,before,before_q,limits)
        proposal=sweep(net,full,before_q,limits)
        for state,flag in [(baseline,r.planned_no_trade_ac_feasible),(proposal,r.pre_proposal_ac_feasible)]:
            feasible=state["margin"]>=0 and state["vmin"]>=net.limits.vmin_pu and state["vmax"]<=net.limits.vmax_pu
            check(feasible==flag,"pre-proposal AC status")
        check(r.planned_no_trade_ac_feasible and r.post_ac_feasible,"AC feasibility flag")
        p=((z.pv_local_kwh+z.sent_kwh-z.served_kwh)/dt).to_dict()
        q=(-z.served_kwh * tan_phi / dt).to_dict()
        no_sales=sweep(net,((z.pv_local_kwh-z.served_kwh)/dt).to_dict(),q,limits)
        result=sweep(net,p,q,limits)
        check(abs(max(0,result["loss"]-no_sales["loss"])*dt-r.allocated_loss_kwh)<1e-7,"independent allocated loss")
        check(result["margin"]>=cfg["thermal_reserve_a"]-1e-7,"chronology current reserve")
        check(result["vmin"]>=net.limits.vmin_pu+cfg["voltage_reserve_pu"]-1e-9 and
              result["vmax"]<=net.limits.vmax_pu-cfg["voltage_reserve_pu"]+1e-9,"chronology voltage reserve")
        checked.append(dict(case=key[0],timestamp=key[1],initial_headroom_a=baseline["margin"],
                            proposed_headroom_a=proposal["margin"],headroom_a=result["margin"],
                            current_error_a=abs(r.max_i_a-result["imax"]),
                            voltage_error_pu=max(abs(r.min_v_pu-result["vmin"]),abs(r.max_v_pu-result["vmax"])),
                            loss_error_kwh=abs(r.actual_total_loss_kwh-result["loss"]*dt),
                            slack_error_kwh=abs(r.slack_kwh-result["slack"]*dt)))
    errors=pd.DataFrame(checked)
    check(errors.current_error_a.max()<1e-6 and errors.voltage_error_pu.max()<1e-8 and
          errors.loss_error_kwh.max()<1e-7 and errors.slack_error_kwh.max()<1e-5,"independent chronological AC")
    print("Chronological states",len(i),"site rows",len(s),"session steps",len(ev),"deadlines",len(d),"trade rows",len(tr))
    print("Largest absolute differences",errors.filter(like="error").max().to_dict())
    return errors


if __name__=="__main__":
    cfg=load(ROOT/"configs/network_optimality.yaml")
    x=validate_binding(cfg)
    y=validate_chronology(cfg)
    out=CHRONO/"verification"
    out.mkdir(exist_ok=True)
    x.to_csv(out/"binding_check.csv",index=False)
    y.to_csv(out/"chronology_check.csv",index=False)
    print("All comparisons passed.")
