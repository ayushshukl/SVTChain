"""Finite-grid chronological sensitivity on one complete C10 session block.

Preserve archived seller/buyer requests and the EV schedule at each bus. The
priority rule assigns aggregate charging to active sessions. Only deferred
energy can be added later, within each session's rate and departure. The
dispatch policies operate on the resulting target and the same submitted
offers. Physical flow and incremental loss are recomputed for actual service.
"""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import csv
import json
import math
from pathlib import Path
import platform
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from objective3.data.acn_loader import load_acn_sessions
from objective3.data.scenario_builder import MICROGRID_IDS, bootstrap_ev_sessions
from objective3.experiments import chronological_ev_source_partition
from objective3.scheduling.state import align_sessions_to_control_grid
from objective3.network.gauss_seidel import ReferenceRadialNetwork
from objective3.network.screening import NetworkTrade, screen_trades
from objective3.reviewer_revision.network_optimality import (
    ROOT, ReplayTrade, _corrective_redispatch, _evaluate_dispatch, _override_branch_limits,
    _sha256_file, _write_json, guarded_network, read_config,
)


@dataclass(frozen=True)
class Block:
    start: pd.Timestamp
    end: pd.Timestamp
    stress_start: pd.Timestamp
    stress_end: pd.Timestamp
    dt: float
    scale: float
    cap_site: str
    cap_kw: float
    tan_phi: float
    fee_rate: float


def block_parameters(c, b):
    times = [pd.Timestamp(c[k]) for k in (
        "replay_start", "replay_end_exclusive", "stress_start", "stress_end_exclusive"
    )]
    dt, scale = float(b["source"]["interval_hours"]), float(b["aggregation_scale"])
    cap = float(b["unscaled_site_grid_limit_kw"]) * scale
    if not times[0] <= times[2] < times[3] <= times[1]:
        raise ValueError("invalid replay/stress windows")
    if not all(0 <= float(x) <= cap for x in c["cap_levels_kw"]):
        raise ValueError("invalid site cap")
    return Block(*times, dt, scale, c["cap_site"], cap,
                 math.tan(math.acos(c["site_power_factor_lagging"])),
                 float(b["network_charge_per_delivered_kwh"]))


def scored_sessions(c, par):
    """Regenerate only the necessary original holdout and the control-slot filter."""
    start = pd.Timestamp(c["scored_start"])
    _, pool, _ = chronological_ev_source_partition(
        load_acn_sessions(ROOT / "datasets"),
        holdout_fraction=read_config(ROOT / "configs/forecasting.yaml")["ev_source_holdout_fraction"],
    )
    sampled, _ = bootstrap_ev_sessions(
        pool, start=start, end=start + pd.Timedelta(days=int(c["scored_days"])), seed=int(c["seed"])
    )
    aligned, _ = align_sessions_to_control_grid(sampled, int(par.dt * 60))
    included = aligned[(aligned.arrival < par.end) & (aligned.departure > par.start)].copy()
    if (included.arrival < par.start).any() or (included.departure > par.end).any():
        raise RuntimeError("partial EV session in the selected block")
    if included.empty or not included.session_id.is_unique:
        raise ValueError("need a complete nonempty session block")
    included["cohort_request_kwh"] = included.requested_energy_kwh * par.scale
    included["cohort_max_kw"] = included.max_charging_kw * par.scale
    fields = ["session_id", "microgrid_id", "arrival", "departure",
              "requested_energy_kwh", "max_charging_kw", "cohort_request_kwh", "cohort_max_kw"]
    return included[fields].sort_values(["departure", "session_id"], kind="stable").reset_index(drop=True)


def archived_inputs(b, par, seed):
    src = b["source"]
    records, offers = {}, defaultdict(list)
    fingerprints = set()
    with (ROOT / src["network_trade_csv"]).open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["case"] != src["case"]:
                continue
            t = pd.Timestamp(row["timestamp"])
            if not par.start <= t < par.end:
                continue
            if int(float(row["seed"])) != seed:
                raise RuntimeError("C10 seed mismatch")
            fingerprints.add(row["scenario_fingerprint_sha256"])
            if row["network_record_type"] == "interval_state":
                if t in records:
                    raise ValueError("duplicate state")
                records[t] = {key: {m: val * par.scale * par.dt for m, val in json.loads(
                    row[key + "_kw_json"]).items()} for key in ("scheduled_ev", "pv_available")}
            elif row["network_record_type"] == "trade" and float(row["proposed_kwh"]) > 0:
                offers[t].append(ReplayTrade(
                    row["trade_id"], row["seller_id"], row["buyer_id"],
                    float(row["proposed_kwh"]), float(row["unit_energy_price"])
                ))
    timeline = list(pd.date_range(par.start, par.end, inclusive="left", freq=pd.Timedelta(hours=par.dt)))
    if sorted(records) != timeline or len(fingerprints) != 1:
        raise ValueError("inconsistent C10 coverage")
    for t in timeline:
        offers[t].sort(key=lambda tr: tr.trade_id)
    return timeline, records, offers, fingerprints.pop()


def allocate_edf(target, eligible, allowed):
    """Serve a fixed site total in earliest-departure order. Return per-cohort values."""
    left = max(0., float(target))
    allocation = {}
    for e in eligible:
        val = min(left, max(0., allowed[e.session_id]))
        allocation[e.session_id] = val
        left -= val
    if left > 1e-6:
        raise RuntimeError(f"site total exceeds the sum of eligible charger limits by {left:.9g}")
    return allocation


def build_targets(sessions, timeline, rows, par):
    """Decompose C10 aggregate requests without assuming original per-EV decisions."""
    cohort = list(sessions.itertuples(index=False))
    remaining = {e.session_id: e.cohort_request_kwh for e in cohort}
    active, scheduled = {}, {}
    for t in timeline:
        active[t] = {}
        scheduled[t] = {}
        for site in MICROGRID_IDS:
            group = [e for e in cohort if e.microgrid_id == site and e.arrival <= t < e.departure]
            active[t][site] = group
            room = {e.session_id: min(e.cohort_max_kw * par.dt, remaining[e.session_id]) for e in group}
            shares = allocate_edf(rows[t]["scheduled_ev"][site], group, room)
            scheduled[t].update(shares)
            for key, val in shares.items():
                remaining[key] -= val
    if max(abs(x) for x in remaining.values()) > 1e-6:
        raise RuntimeError(f"archived EV profile incompatible with cohorts: {remaining}")
    return active, scheduled


def network_state(charge, pv, par):
    local = {m: min(charge[m], pv[m]) for m in MICROGRID_IDS}
    p = {m: (local[m] - charge[m]) / par.dt for m in MICROGRID_IDS}
    q = {m: -charge[m] * par.tan_phi / par.dt for m in MICROGRID_IDS}
    return local, p, q


def dispatches(net, offer, charge, pv, par, b, price):
    """Identical uncurtailed EV target, bids, limits and grid prices for both policies."""
    local, p, q = network_state(charge, pv, par)
    proposed = tuple(r.source_proposed_kwh * par.scale for r in offer)
    for m in MICROGRID_IDS:
        buy = sum(x for x, tr in zip(proposed, offer, strict=True) if tr.buyer_id == m)
        sell = sum(x for x, tr in zip(proposed, offer, strict=True) if tr.seller_id == m)
        if buy > charge[m] - local[m] + 1e-6 or sell > pv[m] - local[m] + 1e-6:
            raise RuntimeError("archived proposals conflict with updated site balances")
    requests = [NetworkTrade(trade_id=tr.trade_id, seller_id=tr.seller_id, buyer_id=tr.buyer_id,
                             proposed_kwh=x) for x, tr in zip(proposed, offer, strict=True)]
    screened = screen_trades(
        net, requests, interval_hours=par.dt, base_active_kw=p, base_reactive_kvar=q,
        buyer_demand_in_base=True, factor_tolerance=b["sequential_factor_tolerance"],
        maximum_backoff_iterations=b["maximum_backoff_iterations"]
    )
    if not screened.feasible or not screened.pre_result.converged:
        raise RuntimeError("target pre-trade state or screening infeasible or unsolved")
    common = tuple(item.approved_sent_kwh for item in screened.approved_trades)
    correction = common
    if screened.backoff_factor < 1 and offer:
        correction = _corrective_redispatch(
            network=net, base_result=screened.base_result, base_active_kw=p, base_reactive_kvar=q,
            trades=offer, proposed_kwh=proposed, sequential_quantities_kwh=common,
            interval_hours=par.dt, local_pv_kwh=sum(local.values()), requested_ev_kwh=sum(charge.values()),
            grid_tariff=price, network_rate=par.fee_rate, quantity_tolerance_kwh=b["corrective_quantity_tolerance_kwh"],
            requested_orderings=b["corrective_orderings"]
        ).quantities_kwh
    return {"common": common, "corrective": correction, "proposed": proposed,
            "base": screened.base_result, "pre": screened.pre_result, "beta": screened.backoff_factor}


def actual_dispatch(net, offers, plan, quantities, target, pv, caps, price, par, c):
    """Keep screened sales fixed. Update actual charging and losses together under capped imports."""
    actual = dict(target)
    for step in range(1, int(c["maximum_closure_steps"]) + 1):
        local, p, q = network_state(actual, pv, par)
        base = net.evaluate(p, q)
        dispatch = _evaluate_dispatch(
            network=net, base_result=base, base_active_kw=p, base_reactive_kvar=q, trades=offers,
            quantities_kwh=quantities, proposed_kwh=plan["proposed"], interval_hours=par.dt,
            local_pv_kwh=sum(local.values()), requested_ev_kwh=sum(actual.values()),
            grid_tariff=price, network_rate=par.fee_rate, order_label="fixed_after_screen"
        )
        delivered = dict.fromkeys(MICROGRID_IDS, 0.)
        sent = dict.fromkeys(MICROGRID_IDS, 0.)
        for tr, r, s in zip(offers, dispatch.received_kwh, quantities, strict=True):
            delivered[tr.buyer_id] += r
            sent[tr.seller_id] += s
        replacement = {m: min(caps[m] * par.dt, max(0., target[m] - local[m] - delivered[m]))
                       for m in MICROGRID_IDS}
        service = {m: local[m] + delivered[m] + replacement[m] for m in MICROGRID_IDS}
        if any(service[m] > target[m] + 1e-7 for m in MICROGRID_IDS):
            raise RuntimeError("surplus delivery at buyer")
        if max(abs(service[m] - actual[m]) for m in MICROGRID_IDS) < c["closure_tolerance_kwh"]:
            if not net.is_feasible(base) or not net.is_feasible(dispatch.result):
                raise RuntimeError("post-recourse AC validation failed")
            if abs(dispatch.grid_replacement_kwh - sum(replacement.values())) > 1e-7:
                raise RuntimeError("grid recourse did not reconcile")
            return dispatch, service, local, delivered, sent, replacement, base, step
        actual = service
    raise RuntimeError("cap and physical loss iteration did not converge")


def network_variants(c, b):
    template = read_config(ROOT / c["base_network"])
    out = {}
    for stress in (False, True):
        raw = deepcopy(template)
        if stress:
            _override_branch_limits(raw, c["derated_branch_limits_a"])
        physical = ReferenceRadialNetwork(raw)
        search = guarded_network(physical, c["search_thermal_reserve_a"], b["voltage_reserve_pu"])
        validation = guarded_network(physical, b["thermal_reserve_a"], b["voltage_reserve_pu"])
        out[stress] = (physical, search, validation)
    return out


def run_chronology(config_path: Path, output: Path) -> pd.DataFrame:
    c = read_config(config_path)
    b = read_config(ROOT / c["binding_config"])
    par = block_parameters(c, b)
    prices = read_config(ROOT / "configs/market.yaml")["grid_tariff_usd_per_kwh"]
    sessions = scored_sessions(c, par)
    timeline, states, offers, fingerprint = archived_inputs(b, par, c["seed"])
    active, plan_energy = build_targets(sessions, timeline, states, par)
    variants = network_variants(c, b)
    cache = {}
    intervals, site_rows, ev_rows, exits, ledger = [], [], [], [], []
    tol = float(c["service_tolerance_kwh"])
    for setting, policy in [("standard", "common"), ("derated", "common"), ("derated", "corrective")]:
        for cap in c["cap_levels_kw"]:
            case = f"{setting}_{policy}_cap{cap:g}"
            print("service replay", case, flush=True)
            due = dict(zip(sessions.session_id, sessions.cohort_request_kwh, strict=True))
            backlog = dict.fromkeys(due, 0.)
            for t in timeline:
                event = par.stress_start <= t < par.stress_end
                stressed = setting == "derated" and event
                physical, search, validation = variants[stressed]
                base = dict(case=case, cap_setting_kw=cap, feeder=setting, policy=policy,
                            timestamp=t.isoformat(), event=event, derated=stressed)
                cap_by_site = dict.fromkeys(MICROGRID_IDS, par.cap_kw)
                if event:
                    cap_by_site[par.cap_site] = cap
                target, request = {}, {}
                for mg in MICROGRID_IDS:
                    for ev in active[t][mg]:
                        eid = ev.session_id
                        request[eid] = min(due[eid], ev.cohort_max_kw * par.dt,
                                           plan_energy[t][eid] + backlog[eid])
                    target[mg] = sum(request[ev.session_id] for ev in active[t][mg])
                pv = states[t]["pv_available"]
                planned = states[t]["scheduled_ev"]
                rate = prices["peak" if 16 <= t.hour < 21 else "shoulder" if 8 <= t.hour < 16 else "off_peak"]
                # The electrical search is invariant to the grid cap until actual service is reconciled.
                key = (stressed, t, tuple(target.values()))
                if key not in cache:
                    cache[key] = dispatches(search, offers[t], target, pv, par, b, rate)
                plan = cache[key]
                dispatch, actual, local, received, sold, grid, no_sale, steps = actual_dispatch(
                    validation, offers[t], plan, plan[policy], target, pv, cap_by_site, rate, par, c
                )
                result = dispatch.result
                thermal = min(physical.branch_limits_a[k] - i for k, i in result.branch_current_a.items())
                residual = result.active_power_balance_residual_kw() * par.dt
                if abs(residual) > b["network_balance_tolerance_kwh"]:
                    raise RuntimeError("physical residual exceeded the AC budget")
                for m in MICROGRID_IDS:
                    curtailment = pv[m] - local[m] - sold[m]
                    site_residual = pv[m] + grid[m] + received[m] - actual[m] - sold[m] - curtailment
                    if curtailment < -tol or abs(site_residual) > tol or grid[m] > cap_by_site[m] * par.dt + tol:
                        raise RuntimeError(f"energy balance mismatch at {t}, {m}")
                    site_rows.append(dict(
                        **base, microgrid_id=m, scheduled_kwh=planned[m], target_kwh=target[m],
                        served_kwh=actual[m], pv_kwh=pv[m], pv_local_kwh=local[m], curtailment_kwh=curtailment,
                        grid_kwh=grid[m], grid_cap_kw=cap_by_site[m], received_kwh=received[m], sent_kwh=sold[m],
                        power_balance_residual_kwh=site_residual,
                    ))
                    shares = allocate_edf(actual[m], active[t][m], request)
                    for ev in active[t][m]:
                        eid = ev.session_id
                        kwh = shares[eid]
                        due_before, pending_before = due[eid], backlog[eid]
                        due[eid] = max(0., due_before - kwh)
                        backlog[eid] = max(0., pending_before + plan_energy[t][eid] - kwh)
                        deadline = t + pd.Timedelta(hours=par.dt) == ev.departure
                        ev_rows.append(dict(
                            **base, session_id=eid, microgrid_id=m, remaining_before_kwh=due_before,
                            carried_before_kwh=pending_before, nominal_kwh=plan_energy[t][eid],
                            target_kwh=request[eid], max_slot_kwh=ev.cohort_max_kw * par.dt,
                            served_kwh=kwh, carried_after_kwh=backlog[eid], remaining_after_kwh=due[eid],
                            deadline=deadline
                        ))
                        if deadline:
                            if abs(backlog[eid] - due[eid]) > tol:
                                raise RuntimeError("departure residual does not match unmet energy")
                            exits.append(dict(
                                **base, session_id=eid, microgrid_id=m, departure=ev.departure.isoformat(),
                                requested_kwh=ev.cohort_request_kwh, served_kwh=ev.cohort_request_kwh - due[eid],
                                unmet_kwh=due[eid], deadline_met=due[eid] <= tol
                            ))
                for trade, prop, sent, received_energy, loss in zip(
                    offers[t], plan["proposed"], dispatch.quantities_kwh, dispatch.received_kwh,
                    dispatch.losses_kwh, strict=True
                ):
                    ledger.append(dict(
                        **base, trade_id=trade.trade_id, seller_id=trade.seller_id, buyer_id=trade.buyer_id,
                        proposed_kwh=prop, sent_kwh=sent, received_kwh=received_energy, allocated_loss_kwh=loss,
                        unit_price=trade.unit_energy_price, network_fee_per_kwh=par.fee_rate
                    ))
                intervals.append(dict(
                    **base, scheduled_kwh=sum(planned.values()), target_kwh=sum(target.values()),
                    served_kwh=sum(actual.values()), grid_cap_binding=abs(grid[par.cap_site] / par.dt -
                    cap_by_site[par.cap_site]) < 1e-7,
                    curtailed_service_kwh=max(0., sum(target.values()) - sum(actual.values())),
                    site_deficit_kwh=sum(target.values()) - sum(local.values()), grid_kwh=sum(grid.values()),
                    planned_no_trade_ac_feasible=physical.is_feasible(plan["base"]),
                    pre_proposal_ac_feasible=physical.is_feasible(plan["pre"]),
                    common_factor=plan["beta"], proposed_kwh=sum(plan["proposed"]), sent_kwh=dispatch.sent_kwh,
                    received_kwh=dispatch.total_received_kwh, allocated_loss_kwh=dispatch.total_loss_kwh,
                    actual_no_trade_loss_kwh=no_sale.total_loss_kw * par.dt,
                    actual_total_loss_kwh=result.total_loss_kw * par.dt, slack_kwh=result.slack_power_kw * par.dt,
                    active_residual_kwh=residual, post_ac_feasible=physical.is_feasible(result),
                    min_v_pu=result.min_voltage_pu, max_v_pu=result.max_voltage_pu, max_i_a=result.max_current_a,
                    min_current_headroom_a=thermal, closure_steps=steps, grid_unit_price=rate,
                    grid_cost=dispatch.grid_cost, seller_cost=dispatch.p2p_cost,
                    network_charge=dispatch.network_charge, fee_inclusive_cost=dispatch.objective_cost
                ))
    data = {"intervals": pd.DataFrame(intervals), "sites": pd.DataFrame(site_rows), "sessions": sessions,
            "session_steps": pd.DataFrame(ev_rows), "departures": pd.DataFrame(exits), "trades": pd.DataFrame(ledger)}
    summary = []
    for case, group in data["intervals"].groupby("case", sort=False):
        s = data["departures"][data["departures"].case.eq(case)]
        if len(s) != len(sessions) or not s.session_id.is_unique:
            raise RuntimeError("incomplete session coverage")
        if abs(s.served_kwh.sum() - group.served_kwh.sum()) > tol:
            raise RuntimeError("session and feeder energy totals differ")
        summary.append(dict(
            case=case, cap_setting_kw=group.cap_setting_kw.iloc[0], feeder=group.feeder.iloc[0],
            policy=group.policy.iloc[0], intervals=len(group), event_intervals=int(group.event.sum()),
            initially_ac_feasible=int(group.planned_no_trade_ac_feasible.sum()),
            pre_proposal_violations=int((~group.pre_proposal_ac_feasible).sum()),
            backoff_intervals=int((group.sent_kwh + tol < group.proposed_kwh).sum()),
            post_ac_feasible=int(group.post_ac_feasible.sum()), grid_binding_intervals=int(group.grid_cap_binding.sum()),
            requested_kwh=s.requested_kwh.sum(), served_kwh=s.served_kwh.sum(), unmet_kwh=s.unmet_kwh.sum(),
            completed_cohorts=int(s.deadline_met.sum()), missed_cohorts=int((~s.deadline_met).sum()),
            service_fraction=s.served_kwh.sum()/s.requested_kwh.sum(), grid_kwh=group.grid_kwh.sum(),
            received_kwh=group.received_kwh.sum(), fee_inclusive_cost=group.fee_inclusive_cost.sum(),
            all_service_met=bool(s.deadline_met.all()), maximum_abs_ac_residual_kwh=group.active_residual_kwh.abs().max()
        ))
    summary = data["summary"] = pd.DataFrame(summary)
    output.mkdir(exist_ok=True, parents=True)
    files = [output / (key + ".csv") for key in data]
    for table, path in zip(data.values(), files, strict=True):
        table.to_csv(path, index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    levels = c["cap_levels_kw"]
    labels = [("standard", "common", "Standard feeder", "#517e96"),
              ("derated", "common", "Derated, common", "#c36932"),
              ("derated", "corrective", "Derated, corrective", "#20785d")]
    for i, (condition, method, legend, color) in enumerate(labels):
        selected = summary[(summary.feeder == condition) & (summary.policy == method)].set_index("cap_setting_kw")
        for axis, metric, ylabel in zip(axes, ["received_kwh","unmet_kwh"],
                                      ["Received P2P energy (kWh)", "Unmet at departure (kWh)"], strict=True):
            axis.bar([j+(i-1)*.26 for j in range(len(levels))], selected.loc[levels,metric], width=.25,
                     label=legend, color=color)
            axis.set_xticks(range(len(levels)), [str(x) for x in levels])
            axis.set_xlabel("MG1 import limit during event (kW)")
            axis.set_ylabel(ylabel)
            axis.grid(axis="y", alpha=.2)
            axis.set_axisbelow(True)
            axis.margins(y=.25)
    axes[0].legend(frameon=False, fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(0,1.16))
    for suffix in ("png", "pdf"):
        path = output / ("grid_cap_comparison." + suffix)
        fig.savefig(path, dpi=220, bbox_inches="tight",
                    metadata={"CreationDate":None, "ModDate":None} if suffix=="pdf" else None)
        files.append(path)
    plt.close(fig)
    _write_json(output / "metadata.json", {
        "schema_version": c["schema_version"], "archived_scenario_fingerprint": fingerprint,
        "python":platform.python_version(), "scale":par.scale, "source_case":b["source"]["case"],
        "interval_hours":par.dt, "cohort_count":len(sessions), "intervals_per_run":len(timeline),
        "electrical_base": "Target before sales with no contractual utility cap applied to the feeder equations.",
        "service": "Capped per-site utility draw. Reconcile physical AC loads after any EV charging shortfall.",
        "scope": "Fixed C10 trade proposals on a scaled source block with EDF and deferred demand. No MPC reoptimization.",
        "artifacts":{p.name:_sha256_file(p) for p in files},
        "inputs":{str(p.relative_to(ROOT)):_sha256_file(p) for p in [
            config_path, ROOT/c["binding_config"], ROOT/c["base_network"], ROOT/"configs/market.yaml",
            ROOT/"configs/forecasting.yaml", ROOT/b["source"]["network_trade_csv"], Path(__file__),
            Path(__file__).with_name("network_optimality.py")
        ]}
    })
    return summary
