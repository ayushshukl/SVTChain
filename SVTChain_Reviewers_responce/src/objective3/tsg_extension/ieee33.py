from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from objective3.config import load_config
from objective3.network.gauss_seidel import ReferenceRadialNetwork
from objective3.network.screening import NetworkTrade, screen_trades

from .common import authoritative_root, read_json, ROOT, write_json

# Standard Baran-Wu 33-bus branch data: from, to, R ohm, X ohm.
BRANCHES = [
(1,2,0.0922,0.0470),(2,3,0.4930,0.2511),(3,4,0.3660,0.1864),(4,5,0.3811,0.1941),
(5,6,0.8190,0.7070),(6,7,0.1872,0.6188),(7,8,0.7114,0.2351),(8,9,1.0300,0.7400),
(9,10,1.0440,0.7400),(10,11,0.1966,0.0650),(11,12,0.3744,0.1238),(12,13,1.4680,1.1550),
(13,14,0.5416,0.7129),(14,15,0.5910,0.5260),(15,16,0.7463,0.5450),(16,17,1.2890,1.7210),
(17,18,0.7320,0.5740),(2,19,0.1640,0.1565),(19,20,1.5042,1.3554),(20,21,0.4095,0.4784),
(21,22,0.7089,0.9373),(3,23,0.4512,0.3083),(23,24,0.8980,0.7091),(24,25,0.8960,0.7011),
(6,26,0.2030,0.1034),(26,27,0.2842,0.1447),(27,28,1.0590,0.9337),(28,29,0.8042,0.7006),
(29,30,0.5075,0.2585),(30,31,0.9744,0.9630),(31,32,0.3105,0.3619),(32,33,0.3410,0.5302),
]
# kW, kvar loads at buses 2..33.
LOADS = {
2:(100,60),3:(90,40),4:(120,80),5:(60,30),6:(60,20),7:(200,100),8:(200,100),9:(60,20),
10:(60,20),11:(45,30),12:(60,35),13:(60,35),14:(120,80),15:(60,10),16:(60,20),17:(60,20),
18:(90,40),19:(90,40),20:(90,40),21:(90,40),22:(90,40),23:(90,50),24:(420,200),25:(420,200),
26:(60,25),27:(60,25),28:(60,20),29:(120,70),30:(200,600),31:(150,70),32:(210,100),33:(60,40),
}


def network_config(mapping: dict[str,str], *, vmin: float, vmax: float, imax: float, branch_limit_scale: float) -> dict[str, Any]:
    return {
        "schema_version":"objective3.tsg-ieee33-network.v1",
        "network_id":"IEEE33_BUS_BALANCED_BENCHMARK",
        "topology_status":"standard_ieee33_benchmark_synthetic_microgrid_mapping",
        "description":"Balanced three-phase replay of the standard IEEE 33-bus radial feeder.",
        "base_voltage_line_line_v":12660.0,
        "base_power_kva":100000.0,
        "limits":{"vmin_pu":vmin,"vmax_pu":vmax,"imax_a":imax},
        "solver":{"method":"gauss_seidel","acceleration":1.0,"tolerance":1e-10,"maximum_iterations":2000},
        "slack_bus":"1","buses":[str(i) for i in range(1,34)],"microgrid_bus_map":mapping,
        "branches":[{
            "branch_id":f"L{a:02d}_{b:02d}","from_bus":str(a),"to_bus":str(b),
            "resistance_ohm":r,"reactance_ohm":x,"length_km":1.0,"imax_a":imax,
        } for a,b,r,x in BRANCHES],
    }


def _case_sources(authoritative: Path, baseline: Path) -> tuple[pd.DataFrame,pd.DataFrame]:
    nov_int = pd.read_csv(authoritative / "intermediate" / "novelty_case_interval_results.csv", low_memory=False)
    nov_net = pd.read_csv(authoritative / "intermediate" / "novelty_network_validated_trades.csv", low_memory=False)
    # Use only the frozen root-level baseline publication artifacts.
    # The baseline tree also contains per-case caches and stress-run copies,
    # so recursive semantic discovery would be ambiguous and is prohibited.
    base_int_path = baseline / "case_interval_results.csv"
    base_net_path = baseline / "network_validated_trades.csv"

    if not base_int_path.is_file():
        raise FileNotFoundError(
            f"canonical baseline interval file is missing: {base_int_path}"
        )

    if not base_net_path.is_file():
        raise FileNotFoundError(
            f"canonical baseline network file is missing: {base_net_path}"
        )
    base_int = pd.read_csv(base_int_path, low_memory=False)
    base_net = pd.read_csv(base_net_path, low_memory=False)
    intervals = pd.concat([base_int.loc[base_int["case"].astype(str).eq("C4_PROPOSED")], nov_int.loc[nov_int["case"].astype(str).isin(["C9_SCENARIO_CVAR_MPC","C10_DC_JOINT_RISK_P2P"])]], ignore_index=True, sort=False)
    network = pd.concat([base_net.loc[base_net["case"].astype(str).eq("C4_PROPOSED")], nov_net.loc[nov_net["case"].astype(str).isin(["C9_SCENARIO_CVAR_MPC","C10_DC_JOINT_RISK_P2P"])]], ignore_index=True, sort=False)
    return intervals, network


def _local_replay_window(
    intervals: pd.DataFrame, network_rows: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Select complete local days; reject gaps or duplicated microgrid slots."""
    local_zone = str(config.get("timezone") or load_config("base")["timezone"])
    days, step = int(config["evaluation_days"]), int(config["interval_minutes"])
    if days < 1 or step < 1 or (24 * 60) % step:
        raise ValueError("invalid calendar-day duration or control interval")
    case_names = [str(v) for v in config["cases"]]
    mg_ids = list(config["microgrid_bus_map"])
    intervals = intervals.loc[intervals["case"].isin(case_names)].copy()
    network_rows = network_rows.loc[network_rows["case"].isin(case_names)].copy()
    if intervals.empty or not mg_ids:
        raise ValueError("missing IEEE 33-bus replay input")
    for frame in (intervals, network_rows):
        times = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
        if times.isna().any():
            raise ValueError("missing IEEE 33-bus timestamp")
        frame["timestamp"] = times.dt.tz_convert(local_zone)
    first = intervals["timestamp"].min().normalize()
    last = first + pd.DateOffset(days=days)
    index = pd.date_range(first, last, freq=f"{step}min", inclusive="left")
    intervals = intervals.loc[intervals["timestamp"].between(first, last, inclusive="left")].copy()
    network_rows = network_rows.loc[network_rows["timestamp"].between(first, last, inclusive="left")].copy()
    expected = pd.MultiIndex.from_product([case_names, index, mg_ids])
    actual = pd.MultiIndex.from_frame(intervals[["case", "timestamp", "microgrid_id"]])
    if len(expected) != len(actual) or not actual.is_unique or not actual.isin(expected).all():
        raise ValueError("IEEE 33-bus input does not span the requested complete local days")
    if "network_record_type" in network_rows:
        state = network_rows.loc[network_rows["network_record_type"].eq("interval_state")]
        expected_state = pd.MultiIndex.from_product([case_names, index])
        actual_state = pd.MultiIndex.from_frame(state[["case", "timestamp"]])
        if (len(expected_state) != len(actual_state) or not actual_state.is_unique
                or not actual_state.isin(expected_state).all()):
            raise ValueError("IEEE 33-bus replay requires one network state per case and interval")
    return intervals, network_rows, first, last


def classify_bases(states: pd.DataFrame, vmin: float) -> pd.Series:
    """Distinguish solved operating limits from numerical nonconvergence."""
    converged = states["base_converged"]
    feasible = states["base_network_feasible"]
    for flag in (converged, feasible):
        if flag.isna().any() or not pd.api.types.is_bool_dtype(flag):
            raise ValueError("base flags must be explicit Boolean values")
    if (feasible & ~converged).any():
        raise ValueError("a nonconverged base cannot be feasible")
    if states.loc[converged, "base_min_voltage_pu"].isna().any():
        raise ValueError("a solved base must report its minimum voltage")
    labels = pd.Series("unsolved", index=states.index, dtype="object")
    labels.loc[converged & ~feasible] = "other_base_limit"
    labels.loc[converged & ~feasible & states["base_min_voltage_pu"].lt(vmin)] = "undervoltage"
    labels.loc[feasible] = "feasible"
    return labels


def evaluate_replay_intervals(
    intervals: pd.DataFrame, network_rows: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """Run the unmodified AC screening rule on the requested source slots."""
    dt = float(config["interval_minutes"]) / 60.0
    state_records = []
    for scale in config["loading_scales"]:
        net = ReferenceRadialNetwork(network_config(config["microgrid_bus_map"], vmin=float(config["vmin_pu"]), vmax=float(config["vmax_pu"]), imax=float(config["imax_a"]), branch_limit_scale=float(config["branch_limit_scale"])))
        for case in config["cases"]:
            case_int = intervals.loc[intervals["case"].astype(str).eq(case)].copy()
            case_net = network_rows.loc[network_rows["case"].astype(str).eq(case)].copy()
            for timestamp, mg_rows in case_int.groupby("timestamp", sort=True):
                base_active={str(bus):-float(p)*float(scale) for bus,(p,_q) in LOADS.items()}
                base_reactive={str(bus):-float(q)*float(scale) for bus,(_p,q) in LOADS.items()}
                for row in mg_rows.itertuples(index=False):
                    mg=str(row.microgrid_id); bus=config["microgrid_bus_map"][mg]
                    local=float(getattr(row,"local_pv_used_kwh",getattr(row,"pv_used_kwh",0.0)))
                    scheduled=float(row.scheduled_kwh)
                    base_active[bus]=base_active.get(bus,0.0)+(local-scheduled)/dt
                trades=[]
                subset=case_net.loc[case_net["timestamp"].eq(timestamp)]
                subset=subset.loc[subset["network_record_type"].astype(str).ne("interval_state")]
                for row in subset.itertuples(index=False):
                    proposed=max(0.0,float(getattr(row,"proposed_kwh",0.0)))
                    if proposed>0:
                        trades.append(NetworkTrade(str(row.trade_id),str(row.seller_id),str(row.buyer_id),proposed))
                result=screen_trades(net,trades,interval_hours=dt,base_active_kw=base_active,base_reactive_kvar=base_reactive,buyer_demand_in_base=True)
                state_records.append({
                    "timestamp":timestamp.isoformat(),"case":case,"loading_scale":float(scale),
                    "base_converged":result.base_result.converged,"pre_converged":result.pre_result.converged,"post_converged":result.post_result.converged,
                    "base_min_voltage_pu":result.base_min_voltage_pu,"pre_min_voltage_pu":result.pre_min_voltage_pu,"post_min_voltage_pu":result.post_min_voltage_pu,
                    "post_max_voltage_pu":result.post_max_voltage_pu,"post_max_current_a":result.post_max_current_a,
                    "pre_voltage_violations":result.pre_voltage_violations,"pre_current_violations":result.pre_current_violations,
                    "post_voltage_violations":result.post_voltage_violations,"post_current_violations":result.post_current_violations,
                    "base_network_feasible":result.base_network_feasible,"network_feasible":result.feasible,
                    "backoff_factor":result.backoff_factor,"proposed_trade_kwh":sum(t.proposed_kwh for t in trades),
                    "approved_trade_kwh":sum(t.approved_sent_kwh for t in result.approved_trades),
                    "loss_kwh":sum(t.loss_kwh for t in result.approved_trades),"runtime_ms":result.network_runtime_ms,
                })
    return pd.DataFrame(state_records)


def summarize_replay_states(
    states: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Base failures, unsolved states and operating extrema are distinct."""
    dt = float(config["interval_minutes"]) / 60.0
    summary_records = []
    states = states.copy()
    states["base_status"] = classify_bases(states, float(config["vmin_pu"]))
    # A solver's last iterate cannot be reported as an operating voltage or limit count.
    for stage in ("base", "pre", "post"):
        columns = [c for c in states if c.startswith(stage + "_")
                   and c.endswith(("_pu", "_a", "_violations"))]
        states.loc[~states[stage + "_converged"], columns] = np.nan
    for (case, scale), group in states.groupby(
        ["case", "loading_scale"],
        sort=True,
    ):
        base_feasible_mask = (
            group["base_network_feasible"]
            .astype(bool)
        )

        base_feasible_intervals = int(
            base_feasible_mask.sum()
        )

        base_infeasible_intervals = int(
            (group["base_converged"] & ~base_feasible_mask).sum()
        )

        fully_base_feasible = bool(
            len(group) > 0
            and base_feasible_mask.all()
        )

        summary_records.append(
            {
                "case": case,
                "loading_scale": float(scale),
                "intervals": int(len(group)),
                "converged_intervals": int(
                    group["post_converged"].sum()
                ),
                "base_feasible_intervals": (
                    base_feasible_intervals
                ),
                "base_infeasible_intervals": (
                    base_infeasible_intervals
                ),
                "base_unsolved_intervals": int((~group["base_converged"]).sum()),
                "base_undervoltage_intervals": int(group["base_status"].eq("undervoltage").sum()),
                "post_unsolved_intervals": int((~group["post_converged"]).sum()),
                "evaluated_hours": len(group) * dt,
                "fully_base_feasible": (
                    fully_base_feasible
                ),
                "network_feasible_intervals": int(
                    group["network_feasible"].sum()
                ),
                "minimum_post_voltage_pu": float(
                    group["post_min_voltage_pu"].min()
                ),
                "maximum_post_current_a": float(
                    group["post_max_current_a"].max()
                ),
                "post_voltage_violations": int(
                    group[
                        "post_voltage_violations"
                    ].sum()
                ) if group["post_converged"].any() else None,
                "post_current_violations": int(
                    group[
                        "post_current_violations"
                    ].sum()
                ) if group["post_converged"].any() else None,
                "proposed_trade_kwh": float(
                    group["proposed_trade_kwh"].sum()
                ),
                "approved_trade_kwh": float(
                    group["approved_trade_kwh"].sum()
                ),
                "backoff_kwh": float(
                    (
                        group["proposed_trade_kwh"]
                        - group["approved_trade_kwh"]
                    )
                    .clip(lower=0.0)
                    .sum()
                ),
                "loss_kwh": float(
                    group["loss_kwh"].sum()
                ),
                "runtime_p95_ms": float(
                    group["runtime_ms"].quantile(0.95)
                ),
            }
        )
    summary=pd.DataFrame(summary_records)
    return states, summary


def run_ieee33_replay(*, config: dict[str,Any], output_dir: Path, authoritative: Path | None = None, baseline: Path | None = None) -> tuple[pd.DataFrame,pd.DataFrame]:
    authoritative = authoritative or authoritative_root()
    baseline = baseline or (ROOT / "results" / "intermediate")
    output_dir.mkdir(parents=True, exist_ok=True)
    intervals, network_rows = _case_sources(authoritative, baseline)
    intervals, network_rows, first, last = _local_replay_window(intervals, network_rows, config)
    raw_states = evaluate_replay_intervals(intervals, network_rows, config)
    states, summary = summarize_replay_states(raw_states, config)
    states.to_csv(output_dir/"ieee33_interval_results.csv",index=False)
    summary.to_csv(output_dir/"ieee33_summary.csv",index=False)
    write_json(output_dir/"ieee33_metadata.json",{
        "schema_version":"objective3.tsg-ieee33-summary.v2","microgrid_bus_map":config["microgrid_bus_map"],
        "loading_scales":config["loading_scales"],"evaluation_days":config["evaluation_days"],
        "interval_rows":len(states),"summary_rows":len(summary),
        "timezone":str(first.tz),"local_start":first.isoformat(),"exclusive_local_end":last.isoformat(),
        "base_infeasible_definition":"converged base with a violated limit; unsolved counted separately",
        "post_voltage_source":"converged states only",
    })
    return states,summary
