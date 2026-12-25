"""Verify the R06 experiment from native source rows, saved inputs and outputs.

Usage from the project root: python scripts/check_r06.py
This check requires only the supplied datasets and result files, with no fitting.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _bootstrap import ROOT
from objective3.config import load_config, config_hash
from objective3.provenance_paths import archived_config_hash_matches
from objective3.data.acn_loader import load_acn_sessions
from objective3.data.scenario_builder import MICROGRID_IDS
from objective3.validation.validation_reporting import validate_synchronized_replay


def demand(condition, message):
    if not condition:
        raise AssertionError(message)


def match(left, right, *, atol=1e-9):
    np.testing.assert_allclose(left, right, atol=atol, rtol=0, equal_nan=False)


def digest(obj):
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def audit_superseded_history(directory, scenario, source, output):
    """Reconstruct the two superseded samplers for diagnosis only, outside the fitted run."""
    from objective3.data.scenario_builder import bootstrap_ev_sessions
    from objective3.experiments import chronological_ev_source_partition

    held_out = set(pd.read_csv(directory / "native_sessions.csv").session_id)
    history_ids = set(pd.read_csv(directory / "history_sessions.csv").session_id)
    forecast = load_config("forecasting")
    pool, _, _ = chronological_ev_source_partition(
        source, holdout_fraction=float(forecast["ev_source_holdout_fraction"])
    )
    cutoff = pd.Timestamp(scenario["window_start"]).tz_convert("America/Los_Angeles")
    start = cutoff - pd.Timedelta(days=int(forecast["ev_history_days"]))
    print(f"Superseded history pool: {len(pool)} IDs, "
          f"{(pool.arrival >= cutoff).sum()} arrivals on/after cutoff, "
          f"{len(held_out.intersection(pool.session_id))} scored IDs")
    details = []
    for label, seeding in [("aggregate", 2_000_003), ("structured", 3_000_003)]:
        samples, _ = bootstrap_ev_sessions(
            pool, start=start, end=cutoff, seed=int(scenario["seed"]) + seeding
        )
        matches = samples.loc[samples.source_session_id.isin(held_out), [
            "session_id", "source_session_id", "source_day", "arrival", "departure"
        ]].copy()
        matches.insert(0, "superseded_history", label)
        matches["present_in_corrected_history"] = matches.source_session_id.isin(history_ids)
        demand(not matches.present_in_corrected_history.any(), "corrected history contains scored IDs")
        print(f"Superseded {label} history: {matches.source_session_id.nunique()} "
              f"distinct scored IDs, {len(matches)} sampled rows. "
              f"Corrected overlap: {len(held_out.intersection(history_ids))}.")
        details.append(matches)
    output.parent.mkdir(exist_ok=True, parents=True)
    pd.concat(details, ignore_index=True).to_csv(output, index=False)


def verify_sources(directory, scenario, legacy_path=None):
    """Verify native calendars, source membership and both earliest-charge profiles."""
    directory = Path(directory)
    data = ROOT / "datasets"
    verified_2020 = scenario.get("settings_file") == "targeted_native_2020"
    if verified_2020:
        cfg = load_config("targeted_native_2020")
        demand(scenario["source_sites"] == cfg["source_sites"], "sites mismatch")
        demand(int(scenario["resolution_minutes"]) == int(cfg["slot_minutes"]), "cadence mismatch")
        demand(scenario["solar_location_verified"] and scenario["source_timing_verified"]
               and not scenario["solar_interpolation"], "invalid solar claims")
        history_days = int(cfg["history_days"])
    else:
        cfg = load_config("synchronized_replay")
        demand(scenario["source_site"] == cfg["source_site"], "site mismatch")
        history_days = int(load_config("forecasting")["ev_history_days"])
    source = load_acn_sessions(data)
    print(f"ACN decoder: {len(source)} sessions, {len(source.attrs['load_issues'])} rejected traces")
    if legacy_path is not None:
        audit_superseded_history(directory, scenario, source, legacy_path)
    cut = pd.Timestamp(scenario["window_start"])
    finish = pd.Timestamp(scenario["window_end"])
    beginning = cut - pd.Timedelta(days=history_days)
    if verified_2020:
        source = source[source.source_site.isin(cfg["source_sites"])]
        demand(cut == pd.Timestamp(cfg["window_start"], tz=cfg["zone"])
               and finish == pd.Timestamp(cfg["window_end_exclusive"], tz=cfg["zone"])
               and beginning == pd.Timestamp(scenario["ev_history_start"]), "EV time range mismatch")
    else:
        demand(cut == pd.Timestamp(cfg["window_start"]) and finish == pd.Timestamp(cfg["window_end"]),
               "EV time range mismatch")
    historical = source[(source.arrival >= beginning) & (source.departure < cut)]
    scored = source[(source.arrival >= cut) & (source.departure <= finish)]
    if not verified_2020:
        scored = scored[scored.source_site == cfg["source_site"]]
    demand(not set(historical.session_id).intersection(scored.session_id), "overlapping ACN IDs")
    slot = scenario["resolution_minutes"]
    dt = slot / 60.0
    for population, session_path, excluded_path, profile, start, end in [
        (historical, "history_sessions.csv", "history_excluded.csv", "history_ev_kw.csv.gz", beginning, cut),
        (scored, "native_sessions.csv", "scored_excluded.csv", "native_ev_kw.csv", cut, finish),
    ]:
        expected = population.sort_values(["arrival", "session_id"]).reset_index(drop=True)
        included = pd.read_csv(directory / session_path)
        excluded = pd.read_csv(directory / excluded_path)
        saved = pd.concat([included, excluded], ignore_index=True).set_index("session_id")
        demand(saved.index.is_unique and set(saved.index) == set(expected.session_id), "ACN source ID mismatch")
        saved = saved.loc[expected.session_id].reset_index()
        expected_t = pd.date_range(start, end, inclusive="left", freq=f"{slot}min").tz_convert("UTC")
        row_arrival = pd.to_datetime(expected.arrival, utc=True)
        row_departure = pd.to_datetime(expected.departure, utc=True)
        demand(row_arrival.equals(pd.to_datetime(saved.source_arrival, utc=True)), "raw arrival mismatch")
        demand(row_departure.equals(pd.to_datetime(saved.source_departure, utc=True)), "raw departure mismatch")
        demand(expected.source_file.equals(saved.source_file), "source path mismatch")
        match(expected.requested_energy_kwh, saved.requested_energy_kwh)
        match(expected.max_charging_kw, saved.max_charging_kw)
        arrival = row_arrival.dt.ceil(f"{slot}min")
        departure = row_departure.dt.floor(f"{slot}min")
        demand(arrival.equals(pd.to_datetime(saved.arrival, utc=True)), "aligned arrival mismatch")
        demand(departure.equals(pd.to_datetime(saved.departure, utc=True)), "aligned departure mismatch")
        capacity = (departure - arrival).dt.total_seconds() / 3600 * expected.max_charging_kw
        keep = (departure > arrival) & (capacity >= expected.requested_energy_kwh - 1e-9)
        demand(set(expected.session_id[keep]) == set(included.session_id), "eligibility mismatch")
        profile_frame = pd.read_csv(directory / profile)
        demand(expected_t.equals(pd.DatetimeIndex(pd.to_datetime(profile_frame.timestamp, utc=True))),
               "EV profile timestamp mismatch")
        profile_values = np.zeros((len(expected_t), len(MICROGRID_IDS)))
        for idx in expected[keep].index:
            mg = idx % len(MICROGRID_IDS)
            demand(saved.microgrid_id.iloc[idx] == MICROGRID_IDS[mg], "logical zone mismatch")
            first = expected_t.get_loc(arrival.iloc[idx])
            count = int((departure.iloc[idx] - arrival.iloc[idx]) / pd.Timedelta(minutes=slot))
            max_kw = expected.max_charging_kw.iloc[idx]
            remaining = expected.requested_energy_kwh.iloc[idx] - np.arange(count) * max_kw * dt
            profile_values[first:first + count, mg] += np.clip(remaining / dt, 0.0, max_kw)
        match(profile_values, profile_frame[list(MICROGRID_IDS)])
        print(f"{profile} verified. Native pool {len(expected)}, included {len(included)}, "
              f"excluded {len(excluded)}, energy {profile_values.sum() * dt:.9f} kWh")
    if verified_2020:
        solar_path = ROOT / scenario["solar_file"]
        expected_hash = scenario["solar_file_sha256"]
        with solar_path.open(encoding="utf-8-sig", newline="") as handle:
            meta = next(csv.DictReader(handle))
        demand(meta["Source"] == "NSRDB" and meta["Location ID"] == cfg["solar_source_id"]
               and meta["Latitude"] == cfg["solar_latitude"] and meta["Longitude"] == cfg["solar_longitude"]
               and int(meta["Time Zone"]) == int(meta["Local Time Zone"])
               == cfg["solar_source_utc_offset_hours"] == -8, "solar metadata mismatch")
        solar_start = pd.Timestamp(cfg["solar_history_start"], tz=cfg["zone"])
        demand(solar_start == pd.Timestamp(scenario["solar_history_start"]), "solar start mismatch")
        print(f"NSRDB grid ID {meta['Location ID']} at {meta['Latitude']}, {meta['Longitude']}, "
              f"UTC{meta['Local Time Zone']}, from embedded metadata")
    else:
        solar_path = data / "NREL_NSRDB/nsrdb_2017_2019_15min.csv"
        expected_hash = scenario["history"]["solar_file_sha256"]
        solar_start = pd.Timestamp("2017-01-01T00:00:00-08:00")
    demand(hashlib.sha256(solar_path.read_bytes()).hexdigest() == expected_hash,
           "solar input hash mismatch")
    raw = pd.read_csv(solar_path, skiprows=2 if verified_2020 else 0)
    times = pd.to_datetime(raw[["Year", "Month", "Day", "Hour", "Minute"]])
    times = times.dt.tz_localize("Etc/GMT+8").dt.tz_convert("UTC")
    capacities = load_config("scenarios")["pv_capacity_kw"]
    demand(capacities == scenario["pv_capacity_kw_by_mg"], "capacity mismatch")
    for name, start, end in [
        ("history_pv_kw.csv.gz", solar_start, cut), ("native_pv.csv", cut, finish)
    ]:
        use = (times >= start) & (times < end)
        frame = pd.read_csv(directory / name)
        observed = pd.to_datetime(frame.timestamp, utc=True)
        expected = pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"),
                                 inclusive="left", freq=f"{slot}min")
        demand(times[use].reset_index(drop=True).equals(observed)
               and pd.DatetimeIndex(observed).equals(expected), "solar timestamp mismatch")
        match(np.outer(raw.loc[use, "GHI"].clip(0, 1000) / 1000,
                       [capacities[m] for m in MICROGRID_IDS]), frame[list(MICROGRID_IDS)])
        print(f"{name} verified against {len(frame)} input rows at fixed UTC-8")
    if not verified_2020:
        print("Solar coordinates and clock remain unverified.")


def verify_scenario_trace(directory, intervals, horizon_slots):
    """Recompute branch-specific scenario digests directly from the archived numeric inputs."""
    fields = ["parent_raw_scenario_sha256", "joint_scenario_sha256", "structured_ev_scenario_sha256"]
    sources = intervals[intervals.joint_scenario_sha256.notna()].copy()
    demand(set(sources.case) == {"C10_DC_JOINT_RISK_P2P"}, "unexpected case in risk inputs")
    demand(intervals.joint_scenario_sha256.notna().equals(
        intervals.case.eq("C10_DC_JOINT_RISK_P2P") & intervals.optimizer_status.eq("optimal")),
        "scenario metadata does not cover every C10 solve")
    sources["timestamp"] = pd.to_datetime(sources.timestamp, utc=True)
    by_time = sources.groupby("timestamp")
    demand((by_time.size() == len(MICROGRID_IDS)).all() and (by_time[fields].nunique() == 1).all().all(),
           "inconsistent hashes within an interval")
    lookup = by_time.first()
    seen = set()
    with gzip.open(directory / "c10_scenario_inputs.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            stamp = pd.Timestamp(record["timestamp"]).tz_convert("UTC")
            demand(stamp in lookup.index and stamp not in seen, "missing or repeated C10 origin")
            seen.add(stamp)
            parent, joint = record["parent"], record["joint"]
            pv, ev, probabilities = [np.asarray(parent[n]) for n in ("pv_kw", "ev_kw", "probabilities")]
            demand(pv.shape == ev.shape == (30, 5, horizon_slots), "unexpected parent dimensions")
            match(probabilities, np.full(30, 1 / 30))
            raw_digest = digest([np.round(x, 12).tolist() for x in (pv, ev, probabilities)]
                                + [parent["metadata"]])
            demand(raw_digest == parent["sha256"] == lookup.at[stamp, fields[0]], "parent digest mismatch")
            meta = joint["metadata"]
            demand(meta["parent_raw_scenario_sha256"] == raw_digest, "parent reference mismatch")
            demand(meta["structured_ev_scenario_hash"] == lookup.at[stamp, fields[2]],
                   "structured EV digest reference mismatch")
            joint_pv, joint_ev = np.asarray(joint["pv_kw"]), np.asarray(joint["ev_kw"])
            match(joint["probabilities"], probabilities)
            match(joint_pv[:, :, 0], np.tile(meta["current_pv_kw"], (30, 1)))
            match(joint_ev[:, :, 0], np.zeros((30, 5)))
            match(joint_pv[:, :, 1:], pv[:, :, :-1])
            match(joint_ev[:, :, 1:], np.maximum(ev - meta["known_connected_ev_kw"], 0)[:, :, :-1])
            joint_digest = digest({
                "pv_kw": np.round(joint_pv, 12).tolist(),
                "ev_kw": np.round(joint_ev, 12).tolist(),
                "probabilities": np.round(probabilities, 15).tolist(),
                "metadata": meta,
            })
            demand(joint_digest == joint["sha256"] == lookup.at[stamp, fields[1]], "joint digest mismatch")
    demand(seen == set(lookup.index) and seen, "incomplete C10 scenario trace")
    print(f"{len(seen)} C10 origins. Parent and aligned scenario hashes recomputed. "
          "Structured component identifiers checked by reference.")


def verify_metrics(directory, scenario):
    """Check all numeric R06 and R06B replay tables using scenario metadata."""
    directory = Path(directory)
    model = load_config(scenario.get("settings_file", "base"))
    horizon_slots = int(model["horizon_slots"])
    def read(name):
        return pd.read_csv(directory / (name + ".csv"), low_memory=False)

    metrics = read("case_metrics").set_index("case")
    intervals = read("case_interval_results")
    sessions = read("case_session_results")
    accepted = read("native_sessions").set_index("session_id")
    network = read("network_results")
    settlement = read("settlement_results")
    daily = read("daily_local")
    table = read("Table_R06_Synchronized_Replay").set_index("case")
    duration = scenario["resolution_minutes"] / 60
    solar = read("native_pv")
    for name in ("point_forecast_coverage", "probabilistic_coverage"):
        frame = read(name)
        demand(len(frame) == 2 * len(MICROGRID_IDS) * horizon_slots
               and set(frame.horizon_step) == set(range(1, horizon_slots + 1))
               and set(frame.target) == {"pv_kw", "ev_kw"}
               and set(frame.microgrid_id) == set(MICROGRID_IDS)
               and not frame.duplicated(["target","horizon_step","microgrid_id"]).any(),
               "forecast coverage shape mismatch")
        demand(frame.empirical_coverage.between(0.0, 1.0).all(), "coverage out of range")
        demand((frame.rows == len(solar) - frame.horizon_step).all(), "incomplete forecast origins")
        print(f"{name}: {len(frame)} series, each has all in-window origins at the specified lead")
    demand(not intervals.duplicated(["case", "microgrid_id", "timestamp"]).any(), "duplicate intervals")
    demand(set(intervals.case) == set(metrics.index) == set(table.index), "case set mismatch")
    times = pd.to_datetime(solar.timestamp, utc=True)
    last_full_horizon = times.iloc[-1] - pd.Timedelta(minutes=horizon_slots * scenario["resolution_minutes"])
    for case, g in intervals.groupby("case"):
        demand(set(g.optimizer_status) == {"baseline", "optimal"}, "unexpected solve status")
        active = g[g.optimizer_status == "optimal"]
        last_solve = pd.to_datetime(active.timestamp, utc=True).max()
        demand(last_solve <= last_full_horizon, "late optimizer solve needs out-of-window predictions")
        print(f"{case} solved {active.timestamp.nunique()} origins, last at {last_solve}, "
              f"latest fully observed forecast origin {last_full_horizon}")
        states = network[(network.case == case) & (network.network_record_type == "interval_state")]
        trades = network[(network.case == case) & (network.network_record_type == "trade")]
        amounts = settlement[settlement.case == case].set_index("trade_id")
        case_sessions = sessions[sessions.case == case].set_index("session_id")
        demand(set(case_sessions.index) == set(accepted.index), "missing sessions")
        match(case_sessions.loc[accepted.index].requested_energy_kwh, accepted.requested_energy_kwh)
        match(case_sessions.served_energy_kwh, case_sessions.requested_energy_kwh)
        demand(not states.timestamp.duplicated().any() and set(states.timestamp) == set(g.timestamp)
               and len(states) == len(solar), "missing network states")
        demand(states.post_converged.all() and states.base_network_feasible.all()
               and states.network_interval_feasible.all(), "infeasible network state")
        demand(len(amounts) == len(trades) and amounts.index.is_unique
               and set(amounts.index) == set(trades.trade_id), "trade IDs mismatch")
        match(amounts.sent_mwh, amounts.received_mwh + amounts.loss_mwh, atol=0)
        match(amounts.buyer_payment_microcurrency,
              amounts.network_charge_microcurrency + amounts.seller_credit_microcurrency, atol=0)
        for source, dest in [("approved_sent_kwh", "sent_mwh"), ("received_kwh", "received_mwh")]:
            match(trades[source] * 1e6, amounts.loc[trades.trade_id, dest], atol=0.500001)
        match(g.pivot(index="timestamp", columns="microgrid_id", values="pv_available_kwh"),
              solar[list(MICROGRID_IDS)].values * duration)
        match(g.scheduled_kwh + g.p2p_sent_kwh + g.pv_curtailment_kwh,
              g.pv_available_kwh + g.grid_import_kwh + g.p2p_delivered_kwh)
        match(g.p2p_delivered_kwh.sum(), trades.received_kwh.sum())
        match(g.p2p_sent_kwh.sum(), trades.approved_sent_kwh.sum())
        t = pd.to_datetime(g.timestamp, utc=True).dt.tz_convert("America/Los_Angeles")
        price = np.select([t.dt.hour.between(16, 20), t.dt.hour.between(8, 15)], [0.28, 0.18], default=0.12)
        daily_case = daily[daily.case == case].sort_values("day")
        for field, saved in [("grid_import_kwh", "grid_import_kwh"), ("p2p_delivered_kwh", "delivered_p2p_kwh")]:
            match(g.groupby(t.dt.date)[field].sum(), daily_case[saved])
        recalc = {
            "requested_kwh": accepted.requested_energy_kwh.sum(),
            "served_kwh": g.scheduled_kwh.sum(),
            "grid_import_kwh": g.grid_import_kwh.sum(),
            "p2p_delivered_kwh": g.p2p_delivered_kwh.sum(),
            "p2p_sent_kwh": g.p2p_sent_kwh.sum(),
            "peak_grid_kw": g.groupby("timestamp").grid_import_kwh.sum().max() / duration,
            "grid_energy_cost": np.dot(price, g.grid_import_kwh),
            "reliability": g.scheduled_kwh.sum() / accepted.requested_energy_kwh.sum(),
            "deadline_completion_rate": case_sessions.deadline_complete.mean(),
            "post_screen_violations": states.post_voltage_violations.sum() + states.post_current_violations.sum(),
            "interval_energy_balance_error_kwh": abs(g.pv_used_kwh.sum() + g.grid_import_kwh.sum()
                - g.scheduled_kwh.sum() - trades.loss_kwh.sum()),
            "buyer_payment": amounts.buyer_payment_microcurrency.sum() / 1e6,
            "seller_credit": amounts.seller_credit_microcurrency.sum() / 1e6,
            "network_charge": amounts.network_charge_microcurrency.sum() / 1e6,
        }
        for key, value in recalc.items():
            match(value, metrics.at[case, key])
        for key in table.columns:
            match(table.at[case, key], recalc[key])
        print(f"{case}: {len(states)} intervals, {len(g)} zone rows, {len(trades)} settlements")
        print(json.dumps({k:float(v) for k,v in recalc.items()}, sort_keys=True))
    verify_scenario_trace(directory, intervals, horizon_slots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results_validation/synchronized_replay")
    parser.add_argument("--legacy-audit", type=Path, metavar="CSV", help=(
        "Reconstruct overlaps in superseded R06 histories and write diagnostic CSV outside results."))
    args = parser.parse_args()
    directory = args.directory
    manifest = pd.read_csv(directory / "manifest.csv")
    files = {p.name for p in directory.iterdir() if p.is_file() and p.name != "manifest.csv"}
    demand(manifest.relative_path.is_unique and set(manifest.relative_path) == files,
           "incomplete archive manifest")
    for row in manifest.itertuples():
        path = directory / row.relative_path
        demand(path.is_file() and path.stat().st_size == row.bytes
               and hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256,
               f"manifest failure for {row.relative_path}")
    print(f"Matched {len(manifest)} archived digests")
    metadata = json.loads((directory / "metadata.json").read_text())
    demand(archived_config_hash_matches("synchronized_replay", metadata["config_sha256"]), "configuration mismatch")
    gates, _ = validate_synchronized_replay(directory)
    demand(all(g.passed for g in gates), f"failed gates: {[g.gate_id for g in gates if not g.passed]}")
    print(f"All {len(gates)} R06 validation gates passed")
    details = metadata["scenario"]["history"]
    prior = pd.read_csv(directory / "history_sessions.csv")
    source_digest = hashlib.sha256(json.dumps(sorted(prior.session_id)).encode()).hexdigest()
    demand(source_digest == details["history_source_ids_sha256"], "history source ID digest")
    demand(int(details["included_sessions"]) == len(prior)
           and int(details["excluded_sessions"]) == len(pd.read_csv(directory / "history_excluded.csv"))
           and int(details["candidate_sessions"]) == details["included_sessions"] + details["excluded_sessions"]
           and details["included_by_source"] == prior.groupby("source_site").size().to_dict()
           and pd.to_datetime(prior.source_departure, utc=True).max() == pd.Timestamp(details["latest_ev_departure"])
           and details["scored_id_overlap"] == 0, "history metadata mismatch")
    verify_sources(directory, metadata["scenario"], args.legacy_audit)
    verify_metrics(directory, metadata["scenario"])
    print("R06 independent output verification passed.")


if __name__ == "__main__":
    main()
