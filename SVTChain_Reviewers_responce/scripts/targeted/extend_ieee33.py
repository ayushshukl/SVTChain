"""Extend the 64 h archive through the end of local day three, without rerunning the full sweep."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from objective3.tsg_extension.ieee33 import (
    _case_sources, _local_replay_window, evaluate_replay_intervals, summarize_replay_states,
)

CONFIG = ROOT / "configs/tsg_extension/ieee33.yaml"
BASE = ROOT / "results/intermediate"
NOVELTY = ROOT / "results_transaction_authoritative"
OLD = ROOT / "results_tsg_extension/ieee33/ieee33_interval_results.csv"
OUT = ROOT / "results_targeted/operating/ieee33"
KEYS = ["case", "loading_scale", "timestamp"]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exact_schedule(frame, cases, scales, index):
    expected = pd.MultiIndex.from_product([cases, scales, index])
    actual = pd.MultiIndex.from_frame(frame[KEYS])
    if not actual.is_unique or len(expected) != len(actual) or not actual.isin(expected).all():
        raise ValueError("replay keys do not match the complete expected grid")


def compare_overlap(checks, old):
    left = checks.set_index(KEYS)
    right = old.set_index(KEYS).loc[left.index]
    audit = []
    for col in old.columns.difference(KEYS + ["runtime_ms"]):
        delta = (left[col].astype(float) - right[col].astype(float)).abs()
        tolerance = 1e-7 if col.endswith("_a") else 1e-10
        if delta.isna().any() or delta.max() > tolerance:
            raise ValueError(f"overlap mismatch in {col}, largest delta {delta.max()}")
        audit.append(dict(field=col, comparisons=len(delta), maximum_absolute_difference=delta.max(),
                          tolerance=tolerance))
    return pd.DataFrame(audit)


def group_identical_no_trade_inputs(tail, tail_trades, cfg):
    """An exact, lossless cache for repeated AC problems with zero proposals."""
    # With no trades, the base injections, mapped buses and background scale
    # fully determine each AC solution. Keep every interval in the exported
    # time series and identify the representative input for every reused solve.
    if tail_trades.network_record_type.ne("interval_state").any():
        raise ValueError("tail contains actual trades; solve those independently")
    dt = float(cfg["interval_minutes"]) / 60.0
    grid = tail.pivot(index=["case", "timestamp"], columns="microgrid_id",
                      values=["local_pv_used_kwh", "scheduled_kwh"])
    injections = (grid["local_pv_used_kwh"] - grid["scheduled_kwh"]) / dt
    if not np.isfinite(injections.to_numpy()).all():
        raise ValueError("non-finite tail injections")
    keys = injections.columns.tolist()
    ids = injections.groupby(keys, sort=False).ngroup().rename("pattern_id")
    tags = injections.join(ids).reset_index()
    representatives = tags.drop_duplicates("pattern_id")[["case", "timestamp", "pattern_id"]]
    audit = tags.merge(representatives.rename(columns={"case":"solver_case","timestamp":"solver_timestamp"}),
                       on="pattern_id", validate="many_to_one")
    return representatives, audit


def expand_cached_solutions(chunk, audit):
    solved = chunk.copy()
    solved["timestamp"] = pd.to_datetime(solved["timestamp"], utc=True)
    times = audit[["case","timestamp","pattern_id","solver_case","solver_timestamp"]]
    mapped = times.merge(solved.rename(columns={"case":"solver_case","timestamp":"solver_timestamp"}),
                         on=["solver_case", "solver_timestamp"], validate="many_to_one", how="left")
    if mapped.loading_scale.isna().any():
        raise ValueError("missing representative AC input")
    mapped["reused_identical_solve"] = (mapped.case.ne(mapped.solver_case)
                                          | mapped.timestamp.ne(mapped.solver_timestamp))
    mapped.loc[mapped["reused_identical_solve"], "runtime_ms"] = np.nan
    return mapped


def main():
    start = time.monotonic()
    cfg = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    cases, scales = cfg["cases"], cfg["loading_scales"]
    intervals, network = _case_sources(NOVELTY, BASE)
    frame, trades, first, end = _local_replay_window(intervals, network, cfg)
    del intervals, network
    old = pd.read_csv(OLD)
    old["timestamp"] = pd.to_datetime(old.timestamp, utc=True).dt.tz_convert(first.tz)
    step = pd.Timedelta(minutes=cfg["interval_minutes"])
    old_end = old.timestamp.max() + step
    old_idx = pd.date_range(first, old_end, freq=step, inclusive="left")
    full_idx = pd.date_range(first, end, freq=step, inclusive="left")
    exact_schedule(old, cases, scales, old_idx)
    if len(old_idx) != 256 or len(full_idx) != 288:
        raise ValueError("this extension is specific to the January 2019 archived replay")
    key_qty = trades[trades.network_record_type.eq("trade")].groupby(["case", "timestamp"]).proposed_kwh.sum()
    old_qty = key_qty.reindex(pd.MultiIndex.from_frame(old[["case", "timestamp"]]), fill_value=0)
    np.testing.assert_allclose(old_qty.to_numpy(), old.proposed_trade_kwh.to_numpy(), atol=1e-11, rtol=0)
    print(f"Checked all {len(old)} archived proposed energies. Local range {first} to {end} exclusive.")
    print("Re-solving one active overlap slot per case and scale before extending.")
    # The largest proposal by case exercises the trade path in the overlap.
    working = old.loc[old.loading_scale.eq(scales[0])].copy()
    overlap_keys = working.loc[working.groupby("case").proposed_trade_kwh.idxmax(), ["case", "timestamp"]]
    if not (working.groupby("case").proposed_trade_kwh.max() > 0).all():
        raise ValueError("missing active overlap")
    overlap = evaluate_replay_intervals(frame.merge(overlap_keys, on=["case", "timestamp"]),
                                        trades.merge(overlap_keys, on=["case", "timestamp"]), cfg)
    overlap["timestamp"] = pd.to_datetime(overlap.timestamp, utc=True).dt.tz_convert(first.tz)
    if len(overlap) != len(cases) * len(scales):
        raise ValueError("active overlap does not cover every case and load")
    compare_overlap(overlap, old).to_csv(OUT / "overlap_check.csv", index=False)
    overlap.to_csv(OUT / "overlap_raw_check_only.csv", index=False)
    print(f"Overlap verified for {len(overlap)} active rows. Elapsed {time.monotonic()-start:.2f} s.")
    tail = frame.loc[frame.timestamp.ge(old_end)]
    tail_trades = trades.loc[trades.timestamp.ge(old_end)]
    representatives, audit = group_identical_no_trade_inputs(tail, tail_trades, cfg)
    audit.to_csv(OUT / "extension_source_patterns.csv", index=False)
    print(f"{len(tail)//5} case-slots share {len(representatives)} exact no-trade AC inputs per scale.")
    unique_tail = tail.merge(representatives, on=["case","timestamp"], validate="many_to_one")
    chunks = []
    for scale in scales:
        solved = evaluate_replay_intervals(unique_tail, tail_trades, dict(cfg, loading_scales=[scale]))
        chunk = expand_cached_solutions(solved, audit)
        chunks.append(chunk)
        print(f"Scale {scale}, {len(solved)} fresh solves cover {len(chunk)} slots. Elapsed {time.monotonic()-start:.2f} s.")
    extra = pd.concat(chunks, ignore_index=True)
    extra["timestamp"] = pd.to_datetime(extra.timestamp, utc=True).dt.tz_convert(first.tz)
    exact_schedule(extra, cases, scales, full_idx[256:])
    extra.to_csv(OUT / "extension_raw_solver_output.csv", index=False)
    old["source"] = "archived_64h"
    old["reused_identical_solve"] = False
    extra["source"] = "fresh_last_8h"
    merged = pd.concat([old, extra], ignore_index=True).sort_values(KEYS, ignore_index=True)
    exact_schedule(merged, cases, scales, full_idx)
    states, summary = summarize_replay_states(merged, cfg)
    # Historical and new runs are on different hosts. Never pool runtimes.
    summary = summary.drop(columns="runtime_p95_ms")
    states.to_csv(OUT / "ieee33_interval_results.csv", index=False)
    summary.to_csv(OUT / "ieee33_summary.csv", index=False)
    _, historical = summarize_replay_states(old, cfg)
    historical.to_csv(OUT / "original_64h_reclassified.csv", index=False)
    counts = states.groupby(["source", "loading_scale", "base_status"]).size().rename("n").reset_index()
    counts.to_csv(OUT / "status_counts.csv", index=False)
    sources = [CONFIG, OLD, BASE / "case_interval_results.csv", BASE / "network_validated_trades.csv",
               NOVELTY / "intermediate/novelty_case_interval_results.csv",
               NOVELTY / "intermediate/novelty_network_validated_trades.csv"]
    meta = dict(schema="svt.local-ieee33.v2", start=str(first), old_stop_exclusive=str(old_end),
                local_stop_exclusive=str(end), timezone=str(first.tz), slot_minutes=cfg["interval_minutes"],
                archived_rows=len(old), added_rows=len(extra), comparison_only_rows=len(overlap),
                additional_distinct_solves=len(representatives) * len(scales),
                exact_no_trade_cache_hits=int(extra.reused_identical_solve.sum()),
                unique_rows=len(states), status_counts={k:int(v) for k,v in states.base_status.value_counts().items()},
                source_hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
                interpretation="Base statuses partition the initial states. Numeric operating extrema use only converged power flows. Raw last iterates are retained separately.")
    (OUT / "ieee33_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
