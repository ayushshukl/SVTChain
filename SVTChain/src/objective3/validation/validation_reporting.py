"""Cross-experiment validation and claim registry for the reviewer revision.

This module deliberately validates *claim boundaries* in addition to numeric
outputs.  It does not rerun the individual experiments; their dedicated
entrypoints remain the authoritative producers.  Instead, it fails closed if
any requested reviewer condition is absent, vacuous, or inconsistent with the
wording allowed in the revised manuscript.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from objective3.provenance_paths import resolve_path, matches_archived_sha256
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = "objective3.reviewer-revision-validation.v1"


@dataclass(frozen=True)
class ValidationGate:
    gate_id: str
    reviewer: str
    requirement: str
    passed: bool
    observed: str
    evidence_path: str


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON object: {path}")
    return payload


def _truth(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _gate(
    gate_id: str,
    reviewer: str,
    requirement: str,
    passed: bool,
    observed: object,
    evidence: Path,
) -> ValidationGate:
    return ValidationGate(
        gate_id=gate_id,
        reviewer=reviewer,
        requirement=requirement,
        passed=bool(passed),
        observed=str(observed),
        evidence_path=_relative(evidence),
    )


def validate_network(directory: Path, tolerance_kwh: float) -> tuple[list[ValidationGate], list[dict[str, str]]]:
    summary_path = directory / "network_optimality_summary.csv"
    metadata_path = directory / "network_optimality_metadata.json"
    summary = pd.read_csv(summary_path)
    metadata = _read_json(metadata_path)
    gates = [
        _gate(
            "NET-01",
            "R1-C2/R1-C3/R2-C5",
            "Every congestion case is initially feasible and the unscreened trade is binding.",
            _truth(summary["base_feasible"]).all()
            and (summary["full_proposal_violations"].astype(int) > 0).all(),
            f"{len(summary)} cases; violations={summary['full_proposal_violations'].astype(int).tolist()}",
            summary_path,
        ),
        _gate(
            "NET-02",
            "R1-C2/R1-C3",
            "Sequential and corrective schedules are feasible after screening.",
            _truth(summary["sequential_post_feasible"]).all()
            and _truth(summary["corrective_post_feasible"]).all(),
            "all post-dispatch states feasible",
            summary_path,
        ),
        _gate(
            "NET-03",
            "R1-C2",
            "EV service is preserved under every trade reduction.",
            _truth(summary["sequential_service_preserved"]).all()
            and _truth(summary["corrective_service_preserved"]).all(),
            "all service flags true",
            summary_path,
        ),
        _gate(
            "NET-04",
            "R1-C2",
            "AC numerical energy residual stays within the declared tolerance.",
            summary["maximum_abs_energy_identity_residual_kwh"].astype(float).max()
            <= float(tolerance_kwh),
            f"max={summary['maximum_abs_energy_identity_residual_kwh'].astype(float).max():.9f} kWh; tolerance={tolerance_kwh} kWh",
            summary_path,
        ),
        _gate(
            "NET-05",
            "R1-C2",
            "The corrective benchmark strictly improves accepted energy in every case and exposes the sequential cost penalty.",
            (summary["corrective_additional_kwh"].astype(float) > 0).all()
            and (summary["observed_sequential_cost_penalty_pct"].astype(float) >= 0).all(),
            (
                f"strict improvements={int((summary['corrective_additional_kwh'].astype(float) > 0).sum())}; "
                f"penalty range={summary['observed_sequential_cost_penalty_pct'].astype(float).min():.3f}--"
                f"{summary['observed_sequential_cost_penalty_pct'].astype(float).max():.3f}%"
            ),
            summary_path,
        ),
        _gate(
            "NET-06",
            "Claim boundary",
            "Metadata forbids presenting the corrective search as a global AC-OPF certificate.",
            "not a certified global AC-OPF" in str(metadata.get("interpretation", "")),
            metadata.get("interpretation", "missing"),
            metadata_path,
        ),
    ]
    claims = [
        {
            "claim_id": "REV-NET-01",
            "supported_claim": (
                "Six initially feasible binding feeder cases quantify the observed cost of common "
                "back-off relative to a deterministic AC-feasible corrective benchmark."
            ),
            "boundary": "Simulated scaled single-interval replay; not field data or a global AC-OPF bound.",
            "evidence_path": _relative(summary_path),
        }
    ]
    return gates, claims


def validate_iot_meter(directory: Path, minimum_trials: int, minimum_meter_rows: int) -> tuple[list[ValidationGate], list[dict[str, str]]]:
    iot_summary_path = directory / "iot_fault_summary.csv"
    iot_trials_path = directory / "iot_fault_trials.csv"
    meter_summary_path = directory / "meter_summary.csv"
    meter_trials_path = directory / "meter_trials.csv"
    metadata_path = directory / "run_metadata.json"
    iot_summary = pd.read_csv(iot_summary_path)
    iot_trials = pd.read_csv(iot_trials_path)
    meter_summary = pd.read_csv(meter_summary_path)
    meter_trials = pd.read_csv(meter_trials_path)
    metadata = _read_json(metadata_path)
    disturbed = iot_summary.loc[~iot_summary["condition"].eq("no_fault_control")]
    perturbed_meter = meter_summary.loc[~meter_summary["condition"].eq("perfect_meter_control")]
    gates = [
        _gate(
            "IOT-01",
            "R1-C4",
            "Every requested IoT fault class has nonzero exposure and at least the configured trials.",
            (disturbed["fault_exposures"].astype(int) > 0).all()
            and (disturbed["trials"].astype(int) >= int(minimum_trials)).all(),
            f"conditions={len(disturbed)}; minimum exposures={disturbed['fault_exposures'].astype(int).min()}",
            iot_summary_path,
        ),
        _gate(
            "IOT-02",
            "R1-C4",
            "All terminal records verify and all injected mutation controls are detected.",
            (iot_trials["audit_integrity_rate"].astype(float) == 1.0).all()
            and _truth(iot_trials["tamper_control_detected"]).all(),
            (
                f"verified proofs={iot_trials['audit_proofs_verified'].astype(int).sum()}; "
                f"mutation controls={len(iot_trials)}"
            ),
            iot_trials_path,
        ),
        _gate(
            "IOT-03",
            "R1-C4",
            "Energy and financial accounting remain exact under injected faults.",
            iot_trials["energy_identity_failures"].astype(int).sum() == 0
            and iot_trials["settlement_balance_failures"].astype(int).sum() == 0,
            "zero energy-identity and settlement-balance failures",
            iot_trials_path,
        ),
        _gate(
            "MTR-01",
            "R1-C5",
            "Every imperfect-meter class is exercised with nonzero exposure.",
            (perturbed_meter["fault_exposures"].astype(int) > 0).all()
            and (perturbed_meter["records"].astype(int) >= int(minimum_meter_rows)).all(),
            f"conditions={len(perturbed_meter)}; exposures each={sorted(perturbed_meter['fault_exposures'].astype(int).unique())}",
            meter_summary_path,
        ),
        _gate(
            "MTR-02",
            "R1-C5",
            "No observation outside the declared settlement rules is falsely accepted.",
            (~_truth(meter_trials["false_accept_outside_tolerance"])).all(),
            "false accepts=0",
            meter_trials_path,
        ),
        _gate(
            "MTR-03",
            "R1-C5",
            "Every meter record retains valid proof and accounting identities.",
            _truth(meter_trials["audit_proof_verified"]).all()
            and _truth(meter_trials["energy_identity_ok"]).all()
            and _truth(meter_trials["settlement_balance_ok"]).all(),
            f"records={len(meter_trials)}; all proof/identity flags true",
            meter_trials_path,
        ),
        _gate(
            "IOT-04",
            "Claim boundary",
            "Metadata identifies software injection and virtual, not measured, latency.",
            str(metadata.get("evidence_classification", "")).startswith("deterministic_software_fault_injection")
            and str(metadata.get("latency_classification", "")).startswith("deterministic_virtual_clock"),
            f"{metadata.get('evidence_classification')}; {metadata.get('latency_classification')}",
            metadata_path,
        ),
    ]
    claims = [
        {
            "claim_id": "REV-IOT-01",
            "supported_claim": "Injected delay, loss, duplication, reordering, interruption, and endpoint failures preserve eventual completion, proof integrity, and accounting under bounded recovery.",
            "boundary": "Deterministic virtual-clock software injection; not measured broker, radio, HIL, or field reliability.",
            "evidence_path": _relative(iot_summary_path),
        },
        {
            "claim_id": "REV-MTR-01",
            "supported_claim": "The declared meter guard fails closed for bias, skew, dropout, and conflicts and exposes accepted in-tolerance noise error.",
            "boundary": "Simulated perturbations of authoritative integer quantities; not calibrated physical-meter accuracy.",
            "evidence_path": _relative(meter_summary_path),
        },
    ]
    return gates, claims


def validate_synchronized_replay(directory: Path) -> tuple[list[ValidationGate], list[dict[str, str]]]:
    """Check the raw source split and claim boundaries of the exploratory R06 replay."""
    table_path = directory / "Table_R06_Synchronized_Replay.csv"
    metadata_path = directory / "metadata.json"
    table = pd.read_csv(table_path)
    metadata = _read_json(metadata_path)
    claims_meta = dict(metadata["claims"])
    scenario = metadata["scenario"]
    cut = pd.Timestamp(scenario["window_start"])
    stop = pd.Timestamp(scenario["window_end"])
    freq = f"{int(scenario['resolution_minutes'])}min"
    history_path = directory / "history_sessions.csv"
    history = pd.read_csv(history_path)
    scored = pd.read_csv(directory / "native_sessions.csv")
    daily = pd.read_csv(directory / "daily_local.csv")
    history_full = pd.concat([history, pd.read_csv(directory / "history_excluded.csv")])
    scored_full = pd.concat([scored, pd.read_csv(directory / "scored_excluded.csv")])
    overlap = set(history_full.session_id).intersection(scored_full.session_id)
    latest = pd.to_datetime(history_full.source_departure, utc=True).max()
    pv_times = pd.to_datetime(pd.read_csv(directory / "native_pv.csv").timestamp, utc=True)
    expected_times = pd.date_range(cut, stop, freq=freq, inclusive="left").tz_convert("UTC")
    aligned = pd.concat([history, scored], ignore_index=True)
    expected_days = set(expected_times.tz_convert("America/Los_Angeles").strftime("%Y-%m-%d"))
    expected_cases = {"C4_PROPOSED", "C10_DC_JOINT_RISK_P2P"}
    gates = [
        _gate(
            "SYN-01",
            "R2-C3",
            "The solar proxy uses the complete native-row calendar under an assumed clock.",
            claims_meta.get("native_timestamp_alignment") is True
            and claims_meta.get("calendar_bootstrap_used") is False
            and pd.DatetimeIndex(pv_times).equals(expected_times),
            f"solar slots={len(pv_times)}, assumed fixed UTC-8",
            directory / "native_pv.csv",
        ),
        _gate(
            "SYN-02",
            "R2-C3",
            "The two exploratory replay cases meet EV deadlines, network and balance checks.",
            len(table) == 2 and set(table.case) == expected_cases
            and (table["reliability"].astype(float) - 1.0).abs().le(1e-12).all()
            and (table["deadline_completion_rate"].astype(float) - 1.0).abs().le(1e-12).all()
            and table["post_screen_violations"].eq(0).all()
            and table["interval_energy_balance_error_kwh"].abs().le(1e-9).all(),
            f"cases={len(table)}, max balance error={table.interval_energy_balance_error_kwh.abs().max():.3g}",
            table_path,
        ),
        _gate(
            "SYN-03",
            "Claim boundary",
            "Exploratory pairing only, without a verified solar site or clock, co-metering or HIL.",
            claims_meta.get("experimental_status") == "exploratory_calendar_pairing"
            and all(claims_meta.get(k) is False for k in (
                "co_metered_ev_and_pv", "hardware_in_the_loop",
                "verified_solar_clock", "verified_solar_location"
            )),
            claims_meta.get("experimental_status", "missing"),
            metadata_path,
        ),
        _gate(
            "SYN-04",
            "R2-C3",
            "Native source IDs and times must be disjoint before resampling or grid alignment.",
            len(history) > 0 and len(scored) > 0 and not overlap
            and pd.concat([history_full, scored_full]).session_id.is_unique
            and pd.to_datetime(history_full.source_departure, utc=True).lt(cut).all()
            and pd.to_datetime(scored_full.source_arrival, utc=True).ge(cut).all()
            and pd.to_datetime(scored_full.source_departure, utc=True).le(stop).all()
            and pd.to_datetime(aligned.arrival, utc=True).equals(
                pd.to_datetime(aligned.source_arrival, utc=True).dt.ceil(freq))
            and pd.to_datetime(aligned.departure, utc=True).equals(
                pd.to_datetime(aligned.source_departure, utc=True).dt.floor(freq)),
            f"history={len(history)}, scored={len(scored)}, overlap={len(overlap)}, last raw departure={latest}",
            history_path,
        ),
        _gate(
            "SYN-05",
            "R2-C3",
            "Both cases include each Pacific calendar date exactly once.",
            set(daily.case) == expected_cases and not daily.duplicated(["case", "day"]).any()
            and all(set(group.day) == expected_days for _, group in daily.groupby("case")),
            f"local date count={len(expected_days)}, daily rows={len(daily)}",
            directory / "daily_local.csv",
        ),
    ]
    claims = [
        {
            "claim_id": "REV-SYN-01",
            "supported_claim": "An exploratory January 2019 pairing of ACN traces with a solar proxy tests service and network feasibility.",
            "boundary": "ACN and solar rows are paired under an assumed solar clock. Solar coordinates and timing are unverified. This is a software replay.",
            "evidence_path": _relative(table_path),
        }
    ]
    return gates, claims


def _ev_confusion_consistent(aggregate: pd.DataFrame, detail: pd.DataFrame) -> bool:
    """Pass legitimate positive, negative or zero contrasts on the same test cohort."""
    counts = ["rows", "events", "predicted_positive_rows", "true_positive", "false_positive",
              "false_negative", "true_negative"]
    if aggregate.empty or detail.empty or not aggregate.model.is_unique:
        return False
    if set(aggregate.model) != set(detail.model):
        return False
    for table in (aggregate, detail):
        if not (table[counts].ge(0) & table[counts].mod(1).eq(0)).all().all():
            return False
        tp, fp, fn, tn = (table[col] for col in counts[3:])
        if not (
            table.rows.gt(0) & table.rows.eq(tp+fp+fn+tn)
            & table.events.eq(tp+fn) & table.predicted_positive_rows.eq(tp+fp)
            & (table.precision - tp/(tp+fp).clip(lower=1)).abs().le(1e-10)
            & (table.recall - tp/(tp+fn).clip(lower=1)).abs().le(1e-10)
            & (table.f1 - 2*tp/(2*tp+fp+fn).clip(lower=1)).abs().le(1e-10)
            & table.brier_score.between(0,1) & table.expected_calibration_error.between(0,1)
        ).all():
            return False
    sums = detail.groupby("model")[counts].sum().reindex(aggregate.model)
    common = detail.groupby(["microgrid_id","horizon_step"])[["rows","events"]].nunique()
    return bool(
        common.eq(1).all().all()
        and (sums.to_numpy() == aggregate[counts].to_numpy()).all()
        and aggregate.events.gt(0).all() and aggregate.events.lt(aggregate.rows).all()
    )


def validate_ev(directory: Path, expected_rows: int) -> tuple[list[ValidationGate], list[dict[str, str]]]:
    aggregate_path = directory / "ev_event_metrics_aggregate.csv"
    detail_path = directory / "ev_event_metrics_per_mg_horizon.csv"
    threshold_path = directory / "ev_event_validation_thresholds.csv"
    split_path = directory / "ev_event_split_audit.csv"
    bootstrap_path = directory / "ev_event_paired_day_bootstrap.csv"
    aggregate = pd.read_csv(aggregate_path)
    detail = pd.read_csv(detail_path)
    thresholds = pd.read_csv(threshold_path)
    split = pd.read_csv(split_path)
    bootstrap = pd.read_csv(bootstrap_path)
    raw = pd.read_csv(directory / "ev_event_source_pool.csv")
    assigned = pd.read_csv(directory / "ev_event_session_lineage.csv")
    manifest = pd.read_csv(directory / "artifact_manifest.csv")
    meta = _read_json(directory / "run_metadata.json")
    baseline = "legacy_hgb_fixed_0p5"
    selected = "validation_selected_ensemble"
    options = {baseline, "seasonal_climatology_platt", "balanced_logistic_platt",
               "balanced_random_forest_platt", "balanced_hgb_platt"}
    models, horizons = options | {selected}, set(range(1,9))
    legacy = aggregate.loc[aggregate.model.eq(baseline)]
    policy = aggregate.loc[aggregate.model.eq(selected)]
    if len(legacy) != 1 or len(policy) != 1:
        raise AssertionError("EV aggregate must contain one legacy and one selected-policy row")
    required = {aggregate_path.name, detail_path.name, threshold_path.name, split_path.name,
                bootstrap_path.name, "ev_event_predictions.csv", "ev_event_source_pool.csv",
                "ev_event_session_lineage.csv", "ev_event_targets.csv", "ev_event_calibration_bins.csv"}
    exact = (
        required.issubset(manifest.path) and manifest.path.is_unique
        and _sha256(directory / "artifact_manifest.csv") == meta["artifact_manifest_sha256"]
        and all(
            Path(r.path).name == r.path and resolve_path(directory / r.path).is_file()
            and matches_archived_sha256(directory / r.path, r.sha256) for r in manifest.itertuples()
        )
    )
    retained = raw.loc[raw.block.ne("quarantine")]
    phases = ["train", "calibration", "threshold", "test"]
    keys = ["source_session_id", "source_site", "source_day", "block"]
    overlap = int((retained.groupby("source_day").block.nunique()>1).sum())
    lineage_ok = (
        raw.source_session_id.is_unique and overlap==0
        and set(assigned.block)==set(phases) and set(retained.block)==set(phases)
        and all(g.sort_values("source_day").block.drop_duplicates().tolist()==phases
                for _,g in retained.groupby("source_site"))
        and len(assigned.merge(retained[keys],on=keys,how="inner"))==len(assigned)
    )
    chronological = (
        len(split)==8 and set(split.horizon_step)==horizons
        and _truth(split.strict_chronology).all()
        and all((pd.to_datetime(split[f"{left}_last_target"], utc=True)
                 < pd.to_datetime(split[f"{right}_first_origin"], utc=True)).all()
                for left,right in zip(phases[:-1],phases[1:],strict=True))
    )
    chosen = thresholds.sort_values(
        ["validation_f1","validation_recall","validation_brier_score","model"],
        ascending=[False,False,True,True], kind="stable"
    ).drop_duplicates("horizon_step").set_index("horizon_step")
    selection_ok = (
        set(thresholds.model)==options and set(thresholds.horizon_step)==horizons
        and len(thresholds)==len(options)*len(horizons)
        and not thresholds.duplicated(["model","horizon_step"]).any()
        and thresholds.threshold.between(0,1,inclusive="neither").all()
        and {str(h):r.model for h,r in chosen.iterrows()}==meta["model_selection"]
        and all(detail.loc[detail.model.eq(selected)&detail.horizon_step.eq(h),
                           "threshold"].eq(r.threshold).all() for h,r in chosen.iterrows())
    )
    pairs = {(m,k) for m in models-{baseline}
             for k in ["recall_difference","f1_difference","brier_reduction"]}
    valid_pairs = (
        set(zip(bootstrap.candidate_model,bootstrap.metric))==pairs
        and len(bootstrap)==len(pairs) and bootstrap.baseline_model.eq(baseline).all()
        and bootstrap.cluster_count.eq(30).all() and bootstrap.bootstrap_replicates.ge(100).all()
        and bootstrap.paired_cluster_policy.eq("target_local_day").all()
        and bootstrap[["ci_lower","ci_upper","estimate_mean"]].abs().le(1).all().all()
        and bootstrap.ci_lower.le(bootstrap.ci_upper).all()
    )
    gates = [
        _gate("EV-01", "R2-C2",
              "The fixed reference, four alternatives and the selected policy have matching artifact digests.",
              set(aggregate.model)==models and aggregate.model.is_unique and exact,
              f"models={aggregate.model.nunique()}, manifest checks={exact}", aggregate_path),
        _gate("EV-02", "R2-C2",
              "Each model covers all five microgrids and all eight horizons exactly once.",
              set(detail.model)==models and set(detail.horizon_step)==horizons
              and set(detail.microgrid_id)=={f"MG{i}" for i in range(1,6)}
              and not detail.duplicated(["model","microgrid_id","horizon_step"]).any()
              and detail.groupby("model").size().eq(int(expected_rows)).all(),
              f"cells={len(detail)}", detail_path),
        _gate("EV-03", "R2-C2",
              "Source days are disjoint and validation scores determine threshold and model selection before testing.",
              lineage_ok and chronological and selection_ok,
              f"shared dates={overlap}, lineage={lineage_ok}, chronological={chronological}, validation selection={selection_ok}",
              threshold_path),
        _gate("EV-04", "R2-C2",
              "Test cohorts agree and reported scores reconcile with cell-level confusion counts regardless of direction.",
              _ev_confusion_consistent(aggregate,detail),
              f"rows per model={policy.iloc[0].rows}, positive target labels={policy.iloc[0].events}", aggregate_path),
        _gate("EV-05", "R2-C2",
              "Paired day-cluster intervals cover every candidate and metric against the fixed reference.",
              valid_pairs, f"paired rows={len(bootstrap)}", bootstrap_path),
    ]
    delta_recall = float(policy.iloc[0].recall - legacy.iloc[0].recall)
    delta_f1 = float(policy.iloc[0].f1 - legacy.iloc[0].f1)
    claims = [{
        "claim_id": "REV-EV-01",
        "supported_claim": (
            f"On the held-out EV test window, the validation-selected policy minus the fixed 0.5 "
            f"reference yielded a recall difference of {delta_recall:+.4f} and an F1 difference of {delta_f1:+.4f}."
        ),
        "boundary": "The diagnostic uses simulated calendar assignments and leaves C8–C12 schedules unchanged.",
        "evidence_path": _relative(aggregate_path),
    }]
    return gates, claims


def build_revision_report(config: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    gate_groups: list[tuple[list[ValidationGate], list[dict[str, str]]]] = [
        validate_network(
            _project_path(config["network_dir"]),
            float(config["network_ac_balance_tolerance_kwh"]),
        ),
        validate_iot_meter(
            _project_path(config["iot_meter_dir"]),
            int(config["minimum_fault_trials_per_condition"]),
            int(config["minimum_meter_trials_per_condition"]),
        ),
        validate_ev(
            _project_path(config["ev_forecasting_dir"]),
            int(config["expected_ev_microgrid_horizon_rows_per_model"]),
        ),
        validate_synchronized_replay(_project_path(config["synchronized_replay_dir"])),
    ]
    gates = [gate for group, _ in gate_groups for gate in group]
    claims = [claim for _, group in gate_groups for claim in group]
    gate_frame = pd.DataFrame([asdict(gate) for gate in gates])
    claim_frame = pd.DataFrame(claims)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "gate_count": int(len(gate_frame)),
        "passed_gate_count": int(gate_frame["passed"].sum()),
        "failed_gate_count": int((~gate_frame["passed"]).sum()),
        "all_gates_passed": bool(gate_frame["passed"].all()),
        "claim_count": int(len(claim_frame)),
    }
    return gate_frame, claim_frame, summary


def write_revision_report(config: Mapping[str, Any]) -> dict[str, Any]:
    output = _project_path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    gates, claims, summary = build_revision_report(config)
    gate_csv = output / "EXPERIMENT_VALIDATION.csv"
    claim_csv = output / "EXPERIMENT_CLAIM_MAP.csv"
    summary_json = output / "EXPERIMENT_VALIDATION_SUMMARY.json"
    gates.to_csv(gate_csv, index=False)
    claims.to_csv(claim_csv, index=False)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown = [
        "# Reviewer-revision validation",
        "",
        f"Overall: **{'PASS' if summary['all_gates_passed'] else 'FAIL'}** "
        f"({summary['passed_gate_count']}/{summary['gate_count']} gates).",
        "",
        "| Gate | Reviewer | Result | Requirement | Observed |",
        "|---|---|---:|---|---|",
    ]
    for row in gates.itertuples(index=False):
        observed = str(row.observed).replace("|", "\\|")
        requirement = str(row.requirement).replace("|", "\\|")
        markdown.append(
            f"| {row.gate_id} | {row.reviewer} | {'PASS' if row.passed else 'FAIL'} | {requirement} | {observed} |"
        )
    (output / "EXPERIMENT_VALIDATION.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    evidence_files: set[Path] = set()
    for relative in gates["evidence_path"].tolist() + claims["evidence_path"].tolist():
        path = _project_path(relative)
        if path.is_file():
            evidence_files.add(path)
    evidence_files.update({gate_csv, claim_csv, summary_json, output / "EXPERIMENT_VALIDATION.md"})
    manifest = pd.DataFrame(
        [
            {
                "relative_path": _relative(path),
                "bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
            }
            for path in sorted(evidence_files)
        ]
    )
    manifest.to_csv(output / "EXPERIMENT_EVIDENCE_MANIFEST.sha256.csv", index=False)
    if bool(config.get("require_all_gates", True)) and not summary["all_gates_passed"]:
        failed = gates.loc[~gates["passed"], "gate_id"].tolist()
        raise RuntimeError(f"reviewer-revision validation failed: {failed}")
    return summary


def load_validation_config(path: str | Path) -> dict[str, Any]:
    config_path = _project_path(path)
    return _read_json(config_path)


__all__ = [
    "ValidationGate",
    "build_revision_report",
    "load_validation_config",
    "validate_ev",
    "validate_iot_meter",
    "validate_network",
    "validate_synchronized_replay",
    "write_revision_report",
]
