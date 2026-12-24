from __future__ import annotations

import numpy as np
import pandas as pd

from objective3.reviewer_revision.ev_event_benchmarks import (
    binary_metrics,
    paired_day_bootstrap,
    prepare_chronological_split,
    select_validation_threshold,
)


def _event_frame(days: int = 45) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2018-01-01T00:00:00Z", periods=days * 96, freq="15min"
    )
    parts = []
    for group_index, microgrid in enumerate(("MG1", "MG2")):
        slot = np.arange(len(timestamps))
        event = (
            ((slot + group_index * 3) % 47 == 0)
            | ((slot + group_index) % 193 == 0)
        ).astype(int)
        parts.append(
            pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "microgrid_id": microgrid,
                    "arrival_event": event,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_chronological_split_is_strictly_causal_and_disjoint():
    frame = _event_frame()
    test_start = pd.Timestamp("2018-02-05T00:00:00Z")
    split = prepare_chronological_split(
        frame,
        horizon_step=4,
        slot_minutes=15,
        test_start=test_start,
        test_end=pd.Timestamp("2018-02-14T23:45:00Z"),
        training_days=15,
        calibration_days=10,
        threshold_days=10,
    )
    assert split.audit["strict_chronology"] is True
    for block in (split.train, split.calibration, split.threshold, split.test):
        assert (block["target_timestamp"] > block["forecast_origin"]).all()
        assert block["target"].nunique() == 2
    assert split.train["target_timestamp"].max() < split.calibration["target_timestamp"].min()
    assert split.calibration["target_timestamp"].max() < split.threshold["target_timestamp"].min()
    assert split.threshold["target_timestamp"].max() < split.test["forecast_origin"].min()


def test_threshold_selection_is_deterministic_and_non_vacuous():
    actual = np.array([0] * 94 + [1] * 6)
    probability = np.array([0.01] * 70 + [0.08] * 24 + [0.12] * 3 + [0.35] * 3)
    grid = [0.02, 0.05, 0.10, 0.20, 0.50]
    first = select_validation_threshold(
        actual,
        probability,
        grid,
        calibration_bins=[0.0, 0.05, 0.1, 0.2, 0.5, 1.0],
    )
    second = select_validation_threshold(
        actual,
        probability,
        reversed(grid),
        calibration_bins=[0.0, 0.05, 0.1, 0.2, 0.5, 1.0],
    )
    assert first == second
    threshold, metrics = first
    assert 0.0 < threshold < 0.5
    assert metrics["predicted_positive_rows"] > 0
    assert metrics["recall"] > 0
    assert metrics["f1"] > 0


def test_paired_bootstrap_is_deterministic_and_uses_aligned_rows():
    origins = pd.date_range("2019-01-01T00:00:00Z", periods=16, freq="6h")
    actual = np.array([0, 0, 0, 1] * 4)
    pieces = []
    for model, probability, label in (
        (
            "legacy_hgb_fixed_0p5",
            np.where(actual == 1, 0.2, 0.02),
            np.zeros_like(actual),
        ),
        (
            "validation_selected_ensemble",
            np.where(actual == 1, 0.7, 0.05),
            actual,
        ),
    ):
        pieces.append(
            pd.DataFrame(
                {
                    "forecast_origin": origins,
                    "target_timestamp": origins + pd.Timedelta(minutes=15),
                    "microgrid_id": "MG1",
                    "horizon_step": 1,
                    "actual": actual,
                    "calibrated_probability": probability,
                    "predicted_label": label,
                    "model": model,
                }
            )
        )
    predictions = pd.concat(pieces, ignore_index=True)
    first = paired_day_bootstrap(
        predictions,
        baseline_model="legacy_hgb_fixed_0p5",
        replicates=100,
        confidence=0.95,
        seed=77,
    )
    second = paired_day_bootstrap(
        predictions,
        baseline_model="legacy_hgb_fixed_0p5",
        replicates=100,
        confidence=0.95,
        seed=77,
    )
    pd.testing.assert_frame_equal(first, second)
    f1 = first.loc[first["metric"].eq("f1_difference")].iloc[0]
    assert f1["ci_lower"] > 0


def test_binary_metrics_reports_calibration_and_confusion_counts():
    metrics = binary_metrics(
        [0, 0, 1, 1],
        [0.05, 0.2, 0.7, 0.9],
        0.5,
        calibration_bins=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    assert metrics["true_positive"] == 2
    assert metrics["true_negative"] == 2
    assert metrics["f1"] == 1.0
    assert metrics["brier_score"] > 0
    assert metrics["expected_calibration_error"] >= 0


def test_native_day_split_quarantines_earlier_cross_site_date_collision():
    from objective3.reviewer_revision.ev_event_benchmarks import partition_event_sources
    # A's final date overlaps the first date for B. Reserve the day for test.
    rows = []
    for site, first in (("A", "2020-01-01"), ("B", "2020-01-20")):
        for day in pd.date_range(first, periods=20, tz="America/Los_Angeles"):
            for k in range(2):
                rows.append(dict(source_site=site, arrival=day + pd.Timedelta(hours=k),
                                 session_id=f"{site}-{day.date()}-{k}"))
    source = partition_event_sources(
        pd.DataFrame(rows), training_days=180, calibration_days=30, threshold_days=30
    )
    excluded = source.loc[source.block.eq("quarantine")]
    assert len(excluded) == 2
    assert excluded.source_site.eq("B").all()
    assert excluded.source_day.eq("2020-01-20").all()
    used = source.loc[~source.block.eq("quarantine")]
    assert used.groupby("source_day").block.nunique().max() == 1
    assert used.session_id.is_unique
    for _, group in used.groupby("source_site"):
        assert group.block.unique().tolist() == ["train", "calibration", "threshold", "test"]


def test_temporal_blocks_exclude_cross_boundary_forecasts():
    split = prepare_chronological_split(
        _event_frame(), horizon_step=8, slot_minutes=15,
        test_start=pd.Timestamp("2018-02-05T00:00:00Z"),
        test_end=pd.Timestamp("2018-02-14T23:45:00Z"),
        training_days=15, calibration_days=10, threshold_days=10,
    )
    for a, b in ((split.train, split.calibration), (split.calibration, split.threshold),
                 (split.threshold, split.test)):
        assert a.target_timestamp.max() < b.forecast_origin.min()


def test_bootstrap_matches_direct_resampling_of_all_rows():
    days = pd.date_range("2019-01-01", periods=6, freq="D", tz="UTC")
    pieces = []
    for i, day in enumerate(days):
        for j in range(1 + i):
            y = int(j == 0)
            for name, p in (("ref", 0.3), ("candidate", 0.9 if (i+j)%2 else 0.2)):
                pieces.append(dict(model=name, actual=y, calibrated_probability=p,
                                   predicted_label=int(p >= .5), horizon_step=1,
                                   microgrid_id="MG1", forecast_origin=day+pd.Timedelta(hours=j),
                                   target_timestamp=day+pd.Timedelta(hours=j, minutes=15)))
    frame = pd.DataFrame(pieces)
    scores = paired_day_bootstrap(frame, baseline_model="ref", replicates=100,
                                  confidence=.95, seed=704).set_index("metric")
    rng = np.random.default_rng(704)
    candidate = frame.loc[frame.model.eq("candidate")]
    daily = [g for _, g in candidate.groupby(candidate.target_timestamp.dt.date)]
    samples = []
    for _ in range(100):
        sample = pd.concat([daily[i] for i in rng.choice(len(days), size=len(days))])
        actual = sample.actual.to_numpy()
        labels = sample.predicted_label.to_numpy()
        forecast = sample.calibrated_probability.to_numpy()
        tp = (actual * labels).sum()
        samples.append([2*tp/(actual.sum()+labels.sum()), tp/actual.sum(),
                        ((actual-.3)**2-(actual-forecast)**2).mean()])
    for metric, vals in zip(["f1_difference", "recall_difference", "brier_reduction"],
                            np.array(samples).T, strict=True):
        np.testing.assert_allclose(
            scores.loc[metric, ["estimate_mean","ci_lower","ci_upper"]].to_numpy(float),
            [vals.mean(), *np.quantile(vals, [.025,.975])], atol=1e-13
        )


def test_all_blocks_use_first_eligible_slot_and_full_duration(monkeypatch):
    from types import SimpleNamespace
    import objective3.reviewer_revision.ev_event_benchmarks as ev
    from objective3.scheduling.state import align_sessions_to_control_grid

    rows = []
    tz = "America/Los_Angeles"
    for site in "ABCDE":
        for day in pd.date_range("2018-01-01", periods=30, tz=tz):
            # Both sessions start off-grid. Only the 1 kWh request fits after alignment.
            for req in (1.0, 3.0):
                rows.append(dict(session_id=f"{site}-{day.date()}-{req}", source_site=site,
                                 arrival=day+pd.Timedelta(hours=10, minutes=1),
                                 departure=day+pd.Timedelta(hours=11, minutes=14),
                                 requested_energy_kwh=req, observed_delivered_energy_kwh=req,
                                 max_charging_kw=3.0, timezone=tz, source_file="test"))
    source = pd.DataFrame(rows)
    monkeypatch.setattr(ev, "load_acn_sessions", lambda _: source)
    _, test, _ = ev.chronological_ev_source_partition(source)
    start = pd.Timestamp("2019-01-01", tz=tz)
    end = start + pd.Timedelta(days=2)
    raw, _ = ev.bootstrap_ev_sessions(test, start=start, end=end, seed=18)
    included, skipped = align_sessions_to_control_grid(raw, 15)
    prepared = SimpleNamespace(
        timeline=pd.date_range(start, end, freq="15min", inclusive="left"),
        scenario=SimpleNamespace(metadata={"ev_source_holdout_fraction": .3}),
        sessions=included, excluded_sessions=skipped,
    )
    tables = {}
    events = ev.build_revision_event_frame(
        prepared, slot_minutes=15, history_days=16, training_days=8,
        calibration_days=3, threshold_days=3, seed=18, source_outputs=tables,
    )
    labels = events.loc[events.arrival_event.eq(1)]
    assert set(labels.data_partition) == {"train", "calibration", "threshold", "test"}
    assert labels.timestamp.dt.strftime("%H:%M").eq("10:15").all()
    assert labels.arrival_count.eq(1).all()
    sample = tables["ev_event_session_lineage.csv"]
    assert sample.included.eq(sample.requested_energy_kwh.eq(1.0)).all()
    assert sample.groupby("source_session_id").block.nunique().max()==1
    assert sample.groupby("source_day").block.nunique().max()==1


def test_ev_reporting_gate_accepts_a_legitimate_negative_contrast():
    from objective3.reviewer_revision.revision_reporting import _ev_confusion_consistent
    detail = pd.DataFrame([
        dict(model="legacy_hgb_fixed_0p5", microgrid_id="MG1", horizon_step=1, rows=8,
             events=2, predicted_positive_rows=2, true_positive=2, false_positive=0,
             false_negative=0, true_negative=6, recall=1., precision=1., f1=1.,
             brier_score=.01,expected_calibration_error=.05),
        dict(model="validation_selected_ensemble", microgrid_id="MG1", horizon_step=1, rows=8,
             events=2, predicted_positive_rows=0, true_positive=0, false_positive=0,
             false_negative=2, true_negative=6, recall=0., precision=0., f1=0.,
             brier_score=.2,expected_calibration_error=.12),
    ])
    agg = detail.drop(columns=["microgrid_id","horizon_step"])
    assert _ev_confusion_consistent(agg, detail)
    agg.loc[1,"f1"] = .5
    assert not _ev_confusion_consistent(agg, detail)
