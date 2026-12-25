from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from objective3.data.scenario_builder import EXPECTED_ACN_SITES, MICROGRID_IDS
from objective3.experiments import (
    FORECAST_HISTORY_POLICY,
    _history_plus_scored_window,
    build_causal_ev_history,
    chronological_ev_source_partition,
    chronological_pv_source_partition,
    prepare_experiment,
)


def _synthetic_sessions() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for site_index, site in enumerate(EXPECTED_ACN_SITES):
        for day_index, day in enumerate(pd.date_range("2020-01-01", periods=10, freq="D")):
            arrival = (day + pd.Timedelta(hours=8 + site_index)).tz_localize(
                "America/Los_Angeles"
            )
            rows.append(
                {
                    "session_id": f"{site}-{day_index}",
                    "source_site": site,
                    "arrival": arrival,
                    "departure": arrival + pd.Timedelta(hours=2),
                    "requested_energy_kwh": 1.0 + site_index / 10.0,
                    "observed_delivered_energy_kwh": 1.0 + site_index / 10.0,
                    "max_charging_kw": 2.0,
                    "timezone": "America/Los_Angeles",
                    "source_file": f"{site}/{day_index}.csv.gz",
                }
            )
    return pd.DataFrame(rows)


def test_ev_history_is_invariant_to_mutating_the_heldout_realization() -> None:
    original = _synthetic_sessions()
    training, scored, audit = chronological_ev_source_partition(
        original, holdout_fraction=0.30
    )
    mutated = original.copy()
    mutated.loc[mutated["session_id"].isin(scored["session_id"]), "requested_energy_kwh"] = 999.0
    mutated_training, _, _ = chronological_ev_source_partition(
        mutated, holdout_fraction=0.30
    )

    pd.testing.assert_frame_equal(training, mutated_training)
    first = build_causal_ev_history(
        training,
        history_end=pd.Timestamp("2021-01-01T00:00:00-08:00"),
        seed=17,
        slot_minutes=15,
        history_days=14,
    )
    second = build_causal_ev_history(
        mutated_training,
        history_end=pd.Timestamp("2021-01-01T00:00:00-08:00"),
        seed=17,
        slot_minutes=15,
        history_days=14,
    )
    pd.testing.assert_frame_equal(first, second)
    assert first.attrs["heldout_target_values_reused"] is False
    assert first.attrs["forecast_history_policy"] == FORECAST_HISTORY_POLICY
    assert all(item["strictly_chronological"] for item in audit.values())


def test_pv_history_is_invariant_to_mutating_the_scored_source_days() -> None:
    timestamp = pd.date_range(
        "2020-01-01T00:00:00-08:00", periods=10 * 96, freq="15min"
    )
    source = pd.DataFrame(
        {"timestamp": timestamp, "ghi_w_m2": np.arange(len(timestamp), dtype=float)}
    )
    start = pd.Timestamp("2020-01-08T00:00:00-08:00")
    end = pd.Timestamp("2020-01-11T00:00:00-08:00")
    history, scored, audit = chronological_pv_source_partition(
        source, scored_start=start, scored_end=end
    )
    mutated = source.copy()
    mutated.loc[mutated["timestamp"] >= start, "ghi_w_m2"] = 999_999.0
    mutated_history, _, _ = chronological_pv_source_partition(
        mutated, scored_start=start, scored_end=end
    )

    pd.testing.assert_frame_equal(history, mutated_history)
    assert history["timestamp"].max() < scored["timestamp"].min()
    assert audit["strictly_chronological"] is True


def test_forecast_frame_rejects_history_that_overlaps_the_scored_window() -> None:
    test_start = pd.Timestamp("2021-01-01T00:00:00-08:00")
    history = pd.DataFrame(
        {
            "timestamp": [test_start - pd.Timedelta(minutes=15), test_start],
            "MG1": [1.0, 2.0],
        }
    )
    scored = pd.DataFrame({"timestamp": [test_start], "MG1": [3.0]})
    with pytest.raises(ValueError, match="end strictly before"):
        _history_plus_scored_window(
            history, scored, value_column="MG1", test_start=test_start
        )


def test_prepared_histories_end_before_scored_window_and_use_prior_source_days() -> None:
    prepared = prepare_experiment()
    test_start = prepared.timeline.min()
    assert pd.to_datetime(prepared.historical_ev_kw["timestamp"]).max() < test_start
    assert pd.to_datetime(prepared.historical_pv_kw["timestamp"]).max() < test_start
    assert prepared.historical_ev_kw.attrs["heldout_target_values_reused"] is False
    assert prepared.historical_pv_kw.attrs["heldout_target_values_reused"] is False
    assert prepared.scenario.metadata["forecast_training_target_realization_reuse"] is False

    partitions = prepared.scenario.metadata["ev_source_day_partition_by_site"]
    assert len(partitions) == len(MICROGRID_IDS)
    for partition in partitions.values():
        assert pd.Timestamp(partition["training_last_source_day"]) < pd.Timestamp(
            partition["scored_first_source_day"]
        )
    pv_partition = prepared.scenario.metadata["pv_source_day_partition"]
    assert pd.Timestamp(pv_partition["training_last_source_day"]) < pd.Timestamp(
        pv_partition["scored_first_source_day"]
    )
