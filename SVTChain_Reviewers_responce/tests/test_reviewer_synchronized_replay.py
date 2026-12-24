from __future__ import annotations

import pandas as pd

from objective3.data.scenario_builder import MICROGRID_IDS
from objective3.reviewer_revision.synchronized_replay import assign_logical_zones


def _sessions(count: int = 10) -> pd.DataFrame:
    start = pd.Timestamp("2019-01-01T08:00:00-08:00")
    return pd.DataFrame(
        {
            "session_id": [f"S{index:02d}" for index in range(count)],
            "arrival": [start + pd.Timedelta(hours=index) for index in range(count)],
            "departure": [start + pd.Timedelta(hours=index + 1) for index in range(count)],
        }
    )


def test_logical_zone_assignment_is_deterministic_and_balanced() -> None:
    source = _sessions()
    first = assign_logical_zones(source.sample(frac=1.0, random_state=7))
    second = assign_logical_zones(source.sample(frac=1.0, random_state=11))
    assert first[["session_id", "microgrid_id"]].equals(second[["session_id", "microgrid_id"]])
    assert set(first["microgrid_id"]) == set(MICROGRID_IDS)
    assert first.groupby("microgrid_id").size().nunique() == 1
    assert first["native_session_timestamp_preserved"].all()


def test_logical_zone_assignment_does_not_change_native_timestamps() -> None:
    source = _sessions()
    assigned = assign_logical_zones(source)
    expected = source.sort_values(["arrival", "session_id"], kind="stable").reset_index(drop=True)
    assert assigned["arrival"].equals(pd.to_datetime(expected["arrival"]))
    assert assigned["departure"].equals(pd.to_datetime(expected["departure"]))



def _synthetic_replay(monkeypatch):
    """One day of training, one test day, and two straddling records."""
    from objective3.reviewer_revision import synchronized_replay as sync

    cut = pd.Timestamp("2019-01-01", tz="America/Los_Angeles")
    before = _sessions(6)
    before["arrival"] = pd.date_range(cut - pd.Timedelta(hours=12), periods=6, freq="h") + pd.Timedelta(minutes=3)
    before["departure"] = before.arrival + pd.Timedelta(minutes=63)
    after = before.copy()
    after.session_id = "test-" + after.session_id
    after["arrival"] += pd.Timedelta(days=1)
    after["departure"] += pd.Timedelta(days=1)
    extra = before.iloc[:2].copy()
    extra["session_id"] = ["ends-at-start", "straddles-start"]
    extra["arrival"] = cut - pd.Timedelta(hours=1)
    extra["departure"] = [cut, cut + pd.Timedelta(minutes=2)]
    sessions = pd.concat([before, after, extra], ignore_index=True)
    sessions["source_site"] = "Example"
    sessions["source_file"] = sessions.session_id + ".csv.gz"
    sessions["requested_energy_kwh"] = 1.0
    sessions["observed_delivered_energy_kwh"] = 1.0
    sessions["max_charging_kw"] = 4.0
    sessions["timezone"] = "America/Los_Angeles"
    source = pd.DataFrame({
        "timestamp": pd.date_range(cut - pd.Timedelta(days=1), periods=192, freq="15min"),
        "ghi_w_m2": 100,
    })
    existing = sync.load_config
    monkeypatch.setattr(sync, "load_config", lambda name: (
        {"ev_history_days": 1} if name == "forecasting" else existing(name)))
    monkeypatch.setattr(sync, "load_acn_sessions", lambda *_: sessions)
    monkeypatch.setattr(sync, "load_nsrdb", lambda *a, **k: source)
    monkeypatch.setattr(sync, "_sha256", lambda *_: "0" * 64)
    return sync.build_synchronized_prepared_experiment(config={
        "scenario_id": "test", "source_site": "Example",
        "window_start": str(cut), "window_end": str(cut + pd.Timedelta(days=1)),
    })


def test_native_split_drives_both_history_paths_and_respects_raw_cutoff(monkeypatch):
    from objective3 import novelty_experiments as novelty

    prepared = _synthetic_replay(monkeypatch)
    monkeypatch.setattr(novelty, "load_acn_sessions", lambda *_: (_ for _ in ()).throw(
        AssertionError("Unexpected base-scenario source reload")))
    population = prepared.native_history_sessions
    assert set(population.session_id) == {f"S{k:02d}" for k in range(6)}
    assert set(population.session_id).isdisjoint(prepared.sessions.session_id)
    assert (population.source_departure < prepared.timeline.min()).all()
    assert prepared.historical_ev_kw.timestamp.max() < prepared.timeline.min()
    assert prepared.historical_pv_kw.timestamp.max() < prepared.timeline.min()
    for frame in (population, prepared.sessions):
        assert (frame.arrival.dt.minute == 15).all()
        assert (frame.departure.dt.minute == 0).all()
    events = novelty._structured_event_history(prepared, slot_minutes=15, history_days=1, seed=1)
    positives = events[events.arrival_event > 0]
    assert len(positives) == 12 and (positives.timestamp.dt.minute == 15).all()
    assert (events.timestamp < prepared.timeline.min()).sum() == 96 * 5


def test_native_history_rejects_duplicate_and_missing_population(monkeypatch):
    import pytest
    from objective3.novelty_experiments import _structured_event_history

    prepared = _synthetic_replay(monkeypatch)
    prepared.native_history_sessions.loc[0, "session_id"] = prepared.sessions.session_id.iloc[0]
    with pytest.raises(ValueError, match="overlaps"):
        _structured_event_history(prepared, slot_minutes=15, history_days=1, seed=1)
    prepared.native_history_sessions = None
    with pytest.raises(ValueError, match="mandatory"):
        _structured_event_history(prepared, slot_minutes=15, history_days=1, seed=1)
