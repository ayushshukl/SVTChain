"""Deterministic five-logical-microgrid scenario construction.

The five ACN folders are used as measured behavior pools.  Rebased sessions are
simulated scenario assignments; they do not imply that the source locations
were synchronized or electrically connected.  With one NSRDB site, each MG's
PV is a configured capacity scaling of one common measured irradiance profile.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .acn_loader import ACN_TIMEZONE, CANONICAL_SESSION_COLUMNS
from .alignment import assert_complete_sessions, build_slot_index, infer_resolution_seconds


MICROGRID_IDS = ("MG1", "MG2", "MG3", "MG4", "MG5")
EXPECTED_ACN_SITES = (
    "California_Garage_01",
    "California_Garage_02",
    "LIGO_01",
    "N_Wilson_Garage_01",
    "S_Wilson_Garage_01",
)


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    seed: int
    start: pd.Timestamp
    end: pd.Timestamp
    resolution_minutes: int
    sessions: pd.DataFrame
    ev: pd.DataFrame
    pv: pd.DataFrame
    metadata: dict


def assign_sites_to_microgrids(sessions: pd.DataFrame) -> dict[str, str]:
    sites = set(sessions["source_site"].dropna().astype(str).unique())
    if set(EXPECTED_ACN_SITES).issubset(sites):
        ordered = list(EXPECTED_ACN_SITES)
    else:
        ordered = sorted(sites, key=str.casefold)
    if len(ordered) != 5:
        raise ValueError(f"exactly five ACN behavior pools are required; found {ordered}")
    return dict(zip(MICROGRID_IDS, ordered, strict=True))


def _timestamp_in_timezone(value: str | pd.Timestamp, timezone: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize(timezone) if timestamp.tzinfo is None else timestamp.tz_convert(timezone)


def _rebase_wall_clock(
    source: pd.Timestamp,
    target_day: pd.Timestamp,
    timezone: str,
) -> pd.Timestamp:
    local = pd.Timestamp(source)
    if local.tzinfo is not None:
        local = local.tz_convert(timezone)
    naive = pd.Timestamp.combine(target_day.date(), local.time().replace(tzinfo=None))
    return naive.tz_localize(timezone, ambiguous=False, nonexistent="shift_forward")


def bootstrap_ev_sessions(
    canonical_sessions: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Bootstrap measured source-day clusters into five logical MGs.

    Sampling whole source-day clusters (preferentially matching weekday)
    preserves within-day arrivals, energy, connection durations, co-arrivals,
    and charger limits.  Only calendar placement and logical MG identity are
    simulated.
    """

    missing = set(CANONICAL_SESSION_COLUMNS) - set(canonical_sessions.columns)
    if missing:
        raise ValueError(f"canonical ACN table missing {sorted(missing)}")
    scenario_start = _timestamp_in_timezone(start, ACN_TIMEZONE)
    scenario_end = _timestamp_in_timezone(end, ACN_TIMEZONE)
    if scenario_end <= scenario_start:
        raise ValueError("scenario end must be later than start")

    mapping = assign_sites_to_microgrids(canonical_sessions)
    rng = np.random.default_rng(int(seed))
    target_days = pd.date_range(
        scenario_start.normalize(),
        (scenario_end - pd.Timedelta(nanoseconds=1)).normalize(),
        freq="D",
    )
    output: list[dict] = []
    sample_counter = 0
    for microgrid_id, source_site in mapping.items():
        pool = canonical_sessions.loc[canonical_sessions["source_site"] == source_site].copy()
        arrivals = pd.to_datetime(pool["arrival"], errors="raise")
        pool["_source_day"] = arrivals.dt.date
        pool["_source_weekday"] = arrivals.dt.dayofweek
        grouped = {day: group.copy() for day, group in pool.groupby("_source_day", sort=True)}
        if not grouped:
            raise ValueError(f"behavior pool {source_site!r} is empty")
        by_weekday: dict[int, list] = {}
        for day, group in grouped.items():
            weekday = int(group["_source_weekday"].iloc[0])
            by_weekday.setdefault(weekday, []).append(day)
        all_days = sorted(grouped)

        for target_day in target_days:
            candidate_days = by_weekday.get(int(target_day.dayofweek), all_days)
            source_day = candidate_days[int(rng.integers(0, len(candidate_days)))]
            cluster = grouped[source_day].sort_values("arrival", kind="stable")
            for _, source_row in cluster.iterrows():
                original_arrival = pd.Timestamp(source_row["arrival"])
                original_departure = pd.Timestamp(source_row["departure"])
                duration = original_departure.tz_convert("UTC") - original_arrival.tz_convert("UTC")
                arrival = _rebase_wall_clock(original_arrival, target_day, ACN_TIMEZONE)
                departure = arrival.tz_convert("UTC") + duration
                departure = departure.tz_convert(ACN_TIMEZONE)
                sample_counter += 1
                output.append(
                    {
                        "session_id": f"{microgrid_id}-S{sample_counter:06d}",
                        "source_site": source_site,
                        "arrival": arrival,
                        "departure": departure,
                        "requested_energy_kwh": float(source_row["requested_energy_kwh"]),
                        "observed_delivered_energy_kwh": float(
                            source_row["observed_delivered_energy_kwh"]
                        ),
                        "max_charging_kw": float(source_row["max_charging_kw"]),
                        "timezone": ACN_TIMEZONE,
                        "source_file": str(source_row["source_file"]),
                        "microgrid_id": microgrid_id,
                        "source_session_id": str(source_row["session_id"]),
                        "source_day": str(source_day),
                        "scenario_seed": int(seed),
                        "provenance": "simulated_calendar_rebase_of_measured_acn_session",
                    }
                )
    result = pd.DataFrame(output)
    result = result.loc[
        (result["arrival"] >= scenario_start) & (result["departure"] <= scenario_end)
    ].copy()
    result = result.sort_values(["arrival", "microgrid_id", "session_id"], kind="stable").reset_index(
        drop=True
    )
    if result.empty:
        raise ValueError("no bootstrapped sessions are complete inside the scenario window")
    assert_complete_sessions(result, scenario_start, scenario_end)
    return result, mapping


def _complete_source_days(
    pv: pd.DataFrame,
    resolution_minutes: int,
) -> dict[object, pd.DataFrame]:
    working = pv.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"], errors="raise")
    working["_source_day"] = working["timestamp"].dt.date
    expected = 24 * 60 // resolution_minutes
    result: dict[object, pd.DataFrame] = {}
    for day, group in working.groupby("_source_day", sort=True):
        group = group.sort_values("timestamp", kind="stable").drop_duplicates("timestamp")
        if len(group) == expected:
            result[day] = group
    return result


def _bootstrap_measured_profile(
    profile: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    seed: int,
    resolution_minutes: int,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    native_seconds = infer_resolution_seconds(profile["timestamp"])
    if native_seconds != resolution_minutes * 60:
        raise ValueError(
            f"PV native resolution is {native_seconds}s, requested scenario resolution is "
            f"{resolution_minutes * 60}s; no interpolation is allowed for measured evidence"
        )
    input_timezone = pd.DatetimeIndex(pd.to_datetime(profile["timestamp"])).tz
    output_timezone = str(input_timezone) if input_timezone is not None else ACN_TIMEZONE
    scenario_start = _timestamp_in_timezone(start, output_timezone)
    scenario_end = _timestamp_in_timezone(end, output_timezone)
    target_days = pd.date_range(
        scenario_start.normalize(),
        (scenario_end - pd.Timedelta(nanoseconds=1)).normalize(),
        freq="D",
    )
    complete_days = _complete_source_days(profile, resolution_minutes)
    if not complete_days:
        raise ValueError("PV input has no complete native-resolution day")
    all_days = sorted(complete_days)
    by_weekday: dict[int, list] = {}
    for day in all_days:
        by_weekday.setdefault(pd.Timestamp(day).dayofweek, []).append(day)
    rng = np.random.default_rng(int(seed) + 1_000_003)
    selected: list[pd.DataFrame] = []
    for target_day in target_days:
        candidate_days = by_weekday.get(int(target_day.dayofweek), all_days)
        source_day = candidate_days[int(rng.integers(0, len(candidate_days)))]
        source_frame = complete_days[source_day]
        target_index = pd.date_range(
            target_day,
            target_day + pd.Timedelta(days=1),
            freq=f"{resolution_minutes}min",
            inclusive="left",
        )
        rebased = source_frame.reset_index(drop=True).copy()
        rebased["source_timestamp"] = rebased["timestamp"].astype(str)
        rebased["timestamp"] = target_index
        rebased["source_day"] = str(source_day)
        selected.append(rebased)
    base = pd.concat(selected, ignore_index=True)
    base = base.loc[(base["timestamp"] >= scenario_start) & (base["timestamp"] < scenario_end)].copy()
    return base, scenario_start, scenario_end


def build_capacity_scaled_pv(
    measured_irradiance: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    seed: int,
    resolution_minutes: int,
    capacity_kw_by_mg: Mapping[str, float],
    source_pv_capacity_kw: float | Mapping[str, float] | None = None,
    pv_site_by_mg: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build a wide ``timestamp, MG1..MG5`` capacity-scaled PV table (kW).

    NSRDB input uses ``ghi_w_m2`` and one common measured profile. Floating-PV
    input uses ``pv_power_kw`` and may contain a ``site_id`` column. Five or
    more sites are assigned one-to-one by stable site order unless an explicit
    ``pv_site_by_mg`` mapping is supplied. A source rated capacity is mandatory
    when normalizing measured PV power; it may be one float or a site mapping.
    """

    if set(capacity_kw_by_mg) != set(MICROGRID_IDS):
        raise ValueError(f"capacity_kw_by_mg must define exactly {MICROGRID_IDS}")
    if any(float(value) <= 0 for value in capacity_kw_by_mg.values()):
        raise ValueError("all configured PV capacities must be positive")
    if "timestamp" not in measured_irradiance:
        raise ValueError("PV input requires timestamp")

    is_nsrdb = "ghi_w_m2" in measured_irradiance
    is_measured_pv = "pv_power_kw" in measured_irradiance
    if not is_nsrdb and not is_measured_pv:
        raise ValueError("PV input requires either ghi_w_m2 or pv_power_kw")

    source = measured_irradiance.copy()
    if is_nsrdb:
        source["_profile_id"] = "COMMON_NSRDB_GHI"
        site_mapping = {microgrid: "COMMON_NSRDB_GHI" for microgrid in MICROGRID_IDS}
        provenance = "derived_capacity_scaling_of_common_measured_nsrdb_ghi"
    else:
        source["_profile_id"] = (
            source["site_id"].astype(str) if "site_id" in source else "COMMON_FLOATING_PV"
        )
        available_sites = sorted(source["_profile_id"].unique(), key=str.casefold)
        if pv_site_by_mg is not None:
            if set(pv_site_by_mg) != set(MICROGRID_IDS):
                raise ValueError(f"pv_site_by_mg must define exactly {MICROGRID_IDS}")
            site_mapping = {microgrid: str(pv_site_by_mg[microgrid]) for microgrid in MICROGRID_IDS}
            missing_sites = set(site_mapping.values()) - set(available_sites)
            if missing_sites:
                raise ValueError(f"configured floating-PV sites are absent: {sorted(missing_sites)}")
        elif len(available_sites) == 1:
            site_mapping = {microgrid: available_sites[0] for microgrid in MICROGRID_IDS}
        elif len(available_sites) >= 5:
            site_mapping = dict(zip(MICROGRID_IDS, available_sites[:5], strict=True))
        else:
            site_mapping = {
                microgrid: available_sites[index % len(available_sites)]
                for index, microgrid in enumerate(MICROGRID_IDS)
            }
        if source_pv_capacity_kw is None:
            raise ValueError(
                "source_pv_capacity_kw is required to normalize measured floating-PV power"
            )
        provenance = "derived_capacity_scaling_of_measured_floating_pv_power"

    bootstrapped: dict[str, pd.DataFrame] = {}
    assignments: list[dict[str, str]] = []
    wide: pd.DataFrame | None = None
    scenario_start: pd.Timestamp | None = None
    scenario_end: pd.Timestamp | None = None
    for microgrid_id in MICROGRID_IDS:
        profile_id = site_mapping[microgrid_id]
        if profile_id not in bootstrapped:
            profile = source.loc[source["_profile_id"] == profile_id].copy()
            base, current_start, current_end = _bootstrap_measured_profile(
                profile,
                start=start,
                end=end,
                seed=seed + len(bootstrapped) * 104_729,
                resolution_minutes=resolution_minutes,
            )
            bootstrapped[profile_id] = base
            scenario_start = current_start if scenario_start is None else scenario_start
            scenario_end = current_end if scenario_end is None else scenario_end
        base = bootstrapped[profile_id]
        if is_nsrdb:
            normalized = pd.to_numeric(base["ghi_w_m2"], errors="coerce") / 1000.0
        else:
            if isinstance(source_pv_capacity_kw, Mapping):
                if profile_id not in source_pv_capacity_kw:
                    raise ValueError(f"source capacity missing for floating-PV site {profile_id!r}")
                source_capacity = float(source_pv_capacity_kw[profile_id])
            else:
                source_capacity = float(source_pv_capacity_kw)
            if source_capacity <= 0:
                raise ValueError("source floating-PV capacities must be positive")
            normalized = pd.to_numeric(base["pv_power_kw"], errors="coerce") / source_capacity
        if normalized.isna().any():
            raise ValueError(f"selected measured PV profile {profile_id!r} contains missing values")
        current = pd.DataFrame(
            {
                "timestamp": base["timestamp"],
                microgrid_id: (
                    float(capacity_kw_by_mg[microgrid_id]) * normalized.clip(lower=0, upper=1)
                ),
            }
        )
        wide = current if wide is None else wide.merge(current, on="timestamp", validate="one_to_one")
        assignments.extend(
            {
                "microgrid_id": microgrid_id,
                "profile_id": profile_id,
                "timestamp": str(row.timestamp),
                "source_timestamp": str(row.source_timestamp),
                "source_day": str(row.source_day),
            }
            for row in base[["timestamp", "source_timestamp", "source_day"]].itertuples(index=False)
        )
    assert wide is not None and scenario_start is not None and scenario_end is not None
    wide = wide[["timestamp", *MICROGRID_IDS]].sort_values("timestamp", kind="stable").reset_index(drop=True)
    expected_rows = len(build_slot_index(scenario_start, scenario_end, resolution_minutes))
    if len(wide) != expected_rows:
        raise AssertionError(f"PV scenario has {len(wide)} rows; expected {expected_rows}")
    wide.attrs.update(
        {
            "unit": "kW",
            "provenance": provenance,
            "quality_flag": "derived_not_directly_measured_pv_power",
            "capacity_kw_by_mg": {
                key: float(capacity_kw_by_mg[key]) for key in MICROGRID_IDS
            },
            "profile_by_mg": site_mapping,
            "source_pv_capacity_kw": source_pv_capacity_kw,
            "source_day_assignments": assignments,
            "scenario_seed": int(seed),
        }
    )
    return wide


def build_uncontrolled_ev_profile(
    sessions: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    resolution_minutes: int,
) -> pd.DataFrame:
    """Create a wide earliest-charge canonical demand realization in kW.

    This is a deterministic *derived* uncontrolled trajectory, not a claim that
    the five source sites were synchronized.  It may be used as the realized
    forecast target, baseline input, or oracle trajectory, but future rows must
    not be exposed to an operational scheduler.
    """

    required = {
        "session_id",
        "microgrid_id",
        "arrival",
        "departure",
        "requested_energy_kwh",
        "max_charging_kw",
    }
    if not required.issubset(sessions):
        raise ValueError(f"scenario sessions missing {sorted(required - set(sessions.columns))}")
    slots = build_slot_index(start, end, resolution_minutes)
    dt_hours = resolution_minutes / 60.0
    slot_end = slots + pd.Timedelta(minutes=resolution_minutes)
    energy_by_mg = {microgrid: np.zeros(len(slots), dtype=float) for microgrid in MICROGRID_IDS}

    ordered = sessions.sort_values(["arrival", "microgrid_id", "session_id"], kind="stable")
    for row in ordered.itertuples(index=False):
        microgrid_id = str(row.microgrid_id)
        if microgrid_id not in energy_by_mg:
            raise ValueError(f"unknown microgrid ID {microgrid_id!r}")
        arrival = pd.Timestamp(row.arrival)
        departure = pd.Timestamp(row.departure)
        remaining = float(row.requested_energy_kwh)
        max_kw = float(row.max_charging_kw)
        active_indices = np.flatnonzero((slot_end > arrival) & (slots < departure))
        for index in active_indices:
            overlap_start = max(slots[index], arrival)
            overlap_end = min(slot_end[index], departure)
            overlap_hours = max(
                0.0,
                (overlap_end.tz_convert("UTC") - overlap_start.tz_convert("UTC")).total_seconds()
                / 3600.0,
            )
            delivered = min(remaining, max_kw * overlap_hours)
            if delivered > 0:
                energy_by_mg[microgrid_id][index] += delivered
                remaining -= delivered
            if remaining <= 1e-10:
                break
        if remaining > 1e-8:
            raise AssertionError(
                f"canonical session {row.session_id} cannot deliver {remaining:.12g} kWh "
                "inside its measured connection window at its derived max power"
            )

    result = pd.DataFrame({"timestamp": slots})
    for microgrid_id in MICROGRID_IDS:
        result[microgrid_id] = energy_by_mg[microgrid_id] / dt_hours
    reconstructed = float(result[list(MICROGRID_IDS)].sum().sum() * dt_hours)
    requested = float(pd.to_numeric(sessions["requested_energy_kwh"], errors="raise").sum())
    if not math.isclose(reconstructed, requested, rel_tol=0.0, abs_tol=1e-8):
        raise AssertionError(
            f"uncontrolled EV profile energy {reconstructed} != requested {requested}"
        )
    result.attrs.update(
        {
            "unit": "kW interval-average",
            "provenance": "derived_uncontrolled_earliest_charge_from_canonical_acn_sessions",
            "future_visibility": "actual_target_or_oracle_only; operational access must be causal",
            "requested_energy_kwh": requested,
            "reconstructed_energy_kwh": reconstructed,
        }
    )
    return result


def scenario_fingerprint(
    sessions: pd.DataFrame,
    pv: pd.DataFrame,
    metadata: Mapping,
    ev: pd.DataFrame | None = None,
) -> str:
    def records(frame: pd.DataFrame) -> list[dict]:
        stable = frame.copy()
        for column in stable.select_dtypes(include=["datetimetz", "datetime"]).columns:
            stable[column] = stable[column].map(lambda value: pd.Timestamp(value).isoformat())
        return stable.where(pd.notna(stable), None).to_dict(orient="records")

    payload = {
        "metadata": dict(metadata),
        "sessions": records(sessions),
        "ev": [] if ev is None else records(ev),
        "pv": records(pv),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_five_microgrid_scenario(
    canonical_sessions: pd.DataFrame,
    measured_irradiance: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    seed: int,
    resolution_minutes: int,
    capacity_kw_by_mg: Mapping[str, float],
    source_pv_capacity_kw: float | Mapping[str, float] | None = None,
    pv_site_by_mg: Mapping[str, str] | None = None,
    scenario_id: str | None = None,
) -> Scenario:
    """Construct one deterministic, traceable, five-MG matched scenario."""

    sessions, site_mapping = bootstrap_ev_sessions(
        canonical_sessions, start=start, end=end, seed=seed
    )
    pv = build_capacity_scaled_pv(
        measured_irradiance,
        start=start,
        end=end,
        seed=seed,
        resolution_minutes=resolution_minutes,
        capacity_kw_by_mg=capacity_kw_by_mg,
        source_pv_capacity_kw=source_pv_capacity_kw,
        pv_site_by_mg=pv_site_by_mg,
    )
    ev = build_uncontrolled_ev_profile(
        sessions,
        start=start,
        end=end,
        resolution_minutes=resolution_minutes,
    )
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    identifier = scenario_id or f"S{int(seed):06d}"
    pv_source_day_mapping: dict[str, str] = {}
    for assignment in pv.attrs.get("source_day_assignments", []):
        target_day = str(pd.Timestamp(assignment["timestamp"]).date())
        source_day = str(assignment["source_day"])
        profile_id = str(assignment.get("profile_id", "COMMON"))
        key = f"{profile_id}|{target_day}"
        previous = pv_source_day_mapping.setdefault(key, source_day)
        if previous != source_day:
            raise AssertionError(f"multiple measured PV source days mapped to {key}")
    metadata = {
        "schema_version": "objective3-scenario-v1",
        "scenario_id": identifier,
        "seed": int(seed),
        "window_start": start_ts.isoformat(),
        "window_end": end_ts.isoformat(),
        "window_end_semantics": "exclusive for slots; session departure may equal end",
        "resolution_minutes": int(resolution_minutes),
        "logical_microgrid_to_source_site": site_mapping,
        "source_site_to_logical_microgrid": {site: mg for mg, site in site_mapping.items()},
        "pv_capacity_kw_by_mg": {key: float(capacity_kw_by_mg[key]) for key in MICROGRID_IDS},
        "pv_profile_target_day_to_measured_source_day": pv_source_day_mapping,
        "pv_profile_by_mg": pv.attrs.get("profile_by_mg", {}),
        "source_pv_capacity_kw": pv.attrs.get("source_pv_capacity_kw"),
        "ev_provenance": "measured ACN behavior bootstrapped by source-day cluster",
        "pv_provenance": pv.attrs.get("provenance", "unavailable"),
        "pv_schema": "timestamp plus MG1..MG5 in kW",
        "ev_schema": "timestamp plus MG1..MG5 in derived interval-average kW",
        "ev_future_visibility": "actual target/oracle only; operational scheduler receives causal observations",
        "physical_colocation_claim": False,
        "requested_energy_basis": "ACN delivered-energy proxy; unchanged by scenario construction",
        "requested_energy_kwh": float(sessions["requested_energy_kwh"].sum()),
    }
    metadata["fingerprint_sha256"] = scenario_fingerprint(sessions, pv, metadata, ev)
    return Scenario(
        scenario_id=identifier,
        seed=int(seed),
        start=start_ts,
        end=end_ts,
        resolution_minutes=int(resolution_minutes),
        sessions=sessions,
        ev=ev,
        pv=pv,
        metadata=metadata,
    )
