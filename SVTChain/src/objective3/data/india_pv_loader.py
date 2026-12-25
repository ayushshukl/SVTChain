"""Loader for the India solar-power dataset used only for external validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


INDIA_TIMEZONE = "Asia/Kolkata"
INDIA_COLUMN_MAP = {
    "PlantID": "plant_id",
    "SOURCE_KEY": "inverter_id",
    "DC_POWER": "dc_power_kw_source_units",
    "DC_CORRECT": "dc_power_corrected_kw",
    "AC_POWER": "ac_power_kw_source_units",
    "DailyYield": "daily_yield_kwh_source_units",
    "TotalYield": "total_yield_kwh_source_units",
    "AmbientTemperature": "ambient_temperature_c",
    "ModuleTemperature": "module_temperature_c",
    "Irradiation": "irradiation_source_units",
    "PowerGeneration": "power_generation_engineered",
}


def _resolve_root(root: str | Path) -> Path:
    path = Path(root).expanduser().resolve()
    nested = path / "India_SolarPowerGeneration"
    return nested if nested.is_dir() else path


def _read_one(path: Path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    if "Time" not in frame:
        raise ValueError(f"{path}: missing Time column")
    timestamp_naive = pd.to_datetime(frame["Time"], dayfirst=True, errors="coerce")
    timestamp = timestamp_naive.dt.tz_localize(
        INDIA_TIMEZONE, ambiguous="raise", nonexistent="raise"
    )
    out = pd.DataFrame({"timestamp": timestamp, "split": split})
    for original, renamed in INDIA_COLUMN_MAP.items():
        if original in frame:
            out[renamed] = frame[original]
    numeric = [column for column in out if column not in {"timestamp", "split", "inverter_id"}]
    for column in numeric:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["timestamp"]).sort_values(
        ["timestamp", "plant_id", "inverter_id"], kind="stable"
    )
    out.attrs.update(
        {
            "source_file": path.as_posix(),
            "timezone": INDIA_TIMEZONE,
            "native_resolution_seconds": 900,
            "provenance": "measured_india_solar_plant_and_engineered_features",
            "research_use": "external_pv_forecasting_validation_only",
            "interpolated": False,
        }
    )
    return out.reset_index(drop=True)


def load_india_pv(root: str | Path, *, split: str = "both") -> pd.DataFrame:
    """Load train, test, or both files at native 15-minute timestamps."""

    base = _resolve_root(root)
    requested = split.casefold()
    if requested not in {"train", "test", "both"}:
        raise ValueError("split must be 'train', 'test', or 'both'")
    parts: list[pd.DataFrame] = []
    if requested in {"train", "both"}:
        parts.append(_read_one(base / "Training_Data.csv", "train"))
    if requested in {"test", "both"}:
        parts.append(_read_one(base / "Test_Data.csv", "test"))
    frame = pd.concat(parts, ignore_index=True).sort_values(
        ["timestamp", "plant_id", "inverter_id"], kind="stable"
    )
    frame.attrs.update(
        {
            "timezone": INDIA_TIMEZONE,
            "native_resolution_seconds": 900,
            "research_use": "external_pv_forecasting_validation_only",
            "physical_alignment_with_acn": False,
            "interpolated": False,
        }
    )
    return frame.reset_index(drop=True)


def aggregate_india_pv(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate inverter rows to one record per plant and timestamp."""

    required = {"timestamp", "plant_id"}
    if not required.issubset(frame):
        raise ValueError(f"India frame missing {sorted(required - set(frame.columns))}")
    sums = [
        column
        for column in ("dc_power_corrected_kw", "ac_power_kw_source_units")
        if column in frame
    ]
    means = [
        column
        for column in (
            "ambient_temperature_c",
            "module_temperature_c",
            "irradiation_source_units",
        )
        if column in frame
    ]
    aggregations: dict[str, str] = {column: "sum" for column in sums}
    aggregations.update({column: "mean" for column in means})
    if "split" in frame:
        aggregations["split"] = "first"
    result = frame.groupby(["timestamp", "plant_id"], as_index=False).agg(aggregations)
    if "inverter_id" in frame:
        counts = (
            frame.groupby(["timestamp", "plant_id"])["inverter_id"]
            .nunique()
            .rename("observed_inverter_count")
            .reset_index()
        )
        result = result.merge(counts, on=["timestamp", "plant_id"], validate="one_to_one")
    result.attrs.update(frame.attrs)
    result.attrs["aggregation"] = "sum power across inverters; mean co-timestamp sensor readings"
    return result.sort_values(["timestamp", "plant_id"], kind="stable").reset_index(drop=True)
