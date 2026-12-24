from __future__ import annotations

import numpy as np
import pandas as pd


def policy_stability_metrics(intervals: pd.DataFrame) -> pd.DataFrame:
    required = {"case", "timestamp", "microgrid_id", "scheduled_kwh"}
    missing = required.difference(intervals.columns)
    if missing:
        raise ValueError(f"interval frame missing stability columns: {sorted(missing)}")
    frame = intervals.copy().sort_values(["case", "microgrid_id", "timestamp"])
    frame["action_change_kwh_observed"] = frame.groupby(
        ["case", "microgrid_id"], sort=False
    )["scheduled_kwh"].diff().abs().fillna(0.0)
    rows = []
    for case, group in frame.groupby("case", sort=True):
        changes = group["action_change_kwh_observed"].to_numpy(float)
        rows.append(
            {
                "case": case,
                "mean_action_change_kwh": float(np.mean(changes)),
                "p95_action_change_kwh": float(np.quantile(changes, 0.95)),
                "total_action_change_kwh": float(np.sum(changes)),
                "schedule_reversal_count": int(np.sum(changes > 1e-9)),
            }
        )
    return pd.DataFrame(rows)
