from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


def role_forecast_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "case",
        "microgrid_id",
        "pretrade_surplus_kwh",
        "pretrade_deficit_kwh",
        "sell_probability",
        "buy_probability",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"role frame missing columns: {sorted(missing)}")
    rows = []
    for case, group in frame.groupby("case", sort=True):
        actual_sell = group["pretrade_surplus_kwh"].to_numpy(float) > 1e-9
        predicted_sell = group["sell_probability"].to_numpy(float) >= 0.5
        actual_buy = group["pretrade_deficit_kwh"].to_numpy(float) > 1e-9
        predicted_buy = group["buy_probability"].to_numpy(float) >= 0.5
        sp, sr, sf, _ = precision_recall_fscore_support(
            actual_sell, predicted_sell, average="binary", zero_division=0
        )
        bp, br, bf, _ = precision_recall_fscore_support(
            actual_buy, predicted_buy, average="binary", zero_division=0
        )
        rows.append(
            {
                "case": case,
                "seller_precision": float(sp),
                "seller_recall": float(sr),
                "seller_f1": float(sf),
                "buyer_precision": float(bp),
                "buyer_recall": float(br),
                "buyer_f1": float(bf),
                "mean_role_confidence": float(
                    pd.to_numeric(group.get("role_confidence", 0.0), errors="coerce").fillna(0.0).mean()
                ),
            }
        )
    return pd.DataFrame(rows)
