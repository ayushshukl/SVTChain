from __future__ import annotations

import pandas as pd

from objective3.forecasting.decision_focused import (
    realized_operational_cost,
    realized_operational_regret,
)


def case_decision_regret(
    metrics: pd.DataFrame,
    *,
    oracle_case: str,
) -> pd.DataFrame:
    if "case" not in metrics:
        raise ValueError("case metrics require a case column")
    work = metrics.copy()
    work["realized_operational_cost"] = realized_operational_cost(work)
    oracle_rows = work.loc[work["case"].eq(oracle_case)]
    if len(oracle_rows) != 1:
        raise ValueError("exactly one oracle case row is required")
    oracle_cost = float(oracle_rows["realized_operational_cost"].iloc[0])
    work["operational_regret"] = work["realized_operational_cost"].map(
        lambda value: realized_operational_regret(float(value), oracle_cost)
    )
    work["oracle_case"] = oracle_case
    return work
