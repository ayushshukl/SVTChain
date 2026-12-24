from __future__ import annotations

from typing import Any, Mapping

import numpy as np


# Keep the market boundary consistent with the HiGHS feasibility
# contract. This is 0.1 mWh, below the integer-mWh gateway quantum.
NUMERICAL_TOLERANCE_KWH = 1e-7


def _field(
    row: Any,
    name: str,
    default: float = 0.0,
) -> object:
    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


def _row_context(row: Any) -> str:
    values = []
    for name in ("case", "timestamp", "microgrid_id"):
        value = _field(row, name, "")
        if value not in ("", None):
            values.append(f"{name}={value}")
    return ", ".join(values) if values else "context unavailable"


def _finite_nonnegative(
    value: object,
    name: str,
    *,
    row: Any,
    tolerance_kwh: float = NUMERICAL_TOLERANCE_KWH,
) -> float:
    result = float(value)

    if not np.isfinite(result):
        raise ValueError(
            f"{name} must be finite; got {value!r}; "
            f"{_row_context(row)}"
        )

    if result < -float(tolerance_kwh):
        raise ValueError(
            f"{name} is materially negative: {result:.17g} kWh; "
            f"tolerance={tolerance_kwh:.17g} kWh; "
            f"{_row_context(row)}"
        )

    # HiGHS can return a very small negative residual for a variable whose
    # mathematical lower bound is zero. Only values inside the declared
    # numerical tolerance are canonicalized to exactly zero.
    return 0.0 if result < 0.0 else result


def mpc_consistent_seller_quantity(
    row: Any,
    tolerance_kwh: float = NUMERICAL_TOLERANCE_KWH,
) -> float:
    """Cap physical surplus by the first-stage MPC sell decision."""

    physical = _finite_nonnegative(
        _field(row, "pretrade_surplus_kwh"),
        "pretrade_surplus_kwh",
        row=row,
        tolerance_kwh=tolerance_kwh,
    )
    planned = _finite_nonnegative(
        _field(row, "planned_sell_kwh", 0.0),
        "planned_sell_kwh",
        row=row,
        tolerance_kwh=tolerance_kwh,
    )
    quantity = min(physical, planned)
    return 0.0 if quantity <= tolerance_kwh else float(quantity)


def mpc_consistent_buyer_quantity(
    row: Any,
    tolerance_kwh: float = NUMERICAL_TOLERANCE_KWH,
) -> float:
    """Cap physical deficit by the first-stage MPC buy decision."""

    physical = _finite_nonnegative(
        _field(row, "pretrade_deficit_kwh"),
        "pretrade_deficit_kwh",
        row=row,
        tolerance_kwh=tolerance_kwh,
    )
    planned = _finite_nonnegative(
        _field(row, "planned_buy_kwh", 0.0),
        "planned_buy_kwh",
        row=row,
        tolerance_kwh=tolerance_kwh,
    )
    quantity = min(physical, planned)
    return 0.0 if quantity <= tolerance_kwh else float(quantity)


def mpc_trade_caps(
    row: Mapping[str, object],
) -> tuple[float, float]:
    return (
        mpc_consistent_seller_quantity(row),
        mpc_consistent_buyer_quantity(row),
    )
