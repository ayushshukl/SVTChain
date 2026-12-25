"""Monotone proportional trade back-off."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Generic, Mapping, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class BackoffResult(Generic[T]):
    factor: float
    evaluation: T
    feasible: bool
    iterations: int
    factors_checked: tuple[float, ...]
    reason: str


def apply_proportional_factor(values: Mapping[str, float], factor: float) -> dict[str, float]:
    """Scale every trade quantity by one common factor, preserving proportions."""

    if not isfinite(factor) or not 0 <= factor <= 1:
        raise ValueError("back-off factor must lie in [0, 1]")
    converted = {str(key): float(value) for key, value in values.items()}
    if any(value < 0 or not isfinite(value) for value in converted.values()):
        raise ValueError("trade quantities must be finite and non-negative")
    return {key: value * factor for key, value in converted.items()}


def monotone_backoff(
    evaluate: Callable[[float], T],
    is_feasible: Callable[[T], bool],
    *,
    factor_tolerance: float = 1e-5,
    maximum_iterations: int = 60,
) -> BackoffResult[T]:
    """Find the largest feasible common scale factor by deterministic bisection.

    Feasibility is assumed monotone between zero and the full proposal.  The
    returned factor is always a tested feasible lower bound, never an untested
    optimistic value.  If even zero trade is infeasible, the caller receives an
    explicit infeasible result rather than a misleading approved trade.
    """

    if factor_tolerance <= 0 or factor_tolerance >= 1 or not isfinite(factor_tolerance):
        raise ValueError("factor_tolerance must lie in (0, 1)")
    if maximum_iterations <= 0:
        raise ValueError("maximum_iterations must be positive")

    checked: list[float] = []
    full = evaluate(1.0)
    checked.append(1.0)
    if is_feasible(full):
        return BackoffResult(1.0, full, True, 0, tuple(checked), "full proposal feasible")

    zero = evaluate(0.0)
    checked.append(0.0)
    if not is_feasible(zero):
        return BackoffResult(
            0.0,
            zero,
            False,
            0,
            tuple(checked),
            "base network infeasible even with zero trade",
        )

    lower = 0.0
    upper = 1.0
    lower_evaluation = zero
    iterations = 0
    while upper - lower > factor_tolerance and iterations < maximum_iterations:
        midpoint = (lower + upper) / 2.0
        candidate = evaluate(midpoint)
        checked.append(midpoint)
        iterations += 1
        if is_feasible(candidate):
            lower = midpoint
            lower_evaluation = candidate
        else:
            upper = midpoint
    return BackoffResult(
        factor=lower,
        evaluation=lower_evaluation,
        feasible=True,
        iterations=iterations,
        factors_checked=tuple(checked),
        reason="full proposal backed off to maximum tested feasible lower bound",
    )
