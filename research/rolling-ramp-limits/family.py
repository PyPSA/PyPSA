# SPDX-License-Identifier: MIT
"""Closed-form dispatch and feasibility checks for a two-snapshot family."""

from __future__ import annotations

from fractions import Fraction
from math import isclose, isfinite
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from collections.abc import Iterator

NAMES = ["quota", "slow", "flex"]
MODES = ["full", "bound", "plan", "bridge"]


Case = tuple[str, float, float]
Output = TypeVar("Output", float, int | Fraction)
Result = dict[str, Any]


def require(condition: bool, message: str) -> None:
    """Reject invalid inputs or solver results even with optimizations enabled."""
    if not condition:
        raise ValueError(message)


def cases() -> Iterator[Case]:
    """Include the exact boundary at which the next window becomes feasible."""
    for side in ["down", "up"]:
        for a in [0, 1, 2, 3]:
            for k in [1, 2, 3, 4]:
                yield side, a / 8, (1 - a / 4) * k / 4


def transform(side: str, rows: list[list[Output]]) -> list[list[Output]]:
    """Mirror downward dispatch by complementing each unit's output for up ramps."""
    if side == "up":
        return [[1 - p for p in row] for row in rows]
    if side == "down":
        return rows
    raise ValueError(side)


def costs(side: str) -> list[list[int]]:
    """Return marginal costs in quota, slow and flexible generator order."""
    original = [[1, 2, 3], [1, 2, 10]]
    if side == "up":
        return [[11 - x for x in row] for row in original]
    return original


def expected(
    side: str, share: float | Fraction, rate: float | Fraction, mode: str
) -> tuple[list[list[Fraction | int]], Fraction | int | None]:
    """Use exact arithmetic. No dispatch is reported for the infeasible period."""
    a = Fraction(share)
    d = Fraction(rate)
    require(
        a >= 0 and d >= 0 and 2 * a + d <= 1, "Requires a >= 0, d >= 0, 2a + d <= 1"
    )
    dispatch: list[list[Fraction | int]]
    if mode == "bound":
        dispatch = [[1, 0, 0], [0, a, 1 - a]]
    elif mode == "plan" and 2 * a + d < 1:
        dispatch = [[a, 1 - a, 0]]
    elif mode in ["plan", "full", "bridge"]:
        dispatch = [[a, a + d, 1 - 2 * a - d], [1 - a, a, 0]]
    else:
        raise ValueError(mode)
    rows = transform(side, dispatch)
    cost = None
    if len(rows) == 2:
        cost = sum(
            x * c
            for row, prices in zip(rows, costs(side), strict=True)
            for x, c in zip(row, prices, strict=True)
        )
    return rows, cost


def near(x: float, target: float | Fraction) -> bool:
    """Compare finite values within the solver tolerance."""
    return isfinite(x) and isclose(x, float(target), abs_tol=1e-7, rel_tol=1e-9)


def verify_result(case: Case, mode: str, result: Result) -> None:
    """Check the window sequence, dispatch, costs and any pre-solved plan."""
    side, a, d = case
    dispatch, cost = expected(side, a, d, mode)
    require(
        result["status"] == ("infeasible" if cost is None else "optimal"),
        "Unexpected solver status",
    )
    require(
        result["pre_solves"] == int(mode in ["plan", "bridge"]),
        "Unexpected pre-solve count",
    )
    require(
        result["windows"] == ([[0, 1]] if mode == "full" else [[0], [1]]),
        "Unexpected optimization windows",
    )
    require(result["bridges"] == int(mode == "bridge"), "Unexpected bridge count")
    for actual, target in zip(result["p"], dispatch, strict=True):
        require(near(sum(actual), 1 if side == "down" else 2), "Unbalanced dispatch")
        require(
            all(near(x, y) for x, y in zip(actual, target, strict=True)),
            f"Expected dispatch {target}, got {actual}",
        )
    if cost is None:
        require(
            result["cost"] is None and 1 - 2 * a - d > 0,
            "Inconsistent failure cost or ramp gap",
        )
        require(result["failed_window"] == [1, 1], "Only the second window should fail")
    else:
        require(near(result["cost"], cost), "Cost disagrees with analytical optimum")
        require(result["failed_window"] is None, "Unexpected failed window")
        original = transform(side, result["p"])
        require(original[0][0] + original[1][0] <= 1 + 1e-7, "Quota exceeded")
        require(original[0][1] - original[1][1] <= d + 1e-7, "Ramp limit exceeded")
        require(original[1][1] <= a + 1e-7, "Slow generator exceeds available capacity")
    if mode in ["bridge", "plan"]:
        plan, _ = expected(side, a, d, "full")
        for actual, target in zip(result["plan"], plan, strict=True):
            require(
                all(near(x, y) for x, y in zip(actual, target, strict=True)),
                f"Expected dispatch {target}, got {actual}",
            )
    else:
        require(result["plan"] is None, "Unexpected pre-solved plan")
