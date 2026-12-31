# SPDX-License-Identifier: MIT
"""Closed-form dispatch and feasibility checks for a two-snapshot family."""

from __future__ import annotations

from fractions import Fraction
from math import isclose, isfinite

NAMES = ["quota", "slow", "flex"]
MODES = ["full", "bound", "plan", "bridge"]


def cases():
    """Include the exact boundary at which the next window becomes feasible."""
    for side in ["down", "up"]:
        for a in [0, 1, 2, 3]:
            for k in [1, 2, 3, 4]:
                yield side, a / 8, (1 - a / 4) * k / 4


def transform(side, rows):
    if side == "up":
        return [[1 - p for p in row] for row in rows]
    if side == "down":
        return rows
    raise ValueError(side)


def costs(side):
    original = [[1, 2, 3], [1, 2, 10]]
    if side == "up":
        return [[11 - x for x in row] for row in original]
    return original


def expected(side, share, rate, mode):
    """Use exact arithmetic. No dispatch is reported for the infeasible period."""
    a = Fraction(share)
    d = Fraction(rate)
    if a < 0 or d < 0 or 2 * a + d > 1:
        raise ValueError("Requires a >= 0, d >= 0, 2a + d <= 1")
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


def near(x, target):
    return isfinite(x) and isclose(x, float(target), abs_tol=1e-7, rel_tol=1e-9)


def verify_result(case, mode, result):
    side, a, d = case
    dispatch, cost = expected(side, a, d, mode)
    assert result["status"] == ("infeasible" if cost is None else "optimal")
    assert result["pre_solves"] == int(mode in ["plan", "bridge"])
    assert result["windows"] == ([[0, 1]] if mode == "full" else [[0], [1]])
    assert result["bridges"] == int(mode == "bridge")
    for actual, target in zip(result["p"], dispatch, strict=True):
        assert near(sum(actual), 1 if side == "down" else 2)
        assert all(near(x, y) for x, y in zip(actual, target, strict=True))
    if cost is None:
        assert result["cost"] is None and 1 - 2 * a - d > 0
        assert result["failed_window"] == [1, 1]
    else:
        assert near(result["cost"], cost)
        assert result["failed_window"] is None
        original = transform(side, result["p"])
        assert original[0][0] + original[1][0] <= 1 + 1e-7
        assert original[0][1] - original[1][1] <= d + 1e-7
        assert original[1][1] <= a + 1e-7
    if mode in ["bridge", "plan"]:
        plan, _ = expected(side, a, d, "full")
        for actual, target in zip(result["plan"], plan, strict=True):
            assert all(near(x, y) for x, y in zip(actual, target, strict=True))
    else:
        assert result["plan"] is None
