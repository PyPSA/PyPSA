# SPDX-License-Identifier: MIT
"""An independent exact LP check using only Python's standard library."""

from __future__ import annotations

import itertools
import sys
from collections.abc import Sequence
from fractions import Fraction as F
from functools import cache

import family

Constraint = tuple[Sequence[int], int | F]
Row = tuple[F, F, F]
Dispatch = tuple[Row, ...]


def basis(rows: Sequence[Constraint]) -> tuple[F, ...] | None:
    """Solve a square active set by exact Gaussian elimination."""
    matrix = [[F(v) for v in a] + [F(b)] for a, b in rows]
    n = len(rows)
    for j in range(n):
        pivot = next((k for k in range(j, n) if matrix[k][j]), None)
        if pivot is None:
            return None
        matrix[j], matrix[pivot] = matrix[pivot], matrix[j]
        selected = matrix[j]
        if selected[j] != 1:
            matrix[j] = selected = [x / selected[j] for x in selected]
        for k, row in enumerate(matrix):
            if j == k or row[j] == 0:
                continue
            factor = row[j]
            matrix[k] = [x - factor * y for x, y in zip(row, selected, strict=True)]
    return tuple(r[-1] for r in matrix)


def dot(left: Sequence[int], right: Sequence[F]) -> F | int:
    """Evaluate a linear form at an exact candidate vertex."""
    return sum(x * y for x, y in zip(left, right, strict=True) if x and y)


def minimum(
    dimension: int, limits: Sequence[Constraint], objective: Sequence[int]
) -> tuple[F, ...] | None:
    """Find the unique optimal vertex of the capacity-bounded region."""
    optima: set[tuple[F, ...]] = set()
    value = None
    for rows in itertools.combinations(limits, dimension):
        point = basis(rows)
        if point is None or any(dot(a, point) > b for a, b in limits):
            continue
        v = dot(objective, point)
        if value is None or v < value:
            value = v
            optima.clear()
        if v == value:
            optima.add(point)
    if not optima:
        return None
    if len(optima) != 1:
        msg = f"Non-unique dispatch at the optimum: {optima}"
        raise ValueError(msg)
    return optima.pop()


@cache
def optimize(
    case: tuple[str, float | F, float | F],
    window: int | None,
    previous: Row | None = None,
    planned: Dispatch | None = None,
    bridge: bool = False,
) -> Dispatch | None:
    """Build the full LP or a single-step LP, eliminating flex by nodal balance."""
    side, a, d = case
    a, d = F(a), F(d)
    load = 1 if side == "down" else 2
    direction = 1 if side == "down" else -1
    prices = [[1, 2, 3], [1, 2, 10]] if side == "down" else [[10, 9, 8], [10, 9, 1]]
    instants = (0, 1) if window is None else (window,)
    size = 2 * len(instants)
    limits = []
    objective = []

    def constrain(values: dict[int, int], bound: int | F) -> None:
        limits.append((tuple(values.get(i, 0) for i in range(size)), bound))

    for i, t in enumerate(instants):
        q, r = 2 * i, 2 * i + 1
        # Each generator must be within [0,1]. Tighten slow's second-hour bound.
        constrain({q: -1}, 0)
        constrain({q: 1}, 1)
        constrain({r: -1}, a - 1 if t == 1 and side == "up" else 0)
        constrain({r: 1}, a if t == 1 and side == "down" else 1)
        constrain({q: 1, r: 1}, load)
        constrain({q: -1, r: -1}, 1 - load)
        cq, cr, cf = prices[t]
        objective.extend([cq - cf, cr - cf])

    if window is None:
        constrain({0: direction, 2: direction}, direction)
        constrain({1: direction, 3: -direction}, d)
    elif window == 0:
        next_quota = planned[1][0] if planned else int(side == "up")
        constrain({0: direction}, direction * (1 - next_quota))
        if bridge:
            if planned is None:
                msg = "The ramp bridge requires a reference plan"
                raise ValueError(msg)
            constrain({1: direction}, d + direction * planned[1][1])
    else:
        if previous is None:
            msg = "The second window requires the first dispatch"
            raise ValueError(msg)
        constrain({0: direction}, direction * (1 - previous[0]))
        constrain({1: -direction}, d - direction * previous[1])
    answer = minimum(size, limits, objective)
    if answer is None:
        return None
    return tuple(
        (q, r, load - q - r) for q, r in zip(answer[::2], answer[1::2], strict=True)
    )


def check(case: tuple[str, float | F, float | F]) -> None:
    """Check each exact optimum against the closed-form dispatch."""
    full = optimize(case, None)
    if full is None:
        msg = f"Infeasible full-horizon case {case}"
        raise ValueError(msg)
    for mode in family.MODES:
        if mode == "full":
            rows = full
        else:
            first = optimize(
                case,
                0,
                planned=full if mode != "bound" else None,
                bridge=mode == "bridge",
            )
            if first is None:
                msg = f"Infeasible first window for {case} in mode {mode}"
                raise ValueError(msg)
            second = optimize(case, 1, previous=first[0])
            rows = first + (second or ())
        expected, _ = family.expected(*case, mode)
        if [list(row) for row in rows] != expected:
            msg = f"{case} in mode {mode}: expected {expected}, got {rows}"
            raise ValueError(msg)


if __name__ == "__main__":
    if not __debug__:
        msg = "Run without -O"
        raise RuntimeError(msg)
    cases = list(family.cases())
    for case in cases:
        check(case)
    sys.stdout.write(
        f"Exact optima and infeasible windows verified for {len(cases)} cases\n"
    )
