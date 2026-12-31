# SPDX-License-Identifier: MIT
"""An independent exact LP check using only Python's standard library."""

from __future__ import annotations

import itertools
from fractions import Fraction as F
from functools import lru_cache

import family


def basis(rows):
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


def dot(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True) if x and y)


def minimum(dimension, limits, objective):
    """The feasible regions are bounded by unit capacities."""
    optima = set()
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
        raise ValueError(f"Non-unique dispatch at the optimum: {optima}")
    return optima.pop()


@lru_cache(maxsize=None)
def optimize(case, window, previous=None, planned=None, bridge=False):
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

    def constrain(values, bound):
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
            constrain({1: direction}, d + direction * planned[1][1])
    else:
        constrain({0: direction}, direction * (1 - previous[0]))
        constrain({1: -direction}, d - direction * previous[1])
    answer = minimum(size, limits, objective)
    if answer is None:
        return None
    return tuple(
        (q, r, load - q - r) for q, r in zip(answer[::2], answer[1::2], strict=True)
    )


def check(case):
    full = optimize(case, None)
    assert full is not None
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
            assert first is not None
            second = optimize(case, 1, previous=first[0])
            rows = first + (second or ())
        expected, _ = family.expected(*case, mode)
        assert [list(row) for row in rows] == expected, (case, mode, rows, expected)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cases = list(family.cases())
    for case in cases:
        check(case)
    print(f"Exact optima and infeasible windows verified for {len(cases)} cases")
