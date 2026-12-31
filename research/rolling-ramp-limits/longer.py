# SPDX-License-Identifier: MIT
"""Schedules for weighted, overlapping and truncated rolling windows."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

from family import Result, near, require, transform

if TYPE_CHECKING:
    from collections.abc import Iterator

Case = tuple[str, int, int, int]


def cases() -> Iterator[Case]:
    """Generate directions, horizons, overlap lengths and snapshot counts."""
    for side in ("down", "up"):
        for h in (1, 2, 3, 4):
            for overlap in range(h):
                yield side, h, overlap, h + 1
        for h in (3, 5, 6):
            for overlap in (0, h // 2, h - 1):
                yield side, h, overlap, 2 * h + 1


def inputs(case: Case) -> tuple[list[float], list[list[int]], float, list[float]]:
    """Return demand, prices, a ramp rate and snapshot weights."""
    side, horizon, overlap, count = case
    require(
        side in ("up", "down") and 0 <= overlap < horizon < count,
        f"Invalid rolling case {case}",
    )
    # These rational fractions all have an exact binary floating-point encoding.
    d = 1 / (2 ** ((2 * count - 3).bit_length()))
    weights = [[0.5, 1, 2, 1.5][t % 4] for t in range(count)]
    load = [0.75 + t / 64 for t in range(count - 1)] + [1.0]
    require(
        max(load) <= 1 and (count - 1) * d < min(load),
        "Demand outside the experimental range",
    )
    prices = [[1, 2, 3] for _ in range(count - 1)] + [[1, 2, 10]]
    if side == "up":
        prices = [[11 - c for c in row] for row in prices]
        load = [3 - x for x in load]
    return load, prices, d, weights


def schedule(case: Case) -> tuple[list[list[float]], float]:
    """Compute the optimal full-horizon dispatch and weighted cost."""
    side, _, _, count = case
    demand, prices, rate, weights = inputs(case)
    rows = []
    for t in range(count - 1):
        load = demand[t] if side == "down" else 3 - demand[t]
        slow = (count - 1 - t) * rate
        rows.append([0, slow, load - slow])
    rows.append([1, 0, 0])
    rows = transform(side, rows)
    total = sum(
        w * sum(x * c for x, c in zip(row, costs, strict=True))
        for w, row, costs in zip(weights, rows, prices, strict=True)
    )
    return rows, total


def compare(rows: list[list[float]], expected: list[list[float]]) -> None:
    """Check every generator output against the reference schedule."""
    for actual, target in zip(rows, expected, strict=True):
        require(
            all(near(x, y) for x, y in zip(actual, target, strict=True)),
            f"Expected dispatch {target}, got {actual}",
        )


def verify(
    case: Case, mode: str, result: Result, edges: list[dict[str, float]]
) -> None:
    """Verify the prefix, failure boundary or optimum and any ramp constraints."""
    side, horizon, overlap, count = case
    demand, _, rate, weights = inputs(case)
    plan, cost = schedule(case)
    windows = [
        list(range(start, min(start + horizon, count)))
        for start in range(0, count, horizon - overlap)
    ]
    if mode == "full":
        require(
            result["plan"] is None and result["pre_solves"] == 0, "Unexpected pre-solve"
        )
        require(
            result["windows"] == [list(range(count))],
            "Expected a single full-horizon window",
        )
    else:
        require(result["pre_solves"] == 1, "Expected one pre-solve")
        compare(result["plan"], plan)
    if mode == "plan":
        fail = next(k for k, window in enumerate(windows) if window[-1] == count - 1)
        start = windows[fail][0]
        require(result["status"] == "infeasible", "Expected an infeasible plan")
        require(
            result["failed_window"] == [start, count - 1], "Incorrect failed window"
        )
        require(
            result["windows"] == windows[: fail + 1] and result["cost"] is None,
            "Incorrect window sequence or cost for an infeasible plan",
        )
        raw = [x if side == "down" else 3 - x for x in demand[:start]]
        compare(result["p"], transform(side, [[0, x, 0] for x in raw]))
        require(raw[-1] > (count - start) * rate, "Expected a positive ramp gap")
    else:
        require(
            result["status"] == "optimal" and result["failed_window"] is None,
            "Expected an optimal result without failed windows",
        )
        require(near(result["cost"], cost), "Incorrect weighted cost")
        compare(result["p"], plan)
        if mode == "bridge":
            require(result["windows"] == windows, "Unexpected rolling window sequence")
        rows = result["p"]
        for row, load in zip(rows, demand, strict=True):
            require(near(sum(row), load), "Unbalanced dispatch")
            require(
                all(-1e-7 <= x <= 1 + 1e-7 for x in row),
                "Generator output outside capacity",
            )
        base = transform(side, rows)
        energy = sum(row[0] * w for row, w in zip(base, weights, strict=True))
        require(near(energy, weights[-1]), "Incorrect energy quota")
        require(
            all(a[1] - b[1] <= rate + 1e-7 for a, b in pairwise(base)),
            "Ramp limit exceeded",
        )
    targets = []
    if mode == "bridge":
        for window in windows:
            last = window[-1]
            if last + 1 < count:
                targets.append(last)
    require(len(targets) == result["bridges"], "Unexpected bridge count")
    for pos, edge in zip(targets, edges, strict=True):
        require(
            edge["last"] == pos and edge["next"] == pos + 1, "Incorrect bridge position"
        )
        require(near(edge["target"], plan[pos + 1][1]), "Incorrect bridge target")
        key = "upper" if side == "down" else "lower"
        require(near(edge[key], plan[pos][1]), f"Incorrect {key} ramp bound")
