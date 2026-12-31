# SPDX-License-Identifier: MIT
"""Schedules for weighted, overlapping and truncated rolling windows."""

from __future__ import annotations

from family import near, transform


def cases():
    for side in ("down", "up"):
        for h in (1, 2, 3, 4):
            for overlap in range(h):
                yield side, h, overlap, h + 1
        for h in (3, 5, 6):
            for overlap in (0, h // 2, h - 1):
                yield side, h, overlap, 2 * h + 1


def inputs(case):
    side, horizon, overlap, count = case
    assert side in ("up", "down") and 0 <= overlap < horizon < count
    # These rational fractions all have an exact binary floating-point encoding.
    d = 1 / (2 ** ((2 * count - 3).bit_length()))
    weights = [[0.5, 1, 2, 1.5][t % 4] for t in range(count)]
    load = [0.75 + t / 64 for t in range(count - 1)] + [1.0]
    assert max(load) <= 1 and (count - 1) * d < min(load)
    prices = [[1, 2, 3] for _ in range(count - 1)] + [[1, 2, 10]]
    if side == "up":
        prices = [[11 - c for c in row] for row in prices]
        load = [3 - x for x in load]
    return load, prices, d, weights


def schedule(case):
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


def compare(rows, expected):
    for actual, target in zip(rows, expected, strict=True):
        assert all(near(x, y) for x, y in zip(actual, target, strict=True)), (
            actual,
            target,
        )


def verify(case, mode, result, edges):
    side, horizon, overlap, count = case
    demand, _, rate, weights = inputs(case)
    plan, cost = schedule(case)
    windows = [
        list(range(start, min(start + horizon, count)))
        for start in range(0, count, horizon - overlap)
    ]
    if mode == "full":
        assert result["plan"] is None and result["pre_solves"] == 0
        assert result["windows"] == [list(range(count))]
    else:
        assert result["pre_solves"] == 1
        compare(result["plan"], plan)
    if mode == "plan":
        fail = next(k for k, window in enumerate(windows) if window[-1] == count - 1)
        start = windows[fail][0]
        assert result["status"] == "infeasible"
        assert result["failed_window"] == [start, count - 1]
        assert result["windows"] == windows[: fail + 1] and result["cost"] is None
        raw = [x if side == "down" else 3 - x for x in demand[:start]]
        compare(result["p"], transform(side, [[0, x, 0] for x in raw]))
        assert raw[-1] > (count - start) * rate
    else:
        assert result["status"] == "optimal" and result["failed_window"] is None
        assert near(result["cost"], cost)
        compare(result["p"], plan)
        if mode == "bridge":
            assert result["windows"] == windows
        rows = result["p"]
        for row, load in zip(rows, demand, strict=True):
            assert near(sum(row), load)
            assert all(-1e-7 <= x <= 1 + 1e-7 for x in row)
        base = transform(side, rows)
        energy = sum(row[0] * w for row, w in zip(base, weights, strict=True))
        assert near(energy, weights[-1])
        assert all(a[1] - b[1] <= rate + 1e-7 for a, b in zip(base, base[1:]))
    targets = []
    if mode == "bridge":
        for window in windows:
            last = window[-1]
            if last + 1 < count:
                targets.append(last)
    assert len(targets) == result["bridges"]
    for pos, edge in zip(targets, edges, strict=True):
        assert edge["last"] == pos and edge["next"] == pos + 1
        assert near(edge["target"], plan[pos + 1][1])
        key = "upper" if side == "down" else "lower"
        assert near(edge[key], plan[pos][1])
