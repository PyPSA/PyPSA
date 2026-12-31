# SPDX-License-Identifier: MIT
"""Check all optimal choices on three tiny, finite dispatch grids.

This auxiliary model uses integer MW and no PyPSA internals. It checks the
window argument in README.md when multiple optimal schedules are available.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise, product


@dataclass(frozen=True)
class Grid:
    name: str
    demand: tuple
    weights: tuple
    quota: tuple
    prices: tuple
    # Incoming limits (down, up) at each time after the initial snapshot.
    ramps: tuple

    def choices(self, t):
        """At most 2 MW per generator. Slow output is zero at the final time."""
        slow = (0,) if t == len(self.weights) - 1 else range(3)
        for q, s in product(range(3), slow):
            f = self.demand[t] - q - s
            if 0 <= f <= 2:
                yield q, s, f

    def edge(self, t, x, y):
        down, up = self.ramps[t - 1]
        return -down <= y[1] - x[1] <= up

    def local(self, start, stop):
        """Tabulate dispatches satisfying within-window constraints."""
        for seq in product(*(self.choices(t) for t in range(start, stop))):
            if all(
                self.edge(t, x, y) for t, (x, y) in enumerate(pairwise(seq), start + 1)
            ):
                cost = sum(
                    self.weights[t]
                    * sum(p * c for p, c in zip(row, self.prices[t], strict=True))
                    for t, row in enumerate(seq, start)
                )
                yield seq, self.energy(seq, start), cost

    def energy(self, rows, start):
        return sum(row[0] * self.weights[t] for t, row in enumerate(rows, start))


def grids():
    low, tie, high = (1, 2, 3), (1, 2, 2), (1, 2, 10)
    yield Grid(
        "uniform",
        (2, 2, 2, 2),
        (1, 1, 1, 1),
        (0, 2),
        (low, low, low, high),
        ((1, 2),) * 3,
    )
    yield Grid(
        "weighted ties",
        (2, 3, 2, 2),
        (2, 1, 3, 2),
        (0, 4),
        (tie, tie, low, high),
        ((1, 1), (2, 1), (1, 2)),
    )
    yield Grid(
        "two limits",
        (3, 2, 3, 2),
        (1, 3, 2, 1),
        (5, 6),
        ((4, 1, 1), (4, 2, 1), (4, 2, 1), (4, 3, 2)),
        ((0, 2), (1, 1), (1, 2)),
    )


def minimum(options):
    by_cost = {}
    for rows, cost in options:
        by_cost.setdefault(cost, set()).add(rows)
    return by_cost[min(by_cost)] if by_cost else set()


def trace(grid, *, connect=True):
    """Retain every optimal local choice, deduplicating equal committed prefixes."""
    n = len(grid.demand)
    bounds = grid.quota
    windows = {
        (s, e): list(grid.local(s, e)) for s in range(n) for e in range(s + 1, n + 1)
    }
    plans = minimum(
        (rows, cost)
        for rows, energy, cost in windows[0, n]
        if bounds[0] <= energy <= bounds[1]
    )
    assert plans
    transitions = differences = empty = invalid = ties = experiments = 0
    for plan in plans:
        for horizon in range(1, n + 1):
            for overlap in range(horizon):
                experiments += 1
                step = horizon - overlap
                prefixes = {()}
                for start in range(0, n, step):
                    stop = min(start + horizon, n)
                    tail = plan[stop:]
                    next_prefixes = set()
                    for prefix in prefixes:
                        rest = grid.energy(prefix, 0) + grid.energy(tail, stop)
                        options = []
                        for block, energy, cost in windows[start, stop]:
                            if not bounds[0] <= energy + rest <= bounds[1]:
                                continue
                            if prefix and not grid.edge(start, prefix[-1], block[0]):
                                continue
                            if (
                                connect
                                and tail
                                and not grid.edge(stop, block[-1], tail[0])
                            ):
                                continue
                            options.append((block, cost))
                        optimal = minimum(options)
                        empty += int(not optimal)
                        ties += int(len(optimal) > 1)
                        for block in optimal:
                            joined = prefix + block + tail
                            transitions += 1
                            differences += int(joined != plan)
                            invalid += int(joined not in plans)
                            next_prefixes.add(joined[: start + step])
                    prefixes = next_prefixes
    return {
        "plans": len(plans),
        "experiments": experiments,
        "ties": ties,
        "transitions": transitions,
        "changed": differences,
        "empty": empty,
        "outside": invalid,
    }


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    result = {}
    for grid in grids():
        row = trace(grid)
        assert row["transitions"] and row["empty"] == row["outside"] == 0
        result[grid.name] = row
    assert any(row["changed"] > 0 and row["ties"] > 0 for row in result.values())
    return result


if __name__ == "__main__":
    for name, record in check().items():
        print(name, record)
