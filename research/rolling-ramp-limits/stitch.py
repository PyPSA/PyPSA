# SPDX-License-Identifier: MIT
"""Check all optimal choices on three tiny, finite dispatch grids.

This auxiliary model uses integer MW and no PyPSA internals. It checks the
window argument in README.md when multiple optimal schedules are available.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from itertools import pairwise, product
from typing import TYPE_CHECKING

from family import require

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

Row = tuple[int, int, int]
Schedule = tuple[Row, ...]


@dataclass(frozen=True)
class Grid:
    """Represent a finite dispatch problem with integer capacities and costs."""

    name: str
    demand: tuple[int, ...]
    weights: tuple[int, ...]
    quota: tuple[int, int]
    prices: tuple[Row, ...]
    # Incoming limits (down, up) at each time after the initial snapshot.
    ramps: tuple[tuple[int, int], ...]

    def choices(self, t: int) -> Iterator[Row]:
        """Yield feasible outputs with 2 MW per unit and no final slow output."""
        slow = (0,) if t == len(self.weights) - 1 else range(3)
        for q, s in product(range(3), slow):
            f = self.demand[t] - q - s
            if 0 <= f <= 2:
                yield q, s, f

    def edge(self, t: int, x: Row, y: Row) -> bool:
        """Check the incoming ramp limit at snapshot t."""
        down, up = self.ramps[t - 1]
        return -down <= y[1] - x[1] <= up

    def local(self, start: int, stop: int) -> Iterator[tuple[Schedule, int, int]]:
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

    def energy(self, rows: Schedule, start: int) -> int:
        """Sum weighted output of the generator with a quota."""
        return sum(row[0] * self.weights[t] for t, row in enumerate(rows, start))


def grids() -> Iterator[Grid]:
    """Generate uniform, weighted and dual-quota experiments."""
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


def minimum(options: Iterable[tuple[Schedule, int]]) -> set[Schedule]:
    """Return all tied minimum-cost schedules, or an empty set if infeasible."""
    by_cost: dict[int, set[Schedule]] = {}
    for rows, cost in options:
        by_cost.setdefault(cost, set()).add(rows)
    return by_cost[min(by_cost)] if by_cost else set()


def trace(grid: Grid, *, connect: bool = True) -> dict[str, int]:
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
    require(bool(plans), "No feasible full schedule")
    transitions = differences = empty = invalid = ties = experiments = 0
    for plan in plans:
        for horizon in range(1, n + 1):
            for overlap in range(horizon):
                experiments += 1
                step = horizon - overlap
                prefixes: set[Schedule] = {()}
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


def check() -> dict[str, dict[str, int]]:
    """Check that all window optima extend to globally optimal schedules."""
    if not __debug__:
        msg = "Run without -O"
        raise RuntimeError(msg)
    result = {}
    for grid in grids():
        row = trace(grid)
        require(
            row["transitions"] > 0 and row["empty"] == row["outside"] == 0,
            f"Invalid rolling schedule in {grid.name}",
        )
        result[grid.name] = row
    require(
        any(row["changed"] > 0 and row["ties"] > 0 for row in result.values()),
        "Expected at least one alternative tied schedule",
    )
    return result


if __name__ == "__main__":
    for name, record in check().items():
        sys.stdout.write(f"{name} {record}\n")
