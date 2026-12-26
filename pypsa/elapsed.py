# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Elapsed time on the snapshot axis: the one place that turns hours into snapshots.

Every constraint that couples snapshots over a duration reads this clock. It
follows the `stores` column of `n.snapshot_weightings`, the hours that pass
during a snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

#: Most hours by which two equal times may differ, as a share of the duration they are compared over.
TOLERANCE = 1e-3


@dataclass(frozen=True)
class Elapsed:
    """Snapshots as spans of time.

    A snapshot begins at `start` and lasts `hours`. Snapshots of one `segment`
    follow each other in time, and nothing reaches back over the start of a
    segment.
    """

    hours: np.ndarray
    start: np.ndarray
    segment: np.ndarray

    @classmethod
    def over(cls, hours: np.ndarray, segment: np.ndarray) -> Elapsed:
        """Return the clock of an axis of snapshots of these `hours`, one after the other."""
        return cls(hours, np.r_[0.0, hours.cumsum()[:-1]], segment)

    def at(self, positions: np.ndarray) -> Elapsed:
        """Return the clock at some snapshots only. The hours between them still pass."""
        return Elapsed(
            self.hours[positions], self.start[positions], self.segment[positions]
        )

    @cached_property
    def first(self) -> np.ndarray:
        """Position of the first snapshot of the segment of each snapshot."""
        position = np.arange(len(self.segment))
        opens = np.r_[True, self.segment[1:] != self.segment[:-1]]
        return np.maximum.accumulate(np.where(opens, position, 0))

    @cached_property
    def step(self) -> np.ndarray:
        """Hours from the centre of the previous snapshot to that of each one.

        A snapshot that opens a segment has its own length.
        """
        centre = self.start + self.hours / 2
        opens = self.first == np.arange(len(self.hours))
        return np.where(opens, self.hours, np.r_[0.0, np.diff(centre)])

    def tolerance(self, duration: float | np.ndarray) -> float | np.ndarray:
        """Hours by which two equal times may differ, never as much as a snapshot.

        Starts are sums of floats, and weightings are often rounded, as 0.0833
        for five minutes.
        """
        shortest = self.hours[self.hours > 0].min(initial=np.inf)
        return np.minimum(TOLERANCE * duration, shortest / 2)

    def since(self, duration: float) -> np.ndarray:
        """Position of the earliest snapshot that starts less than `duration` hours before each one."""
        latest = self.start - duration + self.tolerance(duration)
        found = np.searchsorted(self.start, latest, side="right")
        return found.clip(self.first, np.arange(len(self.start)))

    def window(self, duration: float) -> np.ndarray:
        """How many snapshots, itself included, start less than `duration` hours before each one."""
        return np.arange(len(self.start)) - self.since(duration) + 1
