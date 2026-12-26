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
TOLERANCE = 5e-3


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

        Starts are sums of floats, and weightings are often rounded, as 0.083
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

    def until(self, duration: float) -> np.ndarray:
        """Position of the latest snapshot that starts less than `duration` hours after each one."""
        positions = np.arange(len(self.start))
        return np.searchsorted(self.since(duration), positions, side="right") - 1

    def fits(self, duration: float) -> np.ndarray:
        """Whether `duration` hours pass from the start of each snapshot to the end of its segment."""
        last = np.searchsorted(self.first, self.first, side="right") - 1
        left = (self.start + self.hours)[last] - self.start
        return left >= duration - self.tolerance(duration)

    def overlap(
        self, delay: float, *, cyclic: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Match each snapshot with the earlier ones whose hours lie `delay` hours before its own.

        Parameters
        ----------
        delay : float
            Hours between the two.
        cyclic : bool
            Whether the hours before a segment are the last ones of the
            segment. If not, nothing is matched there.

        Returns
        -------
        tuple of np.ndarray
            Position of the later snapshot, position of the earlier one and
            the hours they share, as a share of the hours of the later one. A
            snapshot of no hours has the one that was under way.

        Raises
        ------
        ValueError
            `cyclic` is set and a segment has no hours.

        """
        found = [
            (first + target, first + source, share)
            for first in np.unique(self.first)
            for target, source, share in [
                self._overlap(self.hours[self.first == first], delay, cyclic)
            ]
        ]
        target, source, share = (
            np.concatenate(part) for part in zip(*found, strict=True)
        )
        return target, source, share

    def _overlap(
        self, hours: np.ndarray, delay: float, cyclic: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`overlap` in one segment.

        If all edges meet within the tolerance, the delay is one of whole
        snapshots. Moving only some of them would change the length of a
        snapshot.
        """
        size, total = len(hours), hours.sum()
        if cyclic and total <= 0:
            msg = "A cyclic delay needs a positive total of `n.snapshot_weightings.stores`."
            raise ValueError(msg)
        edges = np.r_[0.0, hours.cumsum()]
        shift = delay % total if cyclic else delay
        sent = np.r_[edges[:-1] - total, edges] if cyclic else edges
        arrive = edges - shift
        near = np.searchsorted(sent, arrive).clip(1, len(sent) - 1)
        near -= arrive - sent[near - 1] < sent[near] - arrive
        offset = abs(sent[near] - arrive)
        shortest = hours[hours > 0].min(initial=np.inf)
        tolerance = min(self.tolerance(delay), shortest / 4)
        reached = arrive > sent[0] - tolerance
        if (offset[reached] <= tolerance).all():
            arrive = np.where(reached, sent[near], arrive)

        cuts = np.unique(np.r_[sent, arrive])
        cuts = cuts[(cuts >= max(sent[0], arrive[0])) & (cuts <= arrive[-1])]
        middle, shared = (cuts[1:] + cuts[:-1]) / 2, np.diff(cuts)
        target = np.searchsorted(arrive, middle, side="right") - 1
        source = (np.searchsorted(sent, middle, side="right") - 1) % size
        pair, at = np.unique(target * size + source, return_inverse=True)
        share = np.bincount(at, shared, len(pair)) / hours[pair // size]
        share = share.round(9)

        instant = np.flatnonzero((hours == 0) & (arrive[:-1] >= sent[0]))
        under_way = np.searchsorted(sent, arrive[instant], side="right") - 1
        under_way = under_way.clip(max=len(sent) - 2) % size
        return (
            np.r_[pair[share > 0] // size, instant],
            np.r_[pair[share > 0] % size, under_way],
            np.r_[share[share > 0], np.ones(len(instant))],
        )
