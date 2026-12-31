# SPDX-License-Identifier: MIT
"""Experiment on continuous dispatch with fixed generator capacities."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from family import require

if TYPE_CHECKING:
    from pandas import Index

    from pypsa import Network


class Observer:
    """Read the copy solved by PR #2285, then test one dispatch boundary condition.

    The networks in this study have one generator called slow with constant
    ramp limits. They have no unit commitment, storage, or flexible capacity.
    Their optimization horizon is the complete ordered snapshot index.
    """

    def __init__(self, original: Network, enable: bool = False) -> None:
        """Observe planning and rolling solves, optionally adding ramp constraints."""
        self.original = original
        self.enable = enable
        self.planning_copy: Network | None = None
        self.pre_solves = 0
        self.windows: list[list[int]] = []
        self.edges: list[dict[str, float]] = []

    def __call__(self, network: Network, sns: Index) -> None:
        """Record the planned dispatch or constrain the current window end."""
        if network is not self.original:
            require(
                self.planning_copy is None and not self.windows,
                "Planning solve must occur once before the rolling windows",
            )
            require(
                sns.equals(self.original.snapshots),
                "Planning solve must cover the complete snapshot index",
            )
            self.planning_copy = network
            self.pre_solves += 1
            return

        self.windows.append([int(s) for s in sns])
        index = network.snapshots
        last = sns[-1]
        end = index.get_loc(last) + 1
        if not self.enable or end == len(index):
            return

        # Match the actual window end to the first unmodelled snapshot.
        # In particular, this is not the end of the committed prefix.
        if self.planning_copy is None:
            msg = "Cannot constrain a window before the planning solve"
            raise RuntimeError(msg)
        nxt = index[end]
        future = self.planning_copy.c.generators.dynamic.p.at[nxt, "slow"]
        slow = network.c.generators.static.loc["slow"]
        require(
            not slow.committable and not slow.p_nom_extendable,
            "The slow generator must have fixed capacity and no commitment",
        )
        require(
            math.isfinite(future) and slow.p_nom > 0,
            "Expected a finite dispatch target and positive capacity",
        )
        p = network.model["Generator-p"].sel(snapshot=last, name="slow")
        edge = {"last": int(last), "next": int(nxt), "target": float(future)}
        if math.isfinite(slow.ramp_limit_down):
            upper = float(future + slow.ramp_limit_down * slow.p_nom)
            network.model.add_constraints(p <= upper, name="study-next-down")
            edge["upper"] = upper
        if math.isfinite(slow.ramp_limit_up):
            lower = float(future - slow.ramp_limit_up * slow.p_nom)
            network.model.add_constraints(p >= lower, name="study-next-up")
            edge["lower"] = lower
        self.edges.append(edge)
