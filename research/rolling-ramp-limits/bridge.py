# SPDX-License-Identifier: MIT
"""Experiment on continuous dispatch with fixed generator capacities."""

from __future__ import annotations

import math


class Observer:
    """Read the copy solved by PR #2285, then test one dispatch boundary condition.

    The networks in this study have one generator called slow with constant
    ramp limits. They have no unit commitment, storage, or flexible capacity.
    Their optimization horizon is the complete ordered snapshot index.
    """

    def __init__(self, original, enable=False):
        self.original = original
        self.enable = enable
        self.planning_copy = None
        self.pre_solves = 0
        self.windows = []
        self.edges = []

    def __call__(self, network, sns):
        if network is not self.original:
            assert self.planning_copy is None and not self.windows
            assert sns.equals(self.original.snapshots)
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
        nxt = index[end]
        future = self.planning_copy.c.generators.dynamic.p.at[nxt, "slow"]
        slow = network.c.generators.static.loc["slow"]
        assert not slow.committable and not slow.p_nom_extendable
        assert math.isfinite(future) and slow.p_nom > 0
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
