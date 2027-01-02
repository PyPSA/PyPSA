# SPDX-License-Identifier: MIT
"""Regression coverage for the positional assignment discussed in PyPSA #2330."""

import pandas as pd
from numpy.testing import assert_allclose

import pypsa


def test_lpf_reordered_snapshots_and_buses() -> None:
    """Line flows and bus injections must follow labels on both axes."""
    n = pypsa.Network()
    n.set_snapshots(pd.MultiIndex.from_product([[2030, 2040], [0, 1]]))
    n.add("Bus", ["leaf", "mid", "source"])
    n.add("Line", "first", bus0="source", bus1="mid", x=0.1)
    n.add("Line", "last", bus0="mid", bus1="leaf", x=0.1)
    n.add("Generator", "slack", bus="source", control="Slack")
    n.add("Load", "far", bus="leaf", p_set=[1, 2, 3, 4])
    n.add("Load", "near", bus="mid", p_set=[10, 20, 30, 40])

    n.lpf(n.snapshots[[3, 0, 2]])

    # The slack bus is last in storage and first in the linear solve.
    p = n.c.buses.dynamic.p
    assert_allclose(p["leaf"], [-1, 0, -3, -4])
    assert_allclose(p["mid"], [-10, 0, -30, -40])
    assert_allclose(p["source"], [11, 0, 33, 44])
    assert_allclose(n.c.lines.dynamic.p0["first"], [11, 0, 33, 44])
    assert_allclose(n.c.lines.dynamic.p0["last"], [1, 0, 3, 4])
