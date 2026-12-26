# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Regression tests for https://github.com/PyPSA/PyPSA/issues/2290."""

import pandas as pd

import pypsa


def test_fix_optimal_dispatch_preserves_unoptimised_load_and_snapshots():
    """fix_optimal_dispatch must not overwrite Load p_set or non-optimised snapshots."""
    n = pypsa.Network()
    n.set_snapshots(range(4))
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=pd.Series([10, 20, 30, 40.0]))
    n.add(
        "Generator",
        "g",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        marginal_cost=1,
    )
    n.optimize(n.snapshots[:2])
    original_load = n.c.loads.dynamic.p_set.copy()

    n.optimize.fix_optimal_dispatch()

    pd.testing.assert_frame_equal(n.c.loads.dynamic.p_set, original_load)


def test_fix_optimal_capacities_preserves_inactive_extendable():
    """fix_optimal_capacities must only fix optimised extendable active assets."""
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=1.0)
    n.add(
        "Generator",
        "g",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        marginal_cost=1,
    )
    n.add(
        "Generator",
        "future",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        active=False,
    )
    n.optimize()
    n.optimize.fix_optimal_capacities()

    static = n.c.generators.static
    assert not static.at["g", "p_nom_extendable"]
    assert static.at["future", "p_nom_extendable"]


def test_p_nom_set_skips_inactive_extendable():
    """p_nom_set on inactive extendable assets must not require a capacity variable."""
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=1.0)
    n.add("Generator", "g", bus="b", p_nom=10, marginal_cost=1)
    n.add(
        "Generator",
        "x",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        active=False,
        p_nom_set=5,
    )
    status, _ = n.optimize()
    assert status == "ok"
