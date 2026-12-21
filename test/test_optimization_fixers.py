# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest

import pypsa


def _build_network():
    n = pypsa.Network()
    n.set_snapshots(range(4))
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=pd.Series([10.0, 20.0, 30.0, 40.0]))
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
    return n


def test_fix_optimal_dispatch_preserves_unoptimised_inputs():
    """Only optimised assets and snapshots are written; loads stay inputs.

    See https://github.com/PyPSA/PyPSA/issues/2290.
    """
    n = _build_network()
    n.optimize(n.snapshots[:2])

    n.c.generators.dynamic.p_set["g"] = [np.nan, np.nan, 7.0, 8.0]
    n.c.generators.dynamic.p_set["future"] = [1.0, 2.0, 3.0, 4.0]
    load_p_set = n.c.loads.dynamic.p_set.copy()

    n.optimize.fix_optimal_dispatch()

    pd.testing.assert_frame_equal(n.c.loads.dynamic.p_set, load_p_set)
    assert n.c.generators.dynamic.p_set["g"].tolist() == [10.0, 20.0, 7.0, 8.0]
    assert n.c.generators.dynamic.p_set["future"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert n.c.generators.dynamic.p_set is not n.c.generators.dynamic.p
    n.c.generators.dynamic.p.loc[n.snapshots[0], "g"] = -1.0
    assert n.c.generators.dynamic.p_set.loc[n.snapshots[0], "g"] == 10.0


def test_fix_optimal_dispatch_preserves_branch_setpoints():
    """Controllable branch inputs outside the optimised window are kept."""
    n = pypsa.Network()
    n.set_snapshots(range(4))
    n.add("Bus", ["b", "b2"])
    n.add(
        "Generator",
        "g",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        marginal_cost=1,
    )
    n.add("Load", "d", bus="b2", p_set=pd.Series([5.0, 6.0, 7.0, 8.0]))
    n.add("Link", "l", bus0="b", bus1="b2", p_nom=10)
    n.optimize(n.snapshots[:2])
    n.c.links.dynamic.p_set["l"] = [np.nan, np.nan, 2.0, 3.0]

    n.optimize.fix_optimal_dispatch()

    assert n.c.links.dynamic.p_set["l"].tolist() == [5.0, 6.0, 2.0, 3.0]


def test_fix_optimal_capacities_preserves_unoptimised_extendables():
    """Inactive and newly added extendables are not fixed.

    See https://github.com/PyPSA/PyPSA/issues/2290.
    """
    n = _build_network()
    n.optimize(n.snapshots[:2])
    n.add(
        "Generator",
        "later",
        bus="b",
        p_nom_extendable=True,
        capital_cost=1,
        marginal_cost=1,
    )

    n.optimize.fix_optimal_capacities()

    static = n.c.generators.static
    assert not static.loc["g", "p_nom_extendable"]
    assert static.loc["g", "p_nom"] == pytest.approx(20.0)
    assert static.loc["future", "p_nom_extendable"]
    assert static.loc["later", "p_nom_extendable"]
    assert static.loc["future", "p_nom"] == 0.0
    assert static.loc["later", "p_nom"] == 0.0


def test_fix_optimal_capacities_multi_investment_partial():
    """Extendables that are not active in the solved periods stay extendable."""
    sns = pd.MultiIndex.from_product(
        [[2020, 2021], [0, 1]], names=["period", "timestep"]
    )
    n = pypsa.Network()
    n.set_snapshots(sns)
    n.add("Bus", "b")
    n.add("Load", "d", bus="b", p_set=pd.Series([10.0, 20.0, 30.0, 40.0], index=sns))
    for name, build_year in [("g20", 2020), ("g21", 2021)]:
        n.add(
            "Generator",
            name,
            bus="b",
            p_nom_extendable=True,
            capital_cost=1,
            marginal_cost=1,
            build_year=build_year,
            lifetime=20,
        )
    n.optimize(
        sns[sns.get_level_values("period") == 2020],
        multi_investment_periods=True,
    )

    n.optimize.fix_optimal_capacities()

    static = n.c.generators.static
    assert not static.loc["g20", "p_nom_extendable"]
    assert static.loc["g20", "p_nom"] == pytest.approx(20.0)
    assert static.loc["g21", "p_nom_extendable"]
    assert static.loc["g21", "p_nom"] == 0.0


def test_fix_optimal_helpers_netcdf_roundtrip(tmp_path):
    """The fixed dispatch and capacities survive a netCDF roundtrip."""
    n = _build_network()
    n.optimize(n.snapshots[:2])
    n.optimize.fix_optimal_dispatch()
    n.optimize.fix_optimal_capacities()

    path = tmp_path / "network.nc"
    n.export_to_netcdf(path)
    m = pypsa.Network(path)

    assert m.c.loads.dynamic.p_set["d"].tolist() == [10.0, 20.0, 30.0, 40.0]
    assert m.c.generators.dynamic.p_set["g"].iloc[:2].tolist() == [10.0, 20.0]
    assert not m.c.generators.static.loc["g", "p_nom_extendable"]
    assert m.c.generators.static.loc["future", "p_nom_extendable"]
