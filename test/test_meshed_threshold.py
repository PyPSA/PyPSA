# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pypsa
from pypsa.optimization.common import get_bus_counts


def test_get_bus_counts_basic():
    n = pypsa.Network()
    n.add("Bus", "b0")
    n.add("Bus", "b1")
    n.add("Generator", "g", bus="b0", p_nom=1)
    n.add("Load", "l", bus="b0", p_set=1)
    n.add("Link", "k", bus0="b0", bus1="b1", p_nom=1)

    counts = get_bus_counts(n)

    assert counts["b0"] == 3
    assert counts["b1"] == 1


def test_nodal_balance_skips_isolated_buses():
    n = pypsa.Network()
    n.set_snapshots([0])
    n.add("Bus", "b0")
    n.add("Bus", "b1")
    n.add("Generator", "g", bus="b0", p_nom=1, marginal_cost=1)
    n.add("Load", "l", bus="b0", p_set=1)

    n.optimize.create_model()

    labels = n.model.constraints["buses_nodal_balance"].labels.sel(snapshot=0)
    assert labels.sel(name="b0") != -1
    assert labels.sel(name="b1") == -1


def test_nodal_balance_is_sparse_by_default():
    n = pypsa.Network()
    n.set_snapshots([0])
    n.add("Bus", "b0")
    n.add("Generator", "g", bus="b0", p_nom=1, marginal_cost=1)
    n.add("Load", "l", bus="b0", p_set=1)

    with pypsa.option_context("params.optimize.model_kwargs", {}):
        n.optimize.create_model()

    assert n.model.constraints["buses_nodal_balance"].lhs.is_sparse
