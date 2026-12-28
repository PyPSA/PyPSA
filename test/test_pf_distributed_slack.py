# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pandas as pd
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_almost_equal as equal

import pypsa


def normed(s):
    return s / s.sum()


def test_pf_distributed_slack(scipy_network):
    n = scipy_network
    n.set_snapshots(n.snapshots[:2])

    # There are some infeasibilities without line extensions
    n.c.lines.static.s_max_pu = 0.7
    n.c.lines.static.loc[["316", "527", "602"], "s_nom"] = 1715
    n.c.storage_units.static.state_of_charge_initial = 0.0

    n.optimize(n.snapshots)

    # For the PF, set the P to the optimised P
    n.c.generators.dynamic.p_set = n.c.generators.dynamic.p
    n.c.storage_units.dynamic.p_set = n.c.storage_units.dynamic.p

    # set all buses to PV, since we don't know what Q set points are
    n.c.generators.static.control = "PV"

    # Need some PQ buses so that Jacobian doesn't break
    f = n.c.generators.static[n.c.generators.static.bus == "492"]
    n.c.generators.static.loc[f.index, "control"] = "PQ"
    # by dispatch
    n.pf(distribute_slack=True, slack_weights="p_set")

    equal(
        n.c.generators.dynamic.p_set.apply(normed, axis=1),
        (n.c.generators.dynamic.p - n.c.generators.dynamic.p_set).apply(normed, axis=1),
    )

    # by capacity
    n.pf(distribute_slack=True, slack_weights="p_nom")

    slack_shares_by_capacity = (
        n.c.generators.dynamic.p - n.c.generators.dynamic.p_set
    ).apply(normed, axis=1)

    for _, row in slack_shares_by_capacity.iterrows():
        equal(n.c.generators.static.p_nom.pipe(normed).fillna(0.0), row)

    # by custom weights (mirror 'capacity' via custom slack weights by bus)
    custom_weights = {}
    for sub_network in n.c.sub_networks.static.obj:
        buses_o = sub_network.buses_o
        generators = sub_network.c.generators.static
        custom_weights[sub_network.name] = (
            generators.p_nom.groupby(generators.bus)
            .sum()
            .reindex(buses_o)
            .pipe(normed)
            .fillna(0.0)
        )

    n.pf(distribute_slack=True, slack_weights=custom_weights)

    equal(
        slack_shares_by_capacity,
        (n.c.generators.dynamic.p - n.c.generators.dynamic.p_set).apply(normed, axis=1),
    )

    custom_weights = {
        sub_network.name: sub_network.c.generators.static.p_nom
        for sub_network in n.c.sub_networks.static.obj
    }
    n.pf(distribute_slack=True, slack_weights=custom_weights)

    equal(
        slack_shares_by_capacity,
        (n.c.generators.dynamic.p - n.c.generators.dynamic.p_set).apply(normed, axis=1),
    )


@pytest.fixture
def three_bus_lpf_network():
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", ["b0", "b1", "b2"], v_nom=110.0)
    n.add(
        "Line",
        ["l01", "l12", "l02"],
        bus0=["b0", "b1", "b0"],
        bus1=["b1", "b2", "b2"],
        x=[0.1, 0.1, 0.2],
        r=0.01,
    )
    n.add(
        "Generator",
        ["g0", "g1a", "g1b"],
        bus=["b0", "b1", "b1"],
        control=["Slack", "PV", "PQ"],
        p_set=[20.0, 30.0, 30.0],
        p_nom=[100.0, 100.0, 200.0],
        p_nom_opt=[300.0, 50.0, 50.0],
    )
    n.add("Load", "load", bus="b2", p_set=[120.0, 160.0])
    return n


@pytest.mark.parametrize(
    ("kwargs", "expected_shares"),
    [
        ({"distribute_slack": False}, {"g0": 1.0, "g1a": 0.0, "g1b": 0.0}),
        (
            {"distribute_slack": True, "slack_weights": "p_set"},
            {"g0": 0.25, "g1a": 0.375, "g1b": 0.375},
        ),
        (
            {"distribute_slack": True, "slack_weights": "p_nom"},
            {"g0": 0.25, "g1a": 0.25, "g1b": 0.5},
        ),
        (
            {"distribute_slack": True, "slack_weights": "p_nom_opt"},
            {"g0": 0.75, "g1a": 0.125, "g1b": 0.125},
        ),
        (
            {
                "distribute_slack": True,
                "slack_weights": {"0": {"g0": 1, "g1a": 1, "g1b": 2}},
            },
            {"g0": 0.25, "g1a": 0.25, "g1b": 0.5},
        ),
        (
            {"distribute_slack": True, "slack_weights": {"0": {"b0": 1, "b1": 3}}},
            {"g0": 0.25, "g1a": 0.25, "g1b": 0.5},
        ),
    ],
)
def test_lpf_distributed_slack_shares_and_flows(
    three_bus_lpf_network, kwargs, expected_shares
):
    n = three_bus_lpf_network
    p_set = pd.Series({"g0": 20.0, "g1a": 30.0, "g1b": 30.0})
    imbalance = pd.Series([40.0, 80.0], index=n.snapshots)

    n.lpf(**kwargs)

    # Check generator dispatch shares
    for gen, share in expected_shares.items():
        assert_allclose(n.c.generators.dynamic.p[gen], p_set[gen] + share * imbalance)

    # Check global active power balance
    assert_allclose(n.c.buses.dynamic.p.sum(axis=1), 0.0, atol=1e-10)

    # Check Kirchhoff's current law at each bus (net injection == sum of outgoing flows)
    p0 = n.c.lines.dynamic.p0
    p1 = n.c.lines.dynamic.p1
    assert_allclose(n.c.buses.dynamic.p["b0"], p0["l01"] + p0["l02"], atol=1e-10)
    assert_allclose(n.c.buses.dynamic.p["b1"], p1["l01"] + p0["l12"], atol=1e-10)
    assert_allclose(n.c.buses.dynamic.p["b2"], p1["l12"] + p1["l02"], atol=1e-10)


def test_lpf_distributed_slack_changes_branch_flows(three_bus_lpf_network):
    n_single = three_bus_lpf_network.copy()
    n_dist = three_bus_lpf_network.copy()

    n_single.lpf(distribute_slack=False)
    n_dist.lpf(distribute_slack=True, slack_weights="p_nom")

    # Distributed slack shifts generation from b0 to b1, reducing flow on l01
    assert (n_dist.c.lines.dynamic.p0["l01"] < n_single.c.lines.dynamic.p0["l01"]).all()


def test_lpf_distributed_slack_bus_weights_zero_p_nom_splits_evenly(
    three_bus_lpf_network,
):
    n = three_bus_lpf_network
    n.c.generators.static.p_nom = 0.0

    n.lpf(distribute_slack=True, slack_weights={"0": {"b0": 1, "b1": 3}})

    imbalance = pd.Series([40.0, 80.0], index=n.snapshots)
    assert_allclose(n.c.generators.dynamic.p["g0"], 20.0 + 0.25 * imbalance)
    assert_allclose(n.c.generators.dynamic.p["g1a"], 30.0 + 0.375 * imbalance)
    assert_allclose(n.c.generators.dynamic.p["g1b"], 30.0 + 0.375 * imbalance)


def test_lpf_distributed_slack_sub_network_direct(three_bus_lpf_network):
    n = three_bus_lpf_network
    n.determine_network_topology()
    sn = n.c.sub_networks.static.obj.iloc[0]

    sn.lpf(
        distribute_slack=True, slack_weights=pd.Series({"g0": 1, "g1a": 1, "g1b": 2})
    )

    imbalance = pd.Series([40.0, 80.0], index=n.snapshots)
    assert_allclose(n.c.generators.dynamic.p["g0"], 20.0 + 0.25 * imbalance)
    assert_allclose(n.c.generators.dynamic.p["g1a"], 30.0 + 0.25 * imbalance)
    assert_allclose(n.c.generators.dynamic.p["g1b"], 30.0 + 0.5 * imbalance)


def test_lpf_distributed_slack_single_bus():
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[100.0, 160.0])
    n.add(
        "Generator",
        ["g1", "g2"],
        bus="bus",
        control=["Slack", "PV"],
        p_set=[20.0, 60.0],
        p_nom=[100.0, 300.0],
    )

    n.lpf(distribute_slack=True, slack_weights="p_set")

    imbalance = pd.Series([20.0, 80.0], index=n.snapshots)
    assert_allclose(n.c.generators.dynamic.p["g1"], 20.0 + 0.25 * imbalance)
    assert_allclose(n.c.generators.dynamic.p["g2"], 60.0 + 0.75 * imbalance)
    assert_allclose(n.c.buses.dynamic.p["bus"], 0.0)


def test_lpf_distributed_slack_invalid_inputs(three_bus_lpf_network):
    n = three_bus_lpf_network

    with pytest.raises(TypeError, match="Type of 'slack_weights'"):
        n.lpf(distribute_slack=True, slack_weights=123)  # type: ignore

    with pytest.raises(ValueError, match="String value for 'slack_weights'"):
        n.lpf(distribute_slack=True, slack_weights="invalid")

    with pytest.raises(ValueError, match="Custom slack weights"):
        n.lpf(distribute_slack=True, slack_weights={"0": {"unknown_elem": 1.0}})

    n_zero = three_bus_lpf_network.copy()
    n_zero.c.generators.static.p_nom = 0.0
    with pytest.raises(ValueError, match="is always zero"):
        n_zero.lpf(distribute_slack=True, slack_weights="p_nom")

    n_zero_pset = three_bus_lpf_network.copy()
    n_zero_pset.c.generators.static.p_set = 0.0
    with pytest.raises(ValueError, match="All slack weights in sub-network"):
        n_zero_pset.lpf(distribute_slack=True, slack_weights="p_set")
