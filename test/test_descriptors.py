# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pandas as pd
import pytest

import pypsa
from pypsa.network.power_flow import allocate_series_dataframes


@pytest.fixture
def network():
    n = pypsa.Network()
    n.snapshots = pd.date_range("2019-01-01", "2019-01-02", freq="h")
    return n


def test_get_switchable_as_dense(network):
    n = network
    n.add("Bus", "bus0")
    n.add("Generator", "gen0", bus="bus0", p_nom=100)

    for attr, val in [("p_max_pu", 1.0), ("p_nom", 100)]:
        df = n.get_switchable_as_dense("Generator", attr)
        assert isinstance(df, pd.DataFrame)
        assert df.index.equals(n.snapshots)
        assert df.columns.equals(pd.Index(["gen0"]))
        assert (df == val).all().all()


@pytest.fixture
def dense_network(network: pypsa.Network) -> pypsa.Network:
    network.add("Bus", "b")
    network.add("Generator", ["g1", "g2", "g3"], bus="b", p_max_pu=[0.1, 0.2, 0.3])
    return network


@pytest.mark.parametrize("scenarios", [None, ["s2", "s1"]])
def test_get_switchable_as_dense_inds_order(
    dense_network: pypsa.Network, scenarios: list[str] | None
) -> None:
    n = dense_network
    if scenarios:
        n.set_scenarios(scenarios)
    res = n.get_switchable_as_dense(
        "Generator", "p_max_pu", inds=pd.Index(["g3", "g1", "g3"])
    )
    assert res.columns.get_level_values("name").tolist() == (
        ["g3", "g1", "g3"] * len(scenarios or [None])
    )
    if scenarios:
        assert res.columns.get_level_values(0).unique().tolist() == scenarios
    assert res.iloc[0].tolist() == [0.3, 0.1, 0.3] * len(scenarios or [None])
    with pytest.raises(KeyError, match="missing"):
        n.get_switchable_as_dense(
            "Generator", "p_max_pu", inds=pd.Index(["g1", "missing"])
        )


def test_get_switchable_as_iter(network):
    n = network
    n.add("Bus", "bus0")
    n.add("Generator", "gen0", bus="bus0", p_nom=100)

    iter_df = n.get_switchable_as_iter("Generator", "p_max_pu", n.snapshots)
    df = pd.concat(iter_df, axis=1).T
    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(n.snapshots)
    assert (df["gen0"] == 1.0).all()


@pytest.mark.parametrize("scenarios", [None, ["s2", "s1"]])
@pytest.mark.parametrize("inds", [None, ["a", "z", "a", "x"]])
@pytest.mark.parametrize("varying", [None, "a", "m"])
@pytest.mark.parametrize("method", ["dense", "iter"])
def test_get_switchable_order(
    network: pypsa.Network,
    method: str,
    varying: str | None,
    inds: list[str] | None,
    scenarios: list[str] | None,
) -> None:
    n = network
    n.add("Bus", "bus0")
    for name, val in [("z", 0.5), ("m", 0.4), ("a", 0.25)]:
        n.add("Generator", name, bus="bus0", p_max_pu=val)
    if scenarios:
        n.set_scenarios(scenarios)

    expected = n.c.generators.static.p_max_pu.copy()
    names = expected.index.get_level_values("name")
    if varying:
        for i in expected.index[names == varying]:
            n.c.generators.dynamic.p_max_pu[i] = 0.75
            expected[i] = 0.75
    if inds and method == "dense":
        inds = ["a", "z", "a"]
    if inds:
        order = ["a", "z"] if method == "iter" else inds
        keys = pd.MultiIndex.from_product([scenarios, order]) if scenarios else order
        expected = expected.loc[keys]

    args = ("Generator", "p_max_pu", n.snapshots, inds)
    if method == "dense":
        result = n.get_switchable_as_dense(*args).iloc[0]
    else:
        result = next(n.get_switchable_as_iter(*args))

    assert result.index.equals(expected.index)
    assert (result == expected).all()


def test_allocate_series_dataframes(network):
    n = network
    n.add("Bus", "bus0")
    n.add("Generator", "gen0", bus="bus0")
    n.add("Load", "load0", bus="bus0")

    allocate_series_dataframes(n, {"Generator": ["p"], "Load": ["p"]})

    assert "p" in n.c.generators.dynamic
    assert "p" in n.c.loads.dynamic
    assert n.c.generators.dynamic.p.shape == (len(n.snapshots), 1)
    assert n.c.loads.dynamic.p.shape == (len(n.snapshots), 1)


def test_additional_linkports_isolated_between_networks():
    n1 = pypsa.Network()
    n1.add("Bus", "bus0")
    n1.add("Bus", "bus1")
    n1.add("Bus", "bus2")
    n1.add("Bus", "bus3")
    n1.add("Link", "link0", bus0="bus0", bus1="bus1", bus2="bus2", bus3="bus3")

    n2 = pypsa.Network()
    n2.add("Bus", "bus0")
    n2.add("Bus", "bus1")
    n2.add("Bus", "bus2")
    n2.add("Link", "link0", bus0="bus0", bus1="bus1", bus2="bus2")

    n3 = pypsa.Network()
    n3.add("Bus", "bus0")
    n3.add("Bus", "bus1")
    n3.add("Bus", "bus2")
    n3.add("Bus", "bus3")
    n3.add("Link", "link0", bus0="bus0", bus1="bus1", bus2="bus2", bus3="bus3")

    ports = n2.c.links.additional_ports

    assert ports == ["2"]
    assert "bus3" not in n2.c.links.static.columns


def test_get_bounds_pu():
    n = pypsa.Network()
    n.snapshots = pd.date_range("2019-01-01", "2019-01-02", freq="h")
    n.add("Bus", "bus0")
    n.add("Generator", "gen0", bus="bus0", p_nom=100, p_min_pu=0.2, p_max_pu=0.8)
    n.add("Generator", "gen1", bus="bus0", p_nom=200, p_min_pu=0.1, p_max_pu=0.9)

    min_pu, max_pu = n.c.generators.get_bounds_pu(attr="p")

    assert min_pu.sel(name=["gen0", "gen1"]).max("snapshot").values.tolist() == [
        0.2,
        0.1,
    ]
    assert max_pu.sel(name=["gen0", "gen1"]).min("snapshot").values.tolist() == [
        0.8,
        0.9,
    ]
