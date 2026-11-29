# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from shapely.geometry import box

import pypsa
from pypsa.statistics import groupers

BUS_GROUPERS = {"bus_carrier": "carrier", "country": "country", "location": "location"}


def _with_bus_columns(n):
    buses = n.c.buses.static
    codes = pd.factorize(buses.index.get_level_values("name"))[0]
    n.c.buses.static = buses.assign(
        country=[f"C{i % 3}" for i in codes],
        location=[f"L{i % 2}" if i % 4 else "" for i in codes],
    )
    return n


@pytest.fixture(
    params=[
        "ac_dc_network",
        "ac_dc_stochastic",
        "scigrid_de_network",
        "model_energy_network",
        "multiport_process_network",
    ]
)
def grouper_network(request):
    n = request.getfixturevalue(request.param).copy()
    return _with_bus_columns(n) if request.param != "ac_dc_network" else n


def _first_scenario(df):
    return df.xs(df.index[0][0], level="scenario") if df.index.nlevels > 1 else df


def _bus_values(n, key, nice_names):
    buses = _first_scenario(n.c.buses.static)
    values = buses[BUS_GROUPERS[key]]
    if key != "bus_carrier" or not nice_names:
        return values
    nice_name = _first_scenario(n.c.carriers.static).nice_name
    nice = values.map(nice_name[nice_name != ""])
    return values.mask(nice.notna(), nice).replace("", "-")


@pytest.mark.parametrize("nice_names", [True, False])
@pytest.mark.parametrize("key", BUS_GROUPERS)
@pytest.mark.parametrize("component", ["Generator", "Line", "Link", "Load", "Store"])
def test_bus_groupers_unchanged(grouper_network, component, key, nice_names):
    n = grouper_network
    c = n.c[component]
    if c.static.empty:
        pytest.skip(f"no {component}")
    values = _bus_values(n, key, nice_names)
    for port in c.ports:
        result = groupers[key](n, component, port=port, nice_names=nice_names)
        expected = c.static[f"bus{port}"].map(values).rename(key)
        pd.testing.assert_series_equal(result, expected)


def test_bus_groupers_in_collection(ac_dc_network_r):
    other = _with_bus_columns(ac_dc_network_r.copy())
    nc = pypsa.NetworkCollection([ac_dc_network_r, other], index=["a", "b"])
    result = groupers["country"](nc, "Generator")
    expected = pd.concat(
        {
            "a": groupers.country(ac_dc_network_r, "Generator"),
            "b": groupers.country(other, "Generator"),
        },
        names=["network"],
    )
    pd.testing.assert_series_equal(result, expected)


def test_bus_groupers_follow_scenario(ac_dc_stochastic):
    n = ac_dc_stochastic
    n.c.buses.static.loc["high", "country"] = "XX"
    country = groupers.country(n, "Generator")
    assert set(country["low"]) == {"UK", "NO", "DE"}
    assert set(country["high"]) == {"XX"}


@pytest.fixture
def zoned(ac_dc_network_r):
    n = ac_dc_network_r
    n.groups.add("bidding_zone", ["north", "south"], tso=["T1", "T2"])
    zones = n.c.buses.static.country.map({"UK": "north", "NO": "north", "DE": "south"})
    n.c.buses.static["bidding_zone"] = zones
    return n


@pytest.mark.parametrize(
    ("groupby", "expected"),
    [
        ("bidding_zone", {"north", "south"}),
        ("bidding_zone.tso", {"T1", "T2"}),
        (["bidding_zone", "carrier"], {"north", "south"}),
    ],
)
def test_groupby_group_through_buses(zoned, groupby, expected):
    df = zoned.statistics.installed_capacity(groupby=groupby)
    level = groupby[0] if isinstance(groupby, list) else groupby
    assert set(df.index.get_level_values(level)) == expected
    total = zoned.statistics.installed_capacity(groupby=False)
    assert df.sum() == pytest.approx(total.sum())


def test_groupby_group_keeps_blank_pointers(zoned):
    buses = zoned.c.buses.static
    buses.loc[buses.country == "NO", "bidding_zone"] = ""
    df = zoned.statistics.installed_capacity(groupby="bidding_zone")
    total = zoned.statistics.installed_capacity(groupby=False)
    assert set(df.index.get_level_values("bidding_zone")) == {"", "north", "south"}
    assert df.sum() == pytest.approx(total.sum())


def test_groupby_group_prefers_component_column(zoned):
    zoned.c.generators.static["bidding_zone"] = "south"
    df = zoned.statistics.installed_capacity(groupby="bidding_zone")
    capacity = zoned.statistics.installed_capacity(groupby=False)
    assert df["Generator"].index.tolist() == ["south"]
    assert df.sum() == pytest.approx(capacity.sum())


@pytest.mark.parametrize(
    ("groupby", "match"),
    [
        ("not_a_group", "Unknown grouper not_a_group"),
        ("bidding_zone.tso2", "Group 'bidding_zone' has no attribute 'tso2'"),
    ],
)
def test_groupby_unknown_key_raises(zoned, groupby, match):
    with pytest.raises(KeyError, match=match):
        zoned.statistics.energy_balance(groupby=groupby)


@pytest.mark.parametrize(
    ("nice_names", "expected"),
    [(True, {"North", "south"}), (False, {"north", "south"})],
)
def test_groupby_group_nice_names(zoned, nice_names, expected):
    zoned.groups.bidding_zone.static["nice_name"] = ["North", ""]
    df = zoned.statistics.installed_capacity(
        groupby="bidding_zone", nice_names=nice_names
    )
    assert set(df.index.get_level_values("bidding_zone")) == expected


@pytest.mark.parametrize(
    ("groupby", "table", "label"),
    [("bidding_zone", "bidding_zone", "north"), ("carrier", "carriers", "gas")],
)
def test_nice_names_per_network(zoned, groupby, table, label):
    other = zoned.copy()
    zoned.groups[table].static.loc[label, "nice_name"] = "N-a"
    other.groups[table].static.loc[label, "nice_name"] = "N-b"
    nc = pypsa.NetworkCollection([zoned, other], index=["a", "b"])
    df = nc.statistics.installed_capacity(groupby=groupby, components="Generator")
    assert {("a", "N-a"), ("b", "N-b")} <= set(df.index)
    assert not {("a", "N-b"), ("b", "N-a")} & set(df.index)


def test_groupby_group_nice_names_per_scenario(zoned):
    zoned.groups.bidding_zone.static["nice_name"] = ["N", ""]
    zoned.set_scenarios(["x", "y"])
    zoned.groups.bidding_zone.static.loc[("y", "north"), "nice_name"] = "M"
    df = zoned.statistics.installed_capacity(
        groupby="bidding_zone", components="Generator"
    )
    assert df.index.tolist() == [("x", "N"), ("x", "south"), ("y", "M"), ("y", "south")]


@pytest.mark.parametrize(
    ("nice_names", "expected"),
    [(True, {"United Kingdom", "NO", "DE"}), (False, {"UK", "NO", "DE"})],
)
def test_country_grouper_takes_bus_country(ac_dc_network_r, nice_names, expected):
    n = ac_dc_network_r
    n.groups.add("country", ["UK", "NO", "DE"], nice_name=["United Kingdom", "", ""])
    n.c.generators.static["country"] = "DE"
    df = n.statistics.installed_capacity(
        groupby="country", components="Generator", nice_names=nice_names
    )
    assert set(df.index) == expected


def test_groupby_keyed_group_follows_port(zoned):
    zoned.groups.add(
        "zc",
        keys=["bidding_zone", "carrier"],
        bidding_zone=["north", "south"],
        carrier="DC",
    )
    kwargs = {"components": "Link", "at_port": "all"}
    keyed = zoned.statistics.installed_capacity(groupby="zc", **kwargs)
    zones = zoned.statistics.installed_capacity(groupby="bidding_zone", **kwargs)
    assert keyed.rename({"0": "north", "1": "south"}).to_dict() == zones.to_dict()
    assert zones.to_dict() == {"north": -1000.0, "south": 1000.0}


@pytest.mark.parametrize(
    ("nice_name", "color", "expected"),
    [
        (
            ["North", ""],
            ["#ff0000", "#0000ff"],
            {"North": "#ff0000", "south": "#0000ff"},
        ),
        ([np.nan, "S"], ["#ff0000", "#0000ff"], {"north": "#ff0000", "S": "#0000ff"}),
        (["N", "S"], ["#ff0000", ""], {"N": "#ff0000", "S": "#808080"}),
        (["N", "S"], ["#ff0000", np.nan], {"N": "#ff0000", "S": "#808080"}),
    ],
)
def test_plot_takes_group_colors(zoned, nice_name, color, expected):
    zoned.groups.bidding_zone.static["nice_name"] = nice_name
    zoned.groups.bidding_zone.static["color"] = color
    fig = zoned.statistics.installed_capacity.iplot.bar(
        x="value", y="carrier", color="bidding_zone"
    )
    assert {t.name: to_hex(t.marker.color) for t in fig.data} == expected
    fig, _, g = zoned.statistics.installed_capacity.plot.bar(
        x="value", y="carrier", color="bidding_zone"
    )
    handles = zip(g.legend.texts, g.legend.legend_handles, strict=True)
    assert {t.get_text(): to_hex(h.get_facecolor()) for t, h in handles} == expected
    plt.close(fig)


@pytest.fixture
def shaped(zoned):
    zoned.groups.bidding_zone.add("east", tso="T3")
    zones = ["north", "south", "east"]
    geometry = gpd.GeoSeries(
        [box(i, 0, i + 1, 1) for i in range(3)], index=zones, crs=zoned.crs
    )
    zoned.add("Shape", zones, geometry=geometry, component="bidding_zone", idx=zones)
    return zoned


def test_map_fills_group_shapes(shaped):
    fig, ax = shaped.statistics.installed_capacity.plot.map(
        groupby="bidding_zone", geomap=False
    )
    expected = shaped.statistics.installed_capacity(
        groupby="bidding_zone", components="Generator", nice_names=False
    )
    filled, missing = ax.collections
    assert list(filled.get_array()) == expected[["north", "south"]].to_list()
    assert [to_hex(c) for c in missing.get_facecolor()] == ["#d3d3d3"]
    plt.close(fig)


@pytest.mark.parametrize(
    ("scenarios", "groupby", "error"),
    [
        (False, ["bidding_zone", "carrier"], ValueError),
        (True, "bidding_zone", NotImplementedError),
    ],
)
def test_map_of_group_shapes_raises(shaped, scenarios, groupby, error):
    if scenarios:
        shaped.set_scenarios(["x", "y"])
    with pytest.raises(error):
        shaped.statistics.installed_capacity.plot.map(groupby=groupby, geomap=False)
