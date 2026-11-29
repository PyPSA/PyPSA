# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import geopandas as gpd
import matplotlib.pyplot as plt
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


def _expected(n, c, port, values):
    if "scenario" in values.index.names:
        values = values.xs(n.scenarios[0], level="scenario")
    return n.c[c].static[f"bus{port}"].map(values)


@pytest.mark.parametrize("nice_names", [True, False])
@pytest.mark.parametrize("key", BUS_GROUPERS)
def test_bus_groupers_unchanged(grouper_network, key, nice_names):
    n = grouper_network
    for c in n.components:
        if c.static.empty or not c.ports:
            continue
        for port in c.ports:
            values = n.c.buses.static[BUS_GROUPERS[key]]
            if key == "bus_carrier":
                values = groupers.carrier(n, "Bus", nice_names=nice_names)
            result = groupers[key](n, c.name, port=port, nice_names=nice_names)
            expected = _expected(n, c.name, port, values).rename(key)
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


def test_groupby_group_prefers_component_column(zoned):
    zoned.c.generators.static["bidding_zone"] = "south"
    df = zoned.statistics.installed_capacity(groupby="bidding_zone")
    capacity = zoned.statistics.installed_capacity(groupby=False)
    assert df["Generator"].index.tolist() == ["south"]
    assert df.sum() == pytest.approx(capacity.sum())


def test_groupby_unknown_key_raises(ac_dc_network_r):
    with pytest.raises(KeyError, match="Unknown grouper not_a_group"):
        ac_dc_network_r.statistics.energy_balance(groupby="not_a_group")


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


def test_country_grouper_takes_group_nice_names(ac_dc_network_r):
    n = ac_dc_network_r
    n.groups.add("country", ["UK", "NO", "DE"], nice_name=["United Kingdom", "", ""])
    df = n.statistics.installed_capacity(groupby="country")
    assert set(df.index.get_level_values("country")) == {"United Kingdom", "NO", "DE"}


def test_plot_takes_group_colors(zoned):
    zoned.groups.bidding_zone.static["nice_name"] = ["North", ""]
    zoned.groups.bidding_zone.static["color"] = ["#ff0000", "#0000ff"]
    fig = zoned.statistics.installed_capacity.iplot.bar(
        x="value", y="carrier", color="bidding_zone"
    )
    assert {t.name: t.marker.color for t in fig.data} == {
        "North": "#ff0000",
        "south": "#0000ff",
    }
    fig, _, g = zoned.statistics.installed_capacity.plot.bar(
        x="value", y="carrier", color="bidding_zone"
    )
    colors = {k: to_hex(v[0].get_facecolor()) for k, v in g._legend_data.items()}
    assert colors == {"North": "#ff0000", "south": "#0000ff"}
    plt.close(fig)


def test_map_fills_group_shapes(zoned):
    zones = ["north", "south"]
    geometry = gpd.GeoSeries(box(0, 0, 1, 1), index=["s0", "s1"], crs=zoned.crs)
    zoned.add(
        "Shape", geometry.index, geometry=geometry, component="bidding_zone", idx=zones
    )
    fig, ax = zoned.statistics.installed_capacity.plot.map(
        groupby="bidding_zone", geomap=False
    )
    expected = zoned.statistics.installed_capacity(
        groupby="bidding_zone", components="Generator", nice_names=False
    )
    assert list(ax.collections[0].get_array()) == expected[zones].to_list()
    plt.close(fig)
