# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pandas as pd
import pytest

import pypsa

BUSMAP = pd.Series({"a": "X", "b": "X", "c": "Y"})


@pytest.fixture
def n():
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2030-01-01", periods=4, freq="h"))
    n.add("Bus", ["a", "b", "c"], x=[0, 1, 2], y=0, country=["DE", "DE", "FR"])
    n.add("Carrier", "solar")
    n.groups.add("country", ["DE", "FR"], nice_name=["Germany", "France"])
    n.groups.add("site", ["s1", "s2"], bus=["a", "c"])
    limit = pd.DataFrame(
        {"0": [1.0, 2.0, 3.0, 4.0], "1": [1.0, 2.0, 3.0, 4.0], "2": 5.0},
        index=n.snapshots,
    )
    n.groups.add(
        "cap",
        keys=["bus", "carrier"],
        bus=["a", "b", "c"],
        carrier="solar",
        max=[1.0, 1.0, 2.0],
        limit=limit,
    )
    return n


def test_spatial_clustering_maps_groups(n):
    m = n.cluster.spatial.cluster_by_busmap(BUSMAP)
    assert m.c.buses.static.country.to_list() == ["DE", "FR"]
    pd.testing.assert_frame_equal(m.groups.country.static, n.groups.country.static)
    assert m.groups.site.static.bus.to_list() == ["X", "Y"]
    cap = m.groups.cap
    assert cap.static.index.to_list() == ["0", "2"]
    assert cap.static[["bus", "max"]].values.tolist() == [["X", 1.0], ["Y", 2.0]]
    assert cap.dynamic.limit.columns.to_list() == ["0", "2"]
    assert cap.dynamic.limit["0"].to_list() == [1.0, 2.0, 3.0, 4.0]


def test_spatial_clustering_merged_group_rows_must_agree(n):
    n.groups.cap.static.loc["1", "max"] = 5.0
    with pytest.raises(ValueError, match="group_strategies"):
        n.cluster.spatial.cluster_by_busmap(BUSMAP)
    strategies = {"cap": {"max": "sum"}}
    m = n.cluster.spatial.cluster_by_busmap(BUSMAP, group_strategies=strategies)
    assert m.groups.cap.static["max"].to_list() == [6.0, 2.0]


def test_spatial_clustering_refuses_unknown_group_strategies(n):
    with pytest.raises(ValueError, match="nope"):
        n.cluster.spatial.cluster_by_busmap(BUSMAP, group_strategies={"nope": {}})


def test_spatial_clustering_bus_pointer_uses_bus_strategies(n):
    n.c.buses.static.loc["b", "country"] = "FR"
    with pytest.raises(ValueError, match="do not agree"):
        n.cluster.spatial.cluster_by_busmap(BUSMAP)
    strategies = {"country": "first"}
    m = n.cluster.spatial.cluster_by_busmap(BUSMAP, bus_strategies=strategies)
    assert m.c.buses.static.country.to_list() == ["DE", "FR"]


def test_temporal_clustering_aggregates_groups(n):
    resampled = n.cluster.temporal.resample("2h")
    expected = pd.Series([1.5, 3.5], index=resampled.snapshots, name="0")
    pd.testing.assert_series_equal(resampled.groups.cap.dynamic.limit["0"], expected)
    downsampled = n.cluster.temporal.downsample(2)
    assert downsampled.groups.cap.dynamic.limit["0"].to_list() == [1.0, 3.0]


def test_temporal_segmentation_aggregates_groups(n):
    pytest.importorskip("tsam")
    n.add("Load", "load", bus="a", p_set=[1.0, 1.0, 5.0, 5.0])
    segmented = n.cluster.temporal.segment(2)
    limit = segmented.groups.cap.dynamic.limit
    assert limit.index.equals(segmented.snapshots)
    assert limit.columns.to_list() == ["0", "1", "2"]
