# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pickle

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

import pypsa
from pypsa.components.groups import Group
from pypsa.consistency import ConsistencyError

CCL = {
    "keys": ["country", "carrier"],
    "country": ["DE", "DE"],
    "carrier": ["solar", "onwind"],
    "max": [50e3, 80e3],
}


def _user_names(n):
    return [g.name for g in n.groups if isinstance(g, Group)]


@pytest.fixture
def n():
    n = pypsa.Network()
    n.add("Bus", "b0")
    n.add("Carrier", ["solar", "onwind"])
    n.groups.add("country", ["DE", "FR"], nice_name=["Germany", "France"])
    return n


def test_add_plain_group(n):
    g = n.groups.country
    assert isinstance(g, Group)
    assert g is n.groups["country"]
    assert g.keys == ()
    assert list(g.names) == ["DE", "FR"]
    assert g.static.nice_name.to_list() == ["Germany", "France"]
    assert repr(g).splitlines()[0] == "'country' Group"
    assert repr(n.groups.add("zone")) == "Empty 'zone' Group"
    assert n._registries["groups"] == {"country": {"keys": []}, "zone": {"keys": []}}


def test_add_keyed_group(n):
    g = n.groups.add("ccl", **CCL)
    assert g.keys == ("country", "carrier")
    assert list(g.names) == ["0", "1"]
    assert "Keys: country, carrier" in repr(g)
    g.add(country="FR", carrier="solar", max=1.0)
    assert list(g.names) == ["0", "1", "2"]


def test_add_keyed_row_with_series(n):
    n.set_snapshots(range(3))
    g = n.groups.add("ccl", keys=["country", "carrier"])
    g.add(country="DE", carrier="solar", demand=pd.Series([1.0, 2.0, 3.0]))
    assert g.dynamic.demand["0"].to_list() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ({"country": ["DE", ""], "carrier": ["solar", "onwind"]}, "blank"),
        ({"country": "DE", "carrier": ["solar", None]}, "blank"),
        ({"carrier": ["solar", "onwind"]}, "blank"),
        ({"country": "DE", "carrier": ["solar", "solar"]}, "unique"),
    ],
)
def test_keyed_group_rejects_rows(n, rows, match):
    with pytest.raises(ValueError, match=match):
        n.groups.add("ccl", keys=["country", "carrier"], **rows)
    assert "ccl" not in n.groups
    g = n.groups.add("ccl", keys=["country", "carrier"], country="FR", carrier="solar")
    with pytest.raises(ValueError, match=match):
        g.add(**rows)
    assert list(g.names) == ["0"]


@pytest.mark.parametrize(
    ("keys", "match"),
    [
        (["country", "country"], "distinct"),
        (["location"], "not groups"),
        (["sub_network"], "not groups"),
        (["ccl"], "not groups"),
    ],
)
def test_keys_must_be_groups(n, keys, match):
    with pytest.raises(ValueError, match=match):
        n.groups.add("ccl", keys=keys)


def test_plain_group_needs_names(n):
    with pytest.raises(ValueError, match="row names"):
        n.groups.country.add(nice_name="Poland")
    with pytest.raises(ValueError, match="row names"):
        n.groups.add("zone", nice_name="x")
    assert "zone" not in n.groups


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("1zone", "identifier"),
        ("_zone", "identifier"),
        ("Zone", "lower-case"),
        ("bus_Generator", "lower-case"),
        ("buses", "component name"),
        ("country", "exists already"),
        ("links", "component name"),
        ("snapshot", "reserved"),
        ("scenario", "reserved"),
        ("global_constraint", "component name"),
        ("storage_unit", "component name"),
        ("bus", "component name"),
        ("bus1", "pointer"),
        ("carrier", "component name"),
        ("type", "pointer"),
        ("p_nom", "not a string"),
        ("efficiency", "not a string"),
        ("add", "attribute"),
        ("country_tso", "extend"),
        ("line", "component name"),
        ("snapshots", "files"),
        ("network", "files"),
        ("investment", "extend"),
    ],
)
def test_name_refused(n, name, match):
    with pytest.raises(ValueError, match=match):
        n.groups.add(name)


def test_name_n_is_reachable(n):
    n.groups.add("n", ["x"])
    assert isinstance(n.groups.n, Group)


def test_name_refused_as_prefix(n):
    n.groups.add("zone_tso")
    with pytest.raises(ValueError, match="extend"):
        n.groups.add("zone")


@pytest.mark.parametrize("column", ["i", "t_x", "pw_x"])
def test_column_refused(n, column):
    with pytest.raises(ValueError, match="reserved"):
        n.groups.country.add("PL", **{column: 1})


def test_builtin_groups_are_components(n):
    assert [g.name for g in n.groups] == [
        "Bus",
        "Carrier",
        "GlobalConstraint",
        "country",
    ]
    assert n.groups.carriers is n.c.carriers
    assert n.groups["buses"] is n.c.buses
    assert len(n.groups) == 4
    assert "buses" in n.groups
    assert "Bus" not in n.groups
    assert {"buses", "carriers", "global_constraints", "country"} <= set(dir(n.groups))
    assert repr(n.groups).splitlines()[-1] == "- 2 'country' Group"
    with pytest.raises(ValueError, match="cannot be removed"):
        n.groups.remove("carriers")


def test_remove(n):
    n.groups.add("ccl", **CCL)
    with pytest.raises(ValueError, match="key of the groups"):
        n.groups.remove("country")
    n.groups.remove("ccl")
    n.groups.remove("country")
    assert len(n.groups) == 3
    with pytest.raises(AttributeError, match="no group"):
        _ = n.groups.country
    with pytest.raises(KeyError):
        n.groups.remove("country")


def test_rename_group_row_updates_pointers(n):
    n.add("Generator", "g", bus="b0", country="DE")
    n.c.buses.static["country"] = "FR"
    n.groups.add("ccl", **CCL)
    n.groups.add("zone", ["north"], country="DE")
    n.groups.country.rename_component_names(DE="DEU")
    assert n.c.generators.static.country.to_list() == ["DEU"]
    assert n.c.buses.static.country.to_list() == ["FR"]
    assert n.groups.ccl.static.country.to_list() == ["DEU", "DEU"]
    assert n.groups.zone.static.country.to_list() == ["DEU"]


def test_rename_group_row_refuses_existing_label(n):
    n.groups.add("ccl", **CCL)
    with pytest.raises(ValueError, match="repeat"):
        n.groups.country.rename_component_names(DE="FR")
    assert n.groups.ccl.static.country.to_list() == ["DE", "DE"]


def test_labels_are_strings(n):
    n.groups.add("zone", ["1"])
    n.add("Load", ["l0", "l1"], bus="b0", zone=["1", ""])
    n.groups.add("site", ["s"], zone="1")
    n.consistency_check(strict=["unknown_group_labels"])
    n.groups.zone.rename_component_names(**{"1": "2"})
    assert n.c.loads.static.zone.to_list() == ["2", ""]
    assert n.groups.site.static.zone.to_list() == ["2"]


@pytest.mark.parametrize("label", [1, 1.0, True])
def test_pointer_to_group_must_be_string(n, label):
    n.groups.add("zone", ["1"])
    with pytest.raises(TypeError, match="must hold strings"):
        n.add("Load", "l0", bus="b0", zone=label)
    with pytest.raises(TypeError, match="must hold strings"):
        n.groups.add("site", ["s"], zone=label)
    assert n.c.loads.empty
    assert "site" not in n.groups


def test_rename_builtin_updates_groups(n):
    n.groups.add("ccl", **CCL)
    n.c.carriers.rename_component_names(solar="pv")
    assert n.groups.ccl.static.carrier.to_list() == ["pv", "onwind"]


def test_column_is_pointer_only_with_group(n):
    n.add("Generator", "g", bus="b0", location="x")
    n.groups.add("location", ["x"])
    n.groups.location.rename_component_names(x="y")
    assert n.c.generators.static.location.to_list() == ["y"]
    n.groups.remove("location")
    n.groups.add("zone", ["y"])
    n.groups.zone.rename_component_names(y="z")
    assert n.c.generators.static.location.to_list() == ["y"]


def test_group_follows_scenarios(n):
    n.set_scenarios(["low", "high"])
    g = n.groups.add("ccl", **CCL)
    assert g.static.index.names == ["scenario", "name"]
    assert list(g.names) == ["0", "1"]
    with pytest.raises(ValueError, match="unique"):
        g.add("2", country="DE", carrier="solar")


def test_group_survives_pickle(n):
    n.groups.add("ccl", **CCL)
    restored = pickle.loads(pickle.dumps(n))
    assert restored.groups.ccl.keys == ("country", "carrier")
    assert restored.groups.ccl.n is restored
    pd.testing.assert_frame_equal(restored.groups.ccl.static, n.groups.ccl.static)


@pytest.fixture
def m(n):
    n.set_snapshots(range(3))
    n.groups.add("ccl", **CCL)
    demand = pd.DataFrame({"north": [1.0, 2.0, 3.0]}, index=n.snapshots)
    n.groups.add("zone", ["north"], demand=demand)
    return n


def _other(m, **groups):
    other = pypsa.Network()
    other.set_snapshots(m.snapshots)
    for name, rows in groups.items():
        other.groups.add(name, **rows)
    return other


@pytest.mark.parametrize(
    "build",
    [
        lambda m: m.copy(),
        lambda m: m.copy(snapshots=m.snapshots),
        lambda m: m.slice_network(buses=[]),
        lambda m: pypsa.Network().merge(m, with_time=False),
    ],
    ids=["copy", "copy_snapshots", "slice", "merge"],
)
def test_groups_kept(m, build):
    other = build(m)
    assert _user_names(other) == _user_names(m)
    for name in _user_names(m):
        pd.testing.assert_frame_equal(other.groups[name].static, m.groups[name].static)
        assert other.groups[name].n is other


def test_slice_keeps_bus_pointers_inside(n):
    n.add("Bus", ["b1", "b2"])
    n.groups.add("site", ["s0", "s2"], bus=["b0", "b2"])
    n.groups.add("cap", keys=["bus", "carrier"], bus=["b0", "b2"], carrier="solar")
    sliced = n.slice_network(buses=["b0", "b1"])
    assert sliced.groups.site.static.bus.fillna("").to_list() == ["b0", ""]
    assert sliced.groups.cap.static.bus.to_list() == ["b0"]
    sliced.consistency_check(strict=["unknown_group_labels", "group_keys"])


def test_snapshot_selection(m):
    expected = m.groups.zone.dynamic.demand.iloc[1:]
    sliced = m.slice_network(snapshots=slice(1, None))
    for other in [m.copy(snapshots=m.snapshots[1:]), sliced]:
        pd.testing.assert_frame_equal(other.groups.zone.dynamic.demand, expected)


def test_groups_follow_snapshots_and_periods(m):
    m.set_snapshots(range(4))
    assert m.groups.zone.dynamic.demand.north.isna().to_list() == [False] * 3 + [True]
    m.set_investment_periods([2030, 2040])
    assert m.groups.zone.dynamic.demand.index.equals(m.snapshots)


def test_groups_follow_scenarios(m):
    m.set_scenarios({"low": 0.5, "high": 0.5})
    m.groups.country.static.loc[("high", "FR"), "nice_name"] = "Frankreich"
    assert m.groups.zone.dynamic.demand.columns.names == ["scenario", "name"]
    high = m.get_scenario("high")
    assert high.groups.country.static.nice_name.to_list() == ["Germany", "Frankreich"]
    assert high.groups.zone.dynamic.demand.columns.to_list() == ["north"]
    assert high.groups.ccl.static.index.names == ["name"]


def test_merge_unites_rows(m):
    other = _other(
        m, country={"names": ["DE", "PL"], "nice_name": ["Germany", "Poland"]}
    )
    other.groups.add("region", ["east"])
    merged = m.merge(other)
    assert list(merged.groups.country.names) == ["DE", "FR", "PL"]
    assert _user_names(merged) == ["country", "ccl", "zone", "region"]
    assert merged.groups.region.n is merged
    assert list(m.groups.country.names) == ["DE", "FR"]


def test_merge_fills_blank_cells(m):
    other = _other(m, country={"names": ["DE", "FR"], "iso": ["DEU", ""]})
    other.groups.country.static.loc["FR", "nice_name"] = None
    merged = m.merge(other)
    assert merged.groups.country.static.nice_name.to_list() == ["Germany", "France"]
    assert merged.groups.country.static.iso["DE"] == "DEU"


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        ({"country": {"names": "DE", "nice_name": "Deutschland"}}, "different data"),
        ({"country_tso": {}}, "extend"),
        ({"country": {}, "ccl": {"keys": ["country"]}}, "different 'groups' entry"),
        (
            {
                "country": {},
                "ccl": {
                    "names": "2",
                    "keys": CCL["keys"],
                    "country": "DE",
                    "carrier": "solar",
                },
            },
            "unique",
        ),
        (
            {"zone": {"names": "north", "demand": pd.Series([1.0, 2.0, 4.0])}},
            "different data",
        ),
    ],
    ids=["static", "name", "keys", "key_tuples", "dynamic"],
)
def test_merge_refuses_clash(m, groups, match):
    other = _other(m, **groups)
    with pytest.raises(ValueError, match=match):
        m.merge(other, inplace=True)
    assert len(m.groups.ccl) == 2
    assert _user_names(m) == ["country", "ccl", "zone"]


def test_equals_and_repr_see_groups(m):
    other = m.copy()
    assert other.equals(m)
    other.groups.zone.dynamic.demand.iloc[0, 0] = 9.0
    assert not other.equals(m)
    assert "Groups:\n - country: 2\n - ccl: 2\n - zone: 1\n" in repr(m)


def test_collection_reaches_groups(m):
    other = m.copy()
    other.groups.country.add("PL")
    nc = pypsa.NetworkCollection([m, other], index=pd.Index(["a", "b"], name="run"))
    assert nc.groups.country.static.index.to_list() == [
        ("a", "DE"),
        ("a", "FR"),
        ("b", "DE"),
        ("b", "FR"),
        ("b", "PL"),
    ]
    assert nc.groups["zone"].dynamic.demand.columns.to_list() == [
        ("a", "north"),
        ("b", "north"),
    ]


def test_shapes_of_group(n):
    square = Polygon([(0, 0), (1, 0), (1, 1)])
    geometry = gpd.GeoSeries(square, index=["s0", "s1"], crs=n.crs)
    n.add(
        "Shape", ["s0", "s1"], geometry=geometry, component="country", idx=["DE", "XX"]
    )
    with pytest.raises(ConsistencyError, match="related to component country"):
        n.consistency_check(strict=["shapes"])
    n.groups.country.rename_component_names(DE="DEU")
    assert n.c.shapes.static.idx.to_list() == ["DEU", "XX"]
    n.remove("Shape", "s1")
    n.consistency_check(strict=["shapes"])


@pytest.mark.parametrize(("component", "idx"), [("country", "DE"), ("Bus", "b0")])
def test_shapes_consistent_with_scenarios(n, component, idx):
    square = Polygon([(0, 0), (1, 0), (1, 1)])
    n.add("Shape", "s0", geometry=square, component=component, idx=idx)
    n.set_scenarios(["a", "b"])
    n.consistency_check(strict=["shapes"])
