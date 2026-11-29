# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pickle

import pandas as pd
import pytest

import pypsa
from pypsa.components.groups import Group

CCL = {
    "keys": ["country", "carrier"],
    "country": ["DE", "DE"],
    "carrier": ["solar", "onwind"],
    "max": [50e3, 80e3],
}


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
    assert "ccl" not in n._registries["groups"]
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
        ("buses", "built-in"),
        ("country", "exists already"),
        ("Generator", "component name"),
        ("links", "component name"),
        ("snapshot", "reserved"),
        ("scenario", "reserved"),
        ("global_constraint", "reserved"),
        ("bus", "pointer"),
        ("bus1", "pointer"),
        ("carrier", "pointer"),
        ("type", "pointer"),
        ("add", "attribute"),
        ("country_tso", "extend"),
        ("line", "extend"),
    ],
)
def test_name_refused(n, name, match):
    with pytest.raises(ValueError, match=match):
        n.groups.add(name)


def test_name_refused_as_prefix(n):
    n.groups.add("zone_tso")
    with pytest.raises(ValueError, match="extend"):
        n.groups.add("zone")


@pytest.mark.parametrize("column", ["i", "t_x"])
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
    assert "groups" not in n._registries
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
