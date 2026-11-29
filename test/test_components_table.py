# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import logging

import numpy as np
import pandas as pd
import pytest

import pypsa
from pypsa.components.table import NetworkTable

NAMES = ["DE", "FR"]


@pytest.fixture
def n():
    n = pypsa.Network()
    n.set_snapshots(range(3))
    return n


@pytest.fixture
def table(n):
    t = NetworkTable(n, "country")
    x = pd.DataFrame(1.0, index=n.snapshots, columns=NAMES)
    t.add(NAMES, nice_name=["Germany", "France"], x=x)
    return t


def test_table_without_schema(table):
    assert len(table) == 2
    assert not table.empty
    assert NetworkTable(table.n, "country").empty
    assert repr(table).startswith("'country' Components")
    assert table.da.nice_name.dims == ("name",)
    assert table.da.x.dims == ("snapshot", "name")
    assert set(table.ds.data_vars) == {"nice_name", "x"}


def test_table_equals(n, table):
    other = NetworkTable(n, "country")
    other.add(NAMES, nice_name=["Germany", "France"])
    assert other != table
    other.add(NAMES, x=pd.DataFrame(1.0, index=n.snapshots, columns=NAMES))
    assert other == table
    renamed = NetworkTable(n, "zone")
    renamed.add(NAMES, nice_name=["Germany", "France"], x=table.dynamic.x)
    assert renamed != table


@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (1.5, "float64"),
        ([1, 2], "int64"),
        ([True, False], "bool"),
        (pd.Series([1.0, 2.0], index=NAMES), "float64"),
    ],
)
def test_add_static(n, caplog, value, dtype):
    t = NetworkTable(n, "country")
    with caplog.at_level(logging.WARNING):
        t.add(NAMES, color=value)
    assert not caplog.records
    assert t.static.index.name == "name"
    assert t.static.color.dtype == dtype
    assert not t.dynamic


@pytest.mark.parametrize("kind", ["frame", "array", "single"])
def test_add_dynamic(n, kind):
    t = NetworkTable(n, "country")
    values = np.arange(6.0).reshape(3, 2)
    if kind == "frame":
        t.add(NAMES, p=pd.DataFrame(values, index=n.snapshots, columns=NAMES))
    elif kind == "array":
        t.add(NAMES, p=values)
    else:
        t.add("DE", p=pd.Series(values[:, 0], index=n.snapshots))
    names = t.names
    expected = pd.DataFrame(values[:, : len(names)], index=n.snapshots, columns=names)
    pd.testing.assert_frame_equal(t.dynamic.p, expected, check_names=False)
    assert t.dynamic.p.columns.name == "name"
    assert t.static.columns.empty


def test_add_names_without_columns(n):
    t = NetworkTable(n, "country")
    t.add(NAMES)
    t.add("PL")
    assert list(t.names) == [*NAMES, "PL"]
    assert not t.empty


@pytest.mark.parametrize("value", [{"a": 1}, [1, 2, 3]])
def test_add_invalid(n, value):
    with pytest.raises((TypeError, ValueError)):
        NetworkTable(n, "country").add(NAMES, v=value)


@pytest.mark.parametrize(("overwrite", "expected"), [(False, "Germany"), (True, "DE")])
def test_add_existing(table, overwrite, expected):
    table.add(["DE", "PL"], nice_name=["DE", "Poland"], overwrite=overwrite)
    assert list(table.names) == (["FR", "DE", "PL"] if overwrite else NAMES + ["PL"])
    assert table.static.nice_name["DE"] == expected
    assert ("DE" in table.dynamic.x) is not overwrite


def test_remove_and_rename(table):
    table.remove("FR")
    table.rename_component_names(DE="PL")
    assert list(table.static.index) == ["PL"]
    assert list(table.dynamic.x.columns) == ["PL"]


def test_follow_snapshots_and_periods(n, table):
    n.set_snapshots(range(4))
    table._reindex_snapshots()
    assert table.dynamic.x.index.equals(n.snapshots)
    assert table.dynamic.x.loc[3].isna().all()
    table._repeat_periods(pd.Index([2030, 2040], name="period"))
    assert table.dynamic.x.index.names == ["period", "timestep"]
    assert len(table.dynamic.x) == 8


def test_follow_scenarios(n, table):
    created_before = table
    n.set_scenarios(["low", "high"])
    created_after = NetworkTable(n, "country")
    created_after.add(NAMES, nice_name=["Germany", "France"], x=1.0)
    created_before._expand_scenarios(n.scenarios)
    for t in (created_before, created_after):
        assert t.static.index.names == ["scenario", "name"]
        assert len(t) == 4
        assert list(t.names) == NAMES
        assert t.da.nice_name.dims == ("scenario", "name")
    assert set(created_before.da.x.dims) == {"snapshot", "scenario", "name"}
    created_before._select_scenario("low")
    assert created_before.static.index.name == "name"
    assert created_before.dynamic.x.columns.name == "name"


def test_components_active_has_snapshots(ac_dc_network):
    assert "snapshot" in ac_dc_network.c.generators.da.active.dims
