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
    table.rename_component_names(DE="FR", FR="DE")
    assert list(table.names) == ["FR", "DE"]
    with pytest.raises(ValueError, match="repeat the names \\['FR'\\]"):
        table.rename_component_names(DE="FR")
    table.remove("FR")
    table.rename_component_names(DE="PL")
    assert list(table.static.index) == ["PL"]
    assert list(table.dynamic.x.columns) == ["PL"]


def test_rename_refuses_existing_component_name(n):
    n.add("Bus", ["a", "b"])
    with pytest.raises(ValueError, match="repeat"):
        n.c.buses.rename_component_names(a="b")
    assert list(n.c.buses.names) == ["a", "b"]


def test_components_active_has_snapshots(ac_dc_network):
    assert "snapshot" in ac_dc_network.c.generators.da.active.dims
