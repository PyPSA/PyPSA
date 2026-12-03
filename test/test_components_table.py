# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import logging

import numpy as np
import pandas as pd
import pytest

import pypsa
from pypsa.components.table import Table

NAMES = ["DE", "FR"]


@pytest.fixture
def n():
    n = pypsa.Network()
    n.set_snapshots(range(3))
    return n


class _PropertyTable(Table):
    @property
    def static(self) -> pd.DataFrame:
        return self._static

    @static.setter
    def static(self, value: pd.DataFrame) -> None:
        self._static = value


def _filled(t: Table) -> Table:
    x = pd.DataFrame(1.0, index=t.n.snapshots, columns=NAMES)
    t.add(NAMES, nice_name=["Germany", "France"], x=x)
    return t


@pytest.fixture
def table(n):
    return _filled(Table(n, "country"))


def test_table_without_schema(table):
    assert len(table) == 2
    assert not table.empty
    assert repr(table).startswith("'country' Components")
    assert Table(table.n, "country").empty
    assert table.da.nice_name.dims == ("name",)
    assert table.da.x.dims == ("snapshot", "name")
    assert set(table.ds.data_vars) == {"nice_name", "x"}


def test_table_equals(n, table):
    other = Table(n, "country")
    other.add(NAMES, nice_name=["Germany", "France"])
    assert other != table
    other.add(NAMES, x=pd.DataFrame(1.0, index=n.snapshots, columns=NAMES))
    assert other == table
    renamed = Table(n, "zone")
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
    t = Table(n, "country")
    with caplog.at_level(logging.WARNING):
        t.add(NAMES, color=value)
    assert not caplog.records
    assert t.static.index.name == "name"
    assert t.static.color.dtype == dtype
    assert not t.dynamic


@pytest.mark.parametrize("kind", ["frame", "array", "single"])
def test_add_dynamic(n, kind):
    t = Table(n, "country")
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
    t = Table(n, "country")
    t.add(NAMES)
    t.add("PL")
    assert list(t.names) == [*NAMES, "PL"]
    assert not t.empty


@pytest.mark.parametrize("value", [{"a": 1}, [1, 2, 3]])
def test_add_invalid(n, value):
    with pytest.raises((TypeError, ValueError)):
        Table(n, "country").add(NAMES, v=value)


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


def test_table_empty(table):
    table.static = table.static.iloc[:0]
    assert len(table) == 0
    assert table.empty
    assert repr(table) == "Empty 'country' Components"


def test_len_counts_scenarios(ac_dc_stochastic):
    c = ac_dc_stochastic.c.generators
    assert len(c) == len(c.static) == 2 * len(c.names)
    assert repr(c).endswith(f"Components: {len(c.static)}")


@pytest.mark.parametrize("cls", [Table, _PropertyTable])
def test_setitem(n, cls):
    t = _filled(cls(n, "country"))
    static = t.static.iloc[:1]
    t["static"] = static
    assert t.static is static
    assert len(t) == 1
    for key in ["unknown", "names"]:
        with pytest.raises(KeyError, match=f"'{key}' not found"):
            t[key] = None
