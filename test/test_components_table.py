# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pandas as pd
import pytest

from pypsa.components.table import NetworkTable
from pypsa.definitions.structures import Dict


class _Table(NetworkTable):
    name = "country"

    def __init__(self, n):
        self.n = n
        index = pd.Index(["DE", "FR"], name="name")
        self.static = pd.DataFrame({"nice_name": ["Germany", "France"]}, index=index)
        x = pd.DataFrame(1.0, index=n.snapshots, columns=index)
        self.dynamic = Dict({"x": x})
        super().__init__()


class _PropertyTable(_Table):
    @property
    def static(self) -> pd.DataFrame:
        return self._static

    @static.setter
    def static(self, value: pd.DataFrame) -> None:
        self._static = value


def test_table_without_schema(ac_dc_network):
    t = _Table(ac_dc_network)
    assert len(t) == 2
    assert not t.empty
    assert repr(t).startswith("'country' Components")
    assert t.da.nice_name.dims == ("name",)
    assert t.da.x.dims == ("snapshot", "name")
    assert set(t.ds.data_vars) == {"nice_name", "x"}
    assert t == _Table(ac_dc_network)


def test_components_active_has_snapshots(ac_dc_network):
    assert "snapshot" in ac_dc_network.c.generators.da.active.dims


def test_table_empty(ac_dc_network):
    t = _Table(ac_dc_network)
    t.static = t.static.iloc[:0]
    assert len(t) == 0
    assert t.empty
    assert repr(t) == "Empty 'country' Components"


def test_len_counts_scenarios(ac_dc_stochastic):
    c = ac_dc_stochastic.c.generators
    assert len(c) == len(c.static) == 2 * len(c.names)
    assert repr(c).endswith(f"Components: {len(c.static)}")


@pytest.mark.parametrize("cls", [_Table, _PropertyTable])
def test_setitem(ac_dc_network, cls):
    t = cls(ac_dc_network)
    static = t.static.iloc[:1]
    t["static"] = static
    assert t.static is static
    assert len(t) == 1
    for key in ["unknown", "names"]:
        with pytest.raises(KeyError, match=f"'{key}' not found"):
            t[key] = None
