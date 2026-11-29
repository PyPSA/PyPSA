# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pandas as pd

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
