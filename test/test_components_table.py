# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pytest

from pypsa import Components
from pypsa.components.table import NetworkTable

TABLE_MEMBERS = [
    "add",
    "rename_component_names",
    "names",
    "snapshots",
    "scenarios",
    "has_scenarios",
    "empty",
    "ds",
    "equals",
    "_as_dynamic",
    "_as_xarray",
    "__len__",
    "__repr__",
]

ASSET_MEMBERS = [
    "defaults",
    "units",
    "ports",
    "unique_carriers",
    "extendables",
    "fixed",
    "committables",
    "modulars",
    "get_bounds_pu",
    "get_active_assets",
    "get_activity_mask",
    "active_assets",
    "periodized_cost",
    "capital_cost",
    "annuity",
    "overnight_cost",
    "_operational_attrs",
]


@pytest.mark.parametrize("member", TABLE_MEMBERS)
def test_table_members(member):
    assert hasattr(NetworkTable, member)
    assert hasattr(Components, member)


@pytest.mark.parametrize("member", ASSET_MEMBERS)
def test_asset_members_not_in_table(member):
    assert not hasattr(NetworkTable, member)
    assert hasattr(Components, member)


def test_table_layer_on_components(ac_dc_types):
    m = ac_dc_types.copy()
    for c in ac_dc_types.components:
        assert isinstance(c, NetworkTable)
        assert NetworkTable.equals(c, m.c[c.name]) == c.equals(m.c[c.name])
        attrs = {*c.static.columns, *c.dynamic} - {"active"}
        for attr in attrs:
            assert NetworkTable._as_xarray(c, attr).equals(c.da[attr])
        if "active" in c.static:
            assert "snapshot" not in NetworkTable._as_xarray(c, "active").dims
            assert "snapshot" in c.da.active.dims
