# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pandas as pd
import pytest

from pypsa.statistics import groupers

BUS_GROUPERS = {"bus_carrier": "carrier", "country": "country", "location": "location"}


def _with_bus_columns(n):
    buses = n.c.buses.static
    n.c.buses.static = buses.assign(
        country=[f"C{i % 3}" for i in range(len(buses))],
        location=[f"L{i % 2}" if i % 4 else "" for i in range(len(buses))],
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
