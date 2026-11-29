# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest

import pypsa
from pypsa._resolve import _table, resolve


@pytest.fixture
def n():
    n = pypsa.Network()
    n.add("Carrier", ["solar", "wind"])
    n.add("Bus", ["b0", "b1", "b2"], country=["DE", "FR", ""])
    n.add(
        "Generator",
        ["g0", "g1", "g2"],
        bus=["b0", "b1", "b2"],
        carrier=["solar", "wind", "solar"],
    )
    n.add("Link", "l0", bus0="b0", bus1="b1")
    n.groups.add("country", ["DE", "FR"], tso=["Amprion", "RTE"])
    n.groups.add(
        "ccl",
        keys=["country", "carrier"],
        country=["DE", "FR"],
        carrier="solar",
        max=[1.0, 2.0],
    )
    return n


@pytest.mark.parametrize(
    ("table", "target", "port", "expected"),
    [
        ("generators", "bus", "", {"g0": "b0", "g1": "b1", "g2": "b2"}),
        (
            "generators",
            "carrier.max_growth",
            "",
            {"g0": np.inf, "g1": np.inf, "g2": np.inf},
        ),
        ("generators", "country", "", {"g0": "DE", "g1": "FR", "g2": np.nan}),
        ("generators", "country.tso", "", {"g0": "Amprion", "g1": "RTE", "g2": np.nan}),
        ("generators", "bus.country", "", {"g0": "DE", "g1": "FR", "g2": ""}),
        ("generators", "ccl", "", {"g0": "0", "g1": np.nan, "g2": np.nan}),
        ("generators", "ccl.max", "", {"g0": 1.0, "g1": np.nan, "g2": np.nan}),
        ("links", "country", "0", {"l0": "DE"}),
        ("links", "country", "1", {"l0": "FR"}),
        ("carriers", "country", "", {"solar": np.nan, "wind": np.nan}),
        ("country", "country.tso", "", {"DE": "Amprion", "FR": "RTE"}),
        ("ccl", "country.tso", "", {"0": "Amprion", "1": "RTE"}),
    ],
)
def test_resolve(n, table, target, port, expected):
    result = resolve(_table(n, table), target, port)
    expected = pd.Series(expected, name=target).rename_axis("name")
    pd.testing.assert_series_equal(
        result, expected, check_dtype=False, check_index_type=False
    )


def test_direct_column_wins_over_chain(n):
    n.c.generators.static["country"] = ["FR", "", "DE"]
    assert resolve(n.c.generators, "country").tolist() == ["FR", np.nan, "DE"]


def test_resolve_follows_scenarios(n):
    n.set_scenarios({"low": 0.5, "high": 0.5})
    n.groups.country.static.loc[("high", "FR"), "tso"] = "X"
    result = resolve(n.c.generators, "country.tso")
    assert result.index.equals(n.c.generators.static.index)
    assert result.loc[:, "g1"].tolist() == ["RTE", "X"]


def _tie(n):
    n.groups.add("zone", ["z"])
    n.c.buses.static["zone"] = "z"
    n.c.carriers.static["zone"] = "z"


def _keyed_column(n):
    n.c.generators.static["ccl"] = "0"


def _cycle(n):
    n.groups.add("zone", ["z"], country="DE")
    n.groups.country.static["zone"] = "z"


@pytest.mark.parametrize(
    ("setup", "target", "error", "match"),
    [
        (None, "region", KeyError, "'region' is not a group"),
        (None, "country.capital", KeyError, "no attribute 'capital'"),
        (None, "links", KeyError, "'links' is not a group"),
        (_tie, "zone", ValueError, r"equal length: \['bus.zone', 'carrier.zone'\]"),
        (_cycle, "zone", ValueError, "cycle"),
        (_keyed_column, "ccl", ValueError, "column 'ccl' next to the group 'ccl'"),
    ],
)
def test_resolve_raises(n, setup, target, error, match):
    if setup:
        setup(n)
    with pytest.raises(error, match=match):
        resolve(n.c.generators, target)


@pytest.mark.parametrize(("table", "port"), [("links", ""), ("generators", "0")])
def test_resolve_needs_existing_port(n, table, port):
    with pytest.raises(KeyError, match=f"not through 'bus{port}'. Pass the `port`"):
        resolve(n.c[table], "country", port)
