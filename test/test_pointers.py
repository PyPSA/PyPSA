# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pytest

import pypsa
from pypsa._pointers import find_pointers

LINE_TYPE = "149-AL1/24-ST1A 110.0"
TRANSFORMER_TYPE = "0.25 MVA 20/0.4 kV"


@pytest.fixture
def pointer_network():
    n = pypsa.Network()
    n.add("Carrier", "AC")
    n.add("Bus", ["b0", "b1", "b2"], carrier="AC", sub_network="s")
    n.add("Generator", "g", bus="b0", carrier="AC")
    n.c.buses.static.loc["b0", "generator"] = "g"
    n.add("Line", "l", bus0="b0", bus1="b1", type=LINE_TYPE)
    n.add("Transformer", "t", bus0="b1", bus1="b2", type=TRANSFORMER_TYPE)
    n.add("Link", "k", bus0="b0", bus1="b1", bus2="b2")
    n.add("GlobalConstraint", "gc", bus="b2")
    n.add("SubNetwork", "s", slack_bus="b0")
    return n


@pytest.mark.parametrize(
    ("component", "column", "target", "port"),
    [
        ("Generator", "bus", "Bus", ""),
        ("Line", "bus0", "Bus", "0"),
        ("Link", "bus3", "Bus", "3"),
        ("Process", "bus12", "Bus", "12"),
        ("GlobalConstraint", "bus", "Bus", None),
        ("SubNetwork", "slack_bus", "Bus", None),
        ("Store", "carrier", "Carrier", None),
        ("Bus", "generator", "Generator", None),
        ("Line", "sub_network", "SubNetwork", None),
        ("Line", "type", "LineType", None),
        ("Transformer", "type", "TransformerType", None),
    ],
)
def test_find_pointers(component, column, target, port):
    pointer = find_pointers(component, [column])[column]
    assert pointer.target == target
    assert pointer.port(column) == port


@pytest.mark.parametrize(
    ("component", "column"),
    [
        ("Generator", "type"),
        ("Link", "type"),
        ("GlobalConstraint", "carrier_attribute"),
        ("Bus", "location"),
        ("Shape", "idx"),
    ],
)
def test_find_pointers_ignores_plain_columns(component, column):
    assert find_pointers(component, [column]) == {}


@pytest.mark.parametrize(
    ("component", "old", "list_name", "column"),
    [
        ("Bus", "b0", "generators", "bus"),
        ("Bus", "b2", "links", "bus2"),
        ("Bus", "b2", "global_constraints", "bus"),
        ("Bus", "b0", "sub_networks", "slack_bus"),
        ("Carrier", "AC", "buses", "carrier"),
        ("Generator", "g", "buses", "generator"),
        ("SubNetwork", "s", "buses", "sub_network"),
        ("LineType", LINE_TYPE, "lines", "type"),
        ("TransformerType", TRANSFORMER_TYPE, "transformers", "type"),
    ],
)
def test_rename_updates_pointers(pointer_network, component, old, list_name, column):
    n = pointer_network
    n.rename_component_names(component, **{old: "renamed"})
    values = n.c[list_name].static[column]
    assert "renamed" in values.to_list()
    assert old not in values.to_list()
