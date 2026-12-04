# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT


import linopy
import mathspec
import pandas as pd
import pytest
import yaml
from mathspec.errors import DimensionError

import pypsa
from pypsa.optimization.flat import SPEC, RecordSources, build_model, program


@pytest.fixture
def network() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2020-01-01", periods=6, freq="2h"))
    n.snapshot_weightings.loc[:, :] = 2.0
    n.add("Bus", ["a", "b", "c"])
    n.add("Generator", "coal", bus="a", p_nom=30, marginal_cost=10)
    n.add(
        "Generator",
        "wind",
        bus="b",
        p_nom_extendable=True,
        capital_cost=60,
        marginal_cost=0.1,
        p_max_pu=[0.9, 0.1, 0.8, 0.2, 0.6, 0.0],
    )
    n.add("Generator", "peaker", bus="c", p_nom=20, p_min_pu=0.25, marginal_cost=50)
    n.add("Load", "demand", bus="c", p_set=[50, 60, 70, 40, 55, 65])
    n.add("Link", "ac", bus0="a", bus1="c", p_nom=25, efficiency=0.9, marginal_cost=0.2)
    n.add(
        "Link",
        "dc",
        bus0="b",
        bus1="c",
        p_nom_extendable=True,
        capital_cost=5,
        efficiency=0.95,
        marginal_cost=[0.3, 0.5, 0.2, 0.6, 0.4, 0.1],
    )
    n.add(
        "Store",
        "battery",
        bus="c",
        e_nom_extendable=True,
        capital_cost=2,
        e_cyclic=True,
        max_hours=4,
    )
    n.add("Store", "tank", bus="b", e_nom=30, e_initial=10)
    return n


@pytest.fixture
def sources(network: pypsa.Network) -> RecordSources:
    return RecordSources(network.to_datarecord(), program())


def rows(sources: RecordSources, name: str) -> pd.DataFrame:
    return sources[name].to_pandas()


def test_connections_have_flat_labels(sources: RecordSources) -> None:
    connections = list(sources["connection"])
    assert {"coal:0", "ac:0", "ac:1", "dc:1", "tank:0"} <= set(connections)
    bus = rows(sources, "connection_bus").set_index("connection")["bus"]
    port = rows(sources, "connection_port").set_index("connection")["port"]
    entity = rows(sources, "connection_entity").set_index("connection")["entity"]
    assert (bus["ac:0"], bus["ac:1"], port["ac:1"], entity["ac:1"]) == (
        "a",
        "c",
        1,
        "ac",
    )


@pytest.mark.parametrize(
    ("attribute", "entity", "expected"),
    [
        ("p_min_pu", "coal", [0.0]),
        ("p_min_pu", "peaker", [0.25]),
        ("p_min_pu", "battery", [-1.0]),
        ("p_max_pu", "battery", [1.0]),
        ("p_set", "demand", [40.0, 50.0, 55.0, 60.0, 65.0, 70.0]),
        ("p_set", "coal", []),
        ("p_nom", "wind", [0.0]),
        ("p_nom", "battery", []),
        ("max_hours", "tank", [float("inf")]),
        ("max_hours", "coal", []),
        ("sign", "demand", [-1.0]),
        ("sign", "ac", []),
    ],
)
def test_defaults_fill_owning_types_only(
    sources: RecordSources, attribute: str, entity: str, expected: list[float]
) -> None:
    values = rows(sources, attribute)
    assert sorted(values[values["entity"] == entity][attribute].unique()) == expected


def test_null_axes_broadcast() -> None:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2020-01-01", periods=2, freq="h"))
    n.add("Bus", "a")
    n.add("Generator", "g", bus="a", p_nom=3, marginal_cost=1)
    n.set_scenarios({"low": 0.5, "high": 0.5})
    n.c.generators.static.loc[("high", "g"), "p_nom"] = 5
    toy = mathspec.to_spec(
        {
            "dimensions": {
                "scenario": {},
                "snapshot": {"dtype": "datetime", "ordered": True},
                "entity": {},
            },
            "parameters": {
                "p_nom": {"dims": ["scenario", "entity"]},
                "marginal_cost": {"dims": ["scenario", "snapshot", "entity"]},
            },
        }
    ).program
    sources = RecordSources(n.to_datarecord(), toy)
    p_nom = rows(sources, "p_nom").set_index("scenario")["p_nom"]
    assert p_nom.to_dict() == {"low": 3.0, "high": 5.0}
    cost = rows(sources, "marginal_cost")
    assert len(cost) == 4
    assert (cost["marginal_cost"] == 1.0).all()


def test_spec_keys_are_linopy_names(network: pypsa.Network) -> None:
    m = build_model(network)
    assert set(m.variables) == set(program().variables)
    assert set(m.constraints) == set(program().constraints)


def test_matches_optimize(network: pypsa.Network) -> None:
    m = build_model(network)
    m.solve("highs", output_flag=False)
    network.optimize(solver_name="highs", solver_options={"output_flag": False})
    c = network.components
    v2 = [c[ct].dynamic.p for ct in ("Generator", "Load", "Store")] + [
        c["Link"].dynamic.p0
    ]
    expected = pd.concat(v2, axis=1).T.rename_axis(index="entity", columns="snapshot")
    power = m.solution["power"].to_pandas()
    assert m.objective.value == pytest.approx(network.objective, rel=1e-9)
    pd.testing.assert_frame_equal(
        power, expected.loc[power.index], check_names=False, atol=1e-6
    )


def committable_build(
    network: pypsa.Network, committable: str, constraint: dict
) -> linopy.Model:
    spec = yaml.safe_load(SPEC.read_text())
    spec["dimensions"]["committable"] = {}
    spec["relations"]["committable_entity"] = {"key": "committable", "values": "entity"}
    spec["relations"]["entity_committable"] = {
        "key": "entity",
        "values": "committable",
        "missing": "absent",
    }
    spec["variables"]["status"] = {
        "dims": ["snapshot", "committable"],
        "domain": "binary",
    }
    spec["constraints"]["power_upper"]["where"] = (
        "power_rated AND NOT entity_committable"
    )
    spec["constraints"]["power_upper_committable"] = constraint
    lowered = mathspec.to_spec(spec)
    pair = pd.DataFrame({"committable": [committable], "entity": [committable]})
    extra = {
        "committable": pd.Index([committable], name="committable"),
        "committable_entity": pair,
        "entity_committable": pair[["entity", "committable"]],
    }
    sources = RecordSources(network.to_datarecord(), lowered.program)
    data = {k: sources[k] for k in sources if k not in extra} | extra
    return linopy.Model.from_spec(lowered, data)


OVER_COMMITTABLE = {
    "dims": ["snapshot", "committable"],
    "expression": "at(power, by=committable_entity[entity]) "
    "<= at(p_max_pu * p_nom, by=committable_entity[entity]) * status",
}
OVER_ENTITY = {
    "dims": ["snapshot", "entity"],
    "where": "entity_committable",
    "expression": "power <= p_max_pu * power_capacity "
    "* at(status, by=entity_committable[committable])",
}
BARE_STATUS = {
    "dims": ["snapshot", "entity"],
    "where": "entity_committable",
    "expression": "power <= p_max_pu * power_capacity * status",
}


@pytest.mark.parametrize(
    ("committable", "constraint", "error"),
    [
        ("coal", OVER_COMMITTABLE, None),
        ("coal", OVER_ENTITY, None),
        ("coal", BARE_STATUS, DimensionError),
        ("wind", OVER_ENTITY, NotImplementedError),
    ],
)
def test_committable_dimension(
    network: pypsa.Network,
    committable: str,
    constraint: dict,
    error: type[Exception] | None,
) -> None:
    if error is not None:
        with pytest.raises(error):
            committable_build(network, committable, constraint)
        return
    m = committable_build(network, committable, constraint)
    assert m.variables["status"].labels.shape == (1, 6)
    assert int((m.constraints["power_upper_committable"].labels >= 0).sum()) == 6
    m.solve("highs", output_flag=False)
    reference = build_model(network)
    reference.solve("highs", output_flag=False)
    assert m.objective.value == pytest.approx(reference.objective.value, rel=1e-9)
