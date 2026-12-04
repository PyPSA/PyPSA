# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import tempfile
from collections.abc import Iterator

import pandas as pd
import pyarrow as pa
import pytest
import yaml
from datarecord import WorkingRecord, Workspace
from linopy.spec import SpecDataError
from mathspec.errors import LanguageError

import pypsa
from pypsa.optimization.flat import SPEC, build_model, contract, sources


def three_bus() -> pypsa.Network:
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


def model_energy() -> pypsa.Network:
    n = pypsa.examples.model_energy()
    n.remove("StorageUnit", n.c.storage_units.static.index)
    n.c.generators.static.loc[["wind", "solar"], "marginal_cost"] = [0.01, 0.02]
    n.c.links.static.loc[["electrolysis", "turbine"], "marginal_cost"] = [0.001, 0.002]
    return n


@pytest.fixture
def record() -> Iterator[WorkingRecord]:
    with tempfile.TemporaryDirectory() as root:
        written = Workspace.process().write(three_bus().to_datarecord(), f"{root}/r")
        yield WorkingRecord(written)


def patched(**changes: dict) -> dict:
    spec = yaml.safe_load(SPEC.read_text())
    for section, entries in changes.items():
        spec.setdefault(section, {}).update(entries)
    return spec


def given(**entries: dict) -> dict:
    return {"parameters": {**patched()["given"]["parameters"], **entries}}


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (patched(given=given(p_nom_set={"dims": ["entity"]})), "'p_nom_set'"),
        (
            patched(given=given(p_max_pu={"dims": ["snapshot", "entity"]})),
            "'p_max_pu'",
        ),
        (
            patched(
                given=given(p_nom={"dims": ["scenario", "entity"], "dtype": "int"})
            ),
            "'p_nom'",
        ),
        (
            patched(dimensions={"snapshot": {"dtype": "str", "ordered": True}}),
            "dimension 'snapshot'",
        ),
    ],
    ids=[
        "p_nom_set-without-scenario",
        "p_max_pu-without-scenario",
        "dtype",
        "snapshot-str",
    ],
)
def test_contract_refuses_a_spec_drifting_from_the_record(
    record: WorkingRecord, spec: dict, match: str
) -> None:
    with pytest.raises(LanguageError, match=match):
        contract(record.schema, spec)


def test_a_name_the_record_lacks_stays_given(record: WorkingRecord) -> None:
    spec = patched(given=given(p_nom_typo={"dims": ["scenario", "entity"]}))
    merged = contract(record.schema, spec)
    assert set(merged.program.given.parameters) == {"p_nom_typo"}
    with pytest.raises(SpecDataError, match="given"):
        build_model(record, spec)


def test_sources_are_arrow_tables_built_without_pandas(
    record: WorkingRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    merged = contract(record.schema)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("pandas between the record and linopy")

    with monkeypatch.context() as m:
        for cls in (pd.DataFrame, pd.Series):
            m.setattr(cls, "__init__", refuse)
        m.setattr(pd.Index, "__new__", refuse)
        read = sources(record, merged)
    program = merged.program
    assert set(read) == {*program.parameters, *program.relations, *program.dimensions}
    assert all(type(t) is pa.Table for t in read.values())
    assert read["connection"].column_names == ["entity", "port"]


def test_spec_keys_are_linopy_names(record: WorkingRecord) -> None:
    m = build_model(record)
    assert set(m.variables) == {"power", "power_capacity", "energy_capacity", "energy"}
    assert {"power_upper", "power_lower", "nodal_balance"} <= set(m.constraints)


@pytest.mark.parametrize("network", [three_bus, model_energy])
def test_matches_optimize(network) -> None:
    n = network()
    m = build_model(n)
    m.solve("highs", output_flag=False)
    n.optimize(solver_name="highs", solver_options={"output_flag": False})
    c = n.components
    dispatch = [c[ct].dynamic.p for ct in ("Generator", "Load", "Store")]
    expected = pd.concat([*dispatch, c["Link"].dynamic.p0], axis=1).T
    power = (
        m.solution["power"]
        .sel(scenario="base")
        .transpose("entity", "snapshot")
        .to_pandas()
    )
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    pd.testing.assert_frame_equal(
        power.loc[expected.index].set_axis(expected.columns, axis=1),
        expected,
        check_names=False,
        check_freq=False,
        rtol=1e-6,
        atol=1e-6,
    )
