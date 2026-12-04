# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
import xarray as xr
import yaml
from datarecord import WorkingRecord, Workspace
from linopy.spec import SpecDataError
from mathspec.errors import LanguageError

import pypsa
from pypsa.optimization.flat import (
    SPEC,
    build_model,
    contract,
    open_network,
    set_results,
    sources,
)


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


def committable(n: pypsa.Network, *names: str) -> pypsa.Network:
    n.c.generators.static.loc[list(names), "committable"] = True
    return n


@pytest.fixture
def record(tmp_path: Path) -> WorkingRecord:
    return open_network(three_bus(), str(tmp_path / "r"))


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
    assert set(m.variables) == {
        "power",
        "power_capacity",
        "energy_capacity",
        "energy",
        "status",
    }
    assert {"power_upper", "power_lower", "nodal_balance"} <= set(m.constraints)


def optimized(n: pypsa.Network, tmp_path: Path, spec: Any = SPEC) -> tuple:
    record = open_network(n, str(tmp_path / "r"), spec)
    m = build_model(record, spec)
    m.solve("highs", output_flag=False)
    n.optimize(solver_name="highs", solver_options={"output_flag": False})
    return record, m


def assert_power_matches(n: pypsa.Network, m: Any) -> None:
    c = n.components
    dispatch = [c[ct].dynamic.p for ct in ("Generator", "Load", "Store")]
    expected = pd.concat([*dispatch, c["Link"].dynamic.p0], axis=1).T
    power = m.solution["power"].sel(scenario="base").transpose("entity", "snapshot")
    pd.testing.assert_frame_equal(
        power.to_pandas().loc[expected.index].set_axis(expected.columns, axis=1),
        expected,
        check_names=False,
        check_freq=False,
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("network", [three_bus, model_energy])
def test_matches_optimize(network: Any, tmp_path: Path) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert_power_matches(n, m)


def test_committable_matches_optimize(tmp_path: Path) -> None:
    n = committable(three_bus(), "peaker")
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert_power_matches(n, m)
    status = m.solution["status"].sel(scenario="base", committable="peaker")
    expected = n.c.generators.dynamic.status["peaker"].to_numpy()
    assert status.to_numpy() == pytest.approx(expected)


def test_committable_and_extendable_is_refused(tmp_path: Path) -> None:
    record = open_network(committable(three_bus(), "wind"), str(tmp_path / "r"))
    with pytest.raises(NotImplementedError, match="big-M"):
        build_model(record)


def member_form() -> dict:
    spec = patched(dimensions={"committable": {"over": ["entity"]}})
    for name in ("committable_entity", "entity_committable"):
        del spec["relations"][name]
    spec["conditions"]["bounded"]["condition"] = (
        "power_rated AND sum(at(p_nom, by=committable[entity]) * 0 + 1, "
        "over=committable, by=committable[entity]) == 0"
    )
    for name in ("power_upper_committable", "power_lower_committable"):
        written = spec["constraints"][name]["expression"]
        spec["constraints"][name]["expression"] = written.replace(
            "committable_entity[entity]", "committable[entity]"
        )
    return spec


def test_member_form_matches_relation_form(tmp_path: Path) -> None:
    n = committable(three_bus(), "peaker")
    record, m = optimized(n, tmp_path, member_form())
    assert record.schema.over("committable") == {"entity": "entity"}
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)


def stored(record: Any, name: str) -> dict[tuple, float]:
    dims = record.schema.dimensions_of(name)
    rows = record.attributes[name].project(*dims, "value").fetchall()
    return {tuple(r[:-1]): r[-1] for r in rows}


def solved(record: Any, name: str, values: xr.DataArray) -> dict[tuple, float]:
    dims = record.schema.dimensions_of(name)
    frame = values.to_dataframe("value").reset_index().dropna()
    keys = zip(
        *(
            frame[d].map(
                lambda v: v.to_pydatetime() if hasattr(v, "to_pydatetime") else v
            )
            for d in dims
        ),
        strict=True,
    )
    return dict(zip(keys, frame["value"], strict=True))


@pytest.mark.parametrize("names", [(), ("peaker",)], ids=["lp", "milp"])
def test_results_read_back(tmp_path: Path, names: tuple[str, ...]) -> None:
    n = committable(three_bus(), *names)
    record, m = optimized(n, tmp_path)
    set_results(record, m)
    reopened = Workspace.process().write(record, str(tmp_path / "results"))
    results = {k: v.solution for k, v in m.variables.items() if v.size}
    assert ("status" in results) == bool(names)
    if not names:
        results["nodal_balance"] = m.constraints["nodal_balance"].dual
    for name, values in results.items():
        expected = solved(record, name, values)
        assert expected, f"{name} has a solution"
        assert stored(record, name) == expected, f"{name} read back from the record"
        assert stored(reopened, name) == expected, f"{name} read back after a write"
