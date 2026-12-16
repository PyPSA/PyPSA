# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Rough unit tests of the Open Grid Schemas composite library (a prototype).

Each test writes a small hand-built OGS document to `tmp_path` and opens it
with `validate=False`, so the documents only carry the fields under test.
"""

from __future__ import annotations

import json
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest

import pypsa
from pypsa.composite_lib.ogs import OGSchemas, SchemaVersionError, check_schema_version
from pypsa.composite_lib.ogs.reader import SQLiteReader
from pypsa.composite_lib.ogs.units import UnitError

pytestmark = pytest.mark.skipif(
    find_spec("jsonschema") is None, reason="validation needs jsonschema"
)
#: The versioning cases of SiennaSchemas (tests/fixtures/versioning/cases.json at 97b925b).
CASES = Path(__file__).parent / "data" / "ogs" / "versioning_cases.json"

FINANCE = {
    "capital_recovery_period": 1,
    "technology_base_year": 2030,
    "debt_fraction": 0.0,
    "debt_rate": 0.0,
    "return_on_equity": 0.0,
    "tax_rate": 0.0,
    "discount_rate": 0.0,
    "inflation_rate": 0.0,
    "interest_rate": 0.0,
}
LINE = {
    "available": True,
    "r": 0.01,
    "x": 0.1,
    "base_power": 100.0,
    "power_units": "NATURAL_UNITS",
    "rating": 50.0,
    "angle_limits": {"min": -1.0, "max": 1.0},
}

# -- helpers ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def lib() -> OGSchemas:
    return OGSchemas()


def doc(components: dict, **kw) -> dict:
    """Return a SystemDocument with the required top-level keys."""
    d = {
        "schema_version": "0.5.0",
        "components": components,
        "supplemental_attributes": [],
        "supplemental_attribute_associations": [],
        "time_series_associations": [],
        "ext": {},
    }
    d.update(kw)
    return d


def write(tmp_path: Path, d: dict, name: str = "system.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(d))
    return p


def open_doc(lib: OGSchemas, tmp_path: Path, d: dict):
    return lib.open(write(tmp_path, d), validate=False)


def bus(i: int, name: str, **kw) -> dict:
    return {"id": i, "name": name, "available": True, "number": i, **kw}


def area(i: int = 1, name: str = "A") -> dict:
    return {"id": i, "name": name, "base_power": 100.0, "power_units": "NATURAL_UNITS"}


def load(
    i: int,
    bus_id: int,
    p: float,
    units: str = "NATURAL_UNITS",
    base: float = 100.0,
    name: str | None = None,
) -> dict:
    return {
        "id": i,
        "name": name or f"load{i}",
        "available": True,
        "bus": bus_id,
        "active_power": p,
        "reactive_power": 0.0,
        "base_power": base,
        "power_units": units,
        "max_active_power": p,
        "max_reactive_power": 0.0,
    }


def linear(prop: float) -> dict:
    return {
        "curve_type": "INPUT_OUTPUT",
        "function_data": {
            "function_type": "LINEAR",
            "proportional_term": prop,
            "constant_term": 0.0,
        },
    }


def supply(
    i: int,
    region: int,
    name: str = "gas",
    capex: float = 10.0,
    mc: float = 5.0,
    pst: str = "ThermalStandard",
) -> dict:
    return {
        "id": i,
        "name": name,
        "available": True,
        "power_systems_type": pst,
        "region": [region],
        "prime_mover_type": "CC",
        "fuel": ["NATURAL_GAS"],
        "capital_costs": {"capital_cost": linear(capex), "interconnection_cost": 0.0},
        "operation_costs": {
            "cost_type": "THERMAL",
            "fixed": 0.0,
            "start_up": 0.0,
            "shut_down": 0.0,
            "variable_operation_cost": {
                "variable_cost_type": "COST",
                "power_units": "NATURAL_UNITS",
                "value_curve": linear(mc),
            },
        },
        "financial_data": FINANCE,
    }


def thermal(i: int, bus_id: int, name: str, rating: float = 30.0) -> dict:
    return {
        "id": i,
        "name": name,
        "available": True,
        "status": "ONLINE",
        "bus": bus_id,
        "active_power_setpoint": 0.0,
        "reactive_power_setpoint": 0.0,
        "rating": rating,
        "active_power_limits": {"min": 0.0, "max": rating},
        "base_power": rating,
        "power_units": "NATURAL_UNITS",
        "prime_mover_type": "CC",
        "fuel": "NATURAL_GAS",
        "operation_cost": {
            "cost_type": "THERMAL",
            "fixed": 0.0,
            "start_up": 0.0,
            "shut_down": 0.0,
            "variable_operation_cost": {
                "variable_cost_type": "COST",
                "power_units": "NATURAL_UNITS",
                "value_curve": linear(7.0),
            },
        },
    }


def two_bus_line(**line_kw) -> dict:
    return doc(
        {
            "ACBus": [
                bus(2, "b0", base_voltage=220.0),
                bus(3, "b1", base_voltage=220.0),
            ],
            "Arc": [{"id": 4, "from_id": 2, "to_id": 3}],
            "Line": [{"id": 5, "name": "l", "arc": 4, **LINE, **line_kw}],
        }
    )


# -- 1. references ------------------------------------------------------------------


def test_multi_hop_line_arc_bus(lib, tmp_path):
    kw = lib.open(write(tmp_path, two_bus_line()), validate=False).get("Line")
    assert kw["bus0"] == ["b0"]
    assert kw["bus1"] == ["b1"]


def test_dangling_reference(lib, tmp_path):
    d = two_bus_line(arc=99)
    with pytest.raises(ValueError, match=r"Line 5 refers with `arc` to the id 99"):
        open_doc(lib, tmp_path, d).get("Line")


def test_dangling_reference_last_hop_names_component(lib, tmp_path):
    d = two_bus_line()
    d["components"]["Arc"][0]["from_id"] = 99
    with pytest.raises(ValueError, match="99") as e:
        open_doc(lib, tmp_path, d).get("Line")
    assert "Arc 4" in str(e.value)
    assert "from_id" in str(e.value)


def test_wrong_target_type(lib, tmp_path):
    d = two_bus_line(arc=2)  # an ACBus, not an Arc
    with pytest.raises(ValueError, match=r"Line 5 refers with `arc` to a ACBus"):
        open_doc(lib, tmp_path, d).get("Line")


def test_wrong_target_type_last_hop(lib, tmp_path):
    d = doc(
        {
            "Area": [area()],
            "DCBus": [bus(2, "b0"), bus(3, "b1")],
            "Arc": [{"id": 4, "from_id": 1, "to_id": 3}],
            "TModelHVDCLine": [
                {"id": 5, "name": "l", "available": True, "arc": 4, "r": 1.0}
            ],
        }
    )
    with pytest.raises(ValueError, match="from_id"):
        open_doc(lib, tmp_path, d).get("TModelHVDCLine")


def test_wrong_target_type_single_hop_ref(lib, tmp_path):
    d = doc({"ACBus": [bus(2, "b0", area=3), bus(3, "b1")]})
    with pytest.raises(ValueError, match="area"):
        open_doc(lib, tmp_path, d).get("ACBus")


def test_duplicate_ids_portfolio_and_base(lib, tmp_path):
    write(
        tmp_path,
        doc({"Area": [area()], "ACBus": [bus(2, "b0", area=1)]}),
        "system.json",
    )
    pf = doc(
        {"SupplyTechnology": [supply(2, 2)]},
        base_system_file="system.json",
        aggregation="Area",
        requirements_associations=[],
    )
    with pytest.raises(ValueError, match=r"id 2 is used by ACBus and SupplyTechnology"):
        lib.open(write(tmp_path, pf, "portfolio.json"), validate=False)


def test_portfolio_resolves_into_base(lib, tmp_path):
    write(
        tmp_path,
        doc({"Area": [area()], "ACBus": [bus(2, "b0", area=1)]}),
        "system.json",
    )
    pf = doc(
        {"SupplyTechnology": [supply(3, 2)]},
        base_system_file="system.json",
        aggregation="Area",
        requirements_associations=[],
    )
    data = lib.open(write(tmp_path, pf, "portfolio.json"), validate=False)
    assert data.get("SupplyTechnology")["bus"] == ["b0"]
    assert len(data.reader.versions) == 2


# -- 2. units ---------------------------------------------------------------------


def test_component_base_power(lib, tmp_path):
    d = doc(
        {
            "ACBus": [bus(2, "b0")],
            "PowerLoad": [load(3, 2, 0.5, "COMPONENT_BASE", 80.0), load(4, 2, 7.0)],
        }
    )
    assert open_doc(lib, tmp_path, d).get("PowerLoad")["p_set"] == [40.0, 7.0]


def test_per_unit_impedance_on_base_voltage(lib, tmp_path):
    # no parameter_units: its schema default COMPONENT_BASE makes x and r per unit
    kw = open_doc(lib, tmp_path, two_bus_line()).get("Line")
    assert kw["x"][0] == pytest.approx(0.1 * 220.0**2 / 100.0)
    assert kw["r"][0] == pytest.approx(0.01 * 220.0**2 / 100.0)


def test_unit_discriminator_explicit_natural(lib, tmp_path):
    kw = open_doc(lib, tmp_path, two_bus_line(parameter_units="NATURAL_UNITS")).get(
        "Line"
    )
    assert kw["x"] == [0.1]
    assert kw["r"] == [0.01]


def test_unit_discriminator_default_from_schema(lib):
    ann = lib.annotations["Line"]["fields"]
    assert ann["x"]["unit-discriminator"] == "parameter_units"
    assert ann["parameter_units"]["default"] == "COMPONENT_BASE"


def test_per_unit_impedance_needs_base_voltage(lib, tmp_path):
    d = two_bus_line()
    d["components"]["ACBus"][0].pop("base_voltage")
    with pytest.raises(UnitError, match="base voltage"):
        open_doc(lib, tmp_path, d).get("Line")


def test_mt_to_t(lib, tmp_path):
    d = doc(
        {
            "Area": [area()],
            "ACBus": [bus(2, "b0", area=1)],
            "CarbonCaps": [
                {"id": 9, "name": "cap", "available": True, "max_mtons": 2.5}
            ],
        },
        requirements_associations=[{"requirement_id": 9, "entity_id": 1}],
    )
    data = open_doc(lib, tmp_path, d)
    n = pypsa.Network()
    n.add("Bus", "b0", area="A")
    lib.add_groups(n, data)
    assert n.groups.carbon_caps.static.loc["cap", "max_t"] == pytest.approx(2.5e6)
    assert n.groups.area.static.loc["A", "carbon_caps"] == "cap"
    assert lib.units.factor_to("Mt", "t", None) == pytest.approx(1e6)


def test_min_to_h(lib, tmp_path):
    d = doc(
        {
            "ACBus": [bus(2, "b0")],
            "StorageTechnology": [
                {
                    "id": 3,
                    "name": "bat",
                    "available": True,
                    "power_systems_type": "EnergyReservoirStorage",
                    "region": [2],
                    "duration_limits": {"min": 240.0, "max": 480.0},
                    "financial_data": FINANCE,
                    "storage_tech": "LIB",
                    "efficiency": {"in": 0.9, "out": 0.95},
                }
            ],
        }
    )
    kw = open_doc(lib, tmp_path, d).get("StorageTechnology")
    assert kw["max_hours_min"] == [pytest.approx(4.0)]
    assert kw["max_hours_max"] == [pytest.approx(8.0)]
    assert lib.units.factor_to("min", "h", None) == pytest.approx(1 / 60)


def test_units_kind_ambiguity(lib):
    with pytest.raises(UnitError, match="x-quantity"):
        lib.units.kind("pu", None)
    assert lib.units.kind("pu", "Reactance") == "Reactance"
    assert lib.units.kind("MW", None) == "ActivePower"


# -- 3. ext -----------------------------------------------------------------------


def test_ext_declared_key_is_read(lib, tmp_path):
    d = doc(
        {
            "Area": [area()],
            "ACBus": [bus(2, "b0", area=1)],
            "SupplyTechnology": [supply(3, 2)],
        },
        ext={"3": {"pypsa_p_max_pu": 0.8}},
    )
    assert open_doc(lib, tmp_path, d).get("SupplyTechnology")["p_max_pu"] == [0.8]


def test_ext_ignore_list_key_skipped(lib, tmp_path):
    d = doc({"ACBus": [bus(2, "b0")]}, ext={"2": {"psse_name": "B0"}})
    assert open_doc(lib, tmp_path, d).get("ACBus")["name"].tolist() == ["b0"]


def test_ext_ignore_extra_key_via_constructor(tmp_path):
    lib = OGSchemas(ext_ignore=("my_tag",))
    d = doc({"ACBus": [bus(2, "b0")]}, ext={"2": {"my_tag": 1}})
    assert open_doc(lib, tmp_path, d).get("ACBus")["name"].tolist() == ["b0"]


def test_ext_undeclared_key(lib, tmp_path):
    d = doc({"ACBus": [bus(2, "b0")]}, ext={"2": {"foo": 1}})
    with pytest.raises(ValueError, match=r"\['foo'\] of ACBus 2"):
        open_doc(lib, tmp_path, d).get("ACBus")


def test_ext_undeclared_key_on_absorbed_type(lib, tmp_path):
    d = two_bus_line()
    d["ext"] = {"4": {"foo": 1}}
    with pytest.raises(ValueError, match="foo"):
        open_doc(lib, tmp_path, d).report()


def test_ext_key_names_no_component(lib, tmp_path):
    d = doc({"ACBus": [bus(2, "b0")]}, ext={"999": {"psse_name": "X"}})
    with pytest.raises(ValueError, match=r"\['999'\] name no component"):
        open_doc(lib, tmp_path, d)


def test_ext_on_ignored_type_component(lib, tmp_path):
    d = doc(
        {
            "ACBus": [bus(2, "b0")],
            "FixedAdmittance": [{"id": 7, "name": "sh", "available": True, "bus": 2}],
        },
        ext={"7": {"psse_name": "SH"}},
    )
    open_doc(lib, tmp_path, d)


# -- 4. versioning ------------------------------------------------------------------

_cases = json.loads(CASES.read_text())["cases"]


@pytest.mark.parametrize(
    "case", _cases, ids=[f"{c['outcome']}-{i}" for i, c in enumerate(_cases)]
)
def test_versioning_cases(case):
    if case["outcome"] in ("current", "upgradable"):
        assert check_schema_version(case["document"], case["reader"]) == case["outcome"]
    else:
        with pytest.raises(SchemaVersionError) as e:
            check_schema_version(case["document"], case["reader"])
        assert str(e.value) == case["expected_message"]


@pytest.mark.parametrize(
    ("version", "ok"),
    [
        ("0.5.0", True),
        ("0.4.9", False),
        ("0.6.0", False),
        ("0.5.1", False),
        ("0.5.0-rc.1", False),
        ("v0.5.0", False),
        (None, False),
    ],
)
def test_versioning_through_open(lib, tmp_path, version, ok):
    d = doc({"ACBus": [bus(2, "b0")]})
    if version is None:
        d.pop("schema_version")
    else:
        d["schema_version"] = version
    p = write(tmp_path, d)
    if ok:
        assert lib.open(p, validate=False).reader.versions[str(p)] == (
            version,
            "current",
        )
    else:
        with pytest.raises(SchemaVersionError):
            lib.open(p, validate=False)


def test_non_object_document(lib, tmp_path):
    p = tmp_path / "x.json"
    p.write_text("[]")
    with pytest.raises(TypeError):
        lib.open(p, validate=False)


# -- 5. unknown and ignored types -------------------------------------------------


def test_unknown_type(lib, tmp_path):
    d = doc({"ACBus": [bus(2, "b0")], "NotAType": [{"id": 3, "name": "x"}]})
    with pytest.raises(ValueError, match=r"NotAType"):
        open_doc(lib, tmp_path, d)


def test_ogs_type_without_entry(lib, tmp_path):
    assert "HydroDispatch" in lib.annotations
    assert "HydroDispatch" not in lib.entries
    assert "HydroDispatch" not in lib.ignored
    d = doc({"ACBus": [bus(2, "b0")], "HydroDispatch": [{"id": 3, "name": "h"}]})
    with pytest.raises(ValueError, match=r"neither translates nor ignores"):
        open_doc(lib, tmp_path, d)


def test_ignored_type_skipped_and_reported(lib, tmp_path):
    assert "AVRFixed" in lib.ignored
    d = doc(
        {
            "ACBus": [bus(2, "b0")],
            "AVRFixed": [{"id": 3, "name": "avr"}, {"id": 4, "name": "a2"}],
        }
    )
    data = open_doc(lib, tmp_path, d)
    assert "AVRFixed" not in data.rows
    rep = data.report()
    row = rep[(rep.type == "AVRFixed") & (rep.status == "component skipped")]
    assert len(row) == 1
    assert row.rows.iloc[0] == 2
    assert "dynamic" in row.note.iloc[0]


# -- 6. report statuses -------------------------------------------------------------


def test_report_statuses(lib, tmp_path):
    d = doc(
        {
            "Area": [area()],
            "ACBus": [bus(2, "b0", area=1, base_voltage=110.0)],
            "ThermalStandard": [thermal(5, 2, "old")],
            "SupplyTechnology": [supply(4, 2)],
        },
        supplemental_attributes=[{"id": 20, "existing_devices": ["old"]}],
        supplemental_attribute_associations=[
            {
                "component_id": 4,
                "component_type": "SupplyTechnology",
                "attribute_id": 20,
                "attribute_type": "ExistingDevices",
            }
        ],
    )
    data = open_doc(lib, tmp_path, d)
    rep = data.report()
    assert set(rep.status) >= {
        "derived",
        "default applied",
        "component skipped",
        "not mapped",
    }

    def status(t, f):
        return set(rep[(rep.type == t) & (rep.field == f)].status)

    assert "derived" in status("ACBus", "base_voltage")
    assert "not mapped" in status("ACBus", "number")
    assert "default applied" in status("ACBus", "load_zone")  # fallback ""
    assert "default applied" in status(
        "SupplyTechnology", "min_generation_fraction"
    )  # schema default
    skipped = rep[(rep.type == "ThermalStandard") & (rep.status == "component skipped")]
    assert len(skipped) == 1
    assert "ExistingDevices" in skipped.note.iloc[0]
    # the absorbed device shares its technology's name and lends its rating as p_nom
    assert data.names[5] == data.names[4] == "gas"
    kw = data.get("SupplyTechnology")
    assert kw["p_nom"] == [30.0]
    assert kw["marginal_cost"] == [7.0]


def test_existing_device_missing(lib, tmp_path):
    d = doc(
        {
            "Area": [area()],
            "ACBus": [bus(2, "b0", area=1)],
            "SupplyTechnology": [supply(4, 2)],
        },
        supplemental_attributes=[{"id": 20, "existing_devices": ["ghost"]}],
        supplemental_attribute_associations=[
            {"component_id": 4, "attribute_id": 20, "attribute_type": "ExistingDevices"}
        ],
    )
    with pytest.raises(ValueError, match="ghost"):
        open_doc(lib, tmp_path, d)


# -- 7. SQLite stub -------------------------------------------------------------------


def test_sqlite_round_trip(lib, tmp_path):
    d = doc(
        {
            "ACBus": [bus(2, "b0"), bus(3, "b1")],
            "PowerLoad": [load(4, 3, 7.0)],
            "AVRFixed": [{"id": 5, "name": "avr"}],
        },
        ext={"2": {"psse_name": "B"}},
    )
    path = tmp_path / "doc.db"
    SQLiteReader.write(path, d)
    from_db = lib.open(path, validate=False)
    from_json = open_doc(lib, tmp_path, d)
    assert type(from_db.reader).__name__ == "SQLiteReader"
    assert from_db.reader.versions[str(path)] == ("0.5.0", "current")
    assert from_db.names == from_json.names
    assert from_db.get("PowerLoad") == {
        **from_json.get("PowerLoad"),
        "name": from_db.get("PowerLoad")["name"],
    }
    assert from_db.get("PowerLoad")["name"].tolist() == ["load4"]
    assert from_db.ignored_types == ["AVRFixed"]


def test_sqlite_checks_version(lib, tmp_path):
    path = tmp_path / "old.db"
    SQLiteReader.write(path, doc({"ACBus": [bus(2, "b0")]}, schema_version="0.4.0"))
    with pytest.raises(SchemaVersionError):
        lib.open(path, validate=False)


# -- 8. naming ----------------------------------------------------------------------


def test_name_snake_case(lib):
    assert lib.name("TwoTerminalGenericHVDCLine") == "two_terminal_generic_hvdc_line"
    assert lib.name("ACBus") == "ac_bus"
    assert lib.name("Line") == "line"
    assert lib["Line"]["name"] == "line"
    with pytest.raises(KeyError):
        lib["Arc"]


def test_name_collision_across_types(lib, tmp_path):
    d = doc(
        {
            "ACBus": [bus(1, "x")],
            "DCBus": [bus(2, "x")],
            "PowerLoad": [load(3, 1, 1.0, name="x")],
            "ElectrolyserWithTank": [
                {"id": 6, "name": "x", "available": True, "bus": 1, "rating": 5.0}
            ],
        }
    )
    names = open_doc(lib, tmp_path, d).names
    assert names[1] == "x"  # buses have their own namespace
    assert names[2] == "x-DCBus"
    assert names[3] == "x"
    assert names[6] == "x-ElectrolyserWithTank"


def test_buses_are_plain_components_named_like_their_load(lib, tmp_path):
    d = doc(
        {
            "ACBus": [bus(1, "x")],
            "PowerLoad": [load(3, 1, 1.0, name="x")],
            "ElectrolyserWithTank": [
                {"id": 6, "name": "x", "available": True, "bus": 1, "rating": 5.0}
            ],
        }
    )
    n = lib.build(write(tmp_path, d), validate=False)
    assert (
        "composite" not in n.c.buses.static
        or n.c.buses.static.at["x", "composite"] == ""
    )
    assert n.c.buses.static.at["x", "ogs_id"] == 1
    assert n.c.loads.static.at["x", "composite"] == "x"
    assert n.c.links.static.at["x-ElectrolyserWithTank", "composite"] == (
        "x-ElectrolyserWithTank"
    )


@pytest.mark.parametrize(
    "component",
    [
        {"components": {"Bus": {"a": {"name": "$name"}, "b": {"name": "$name"}}}},
        {"components": {"Bus": {"a": {"v_nom": 1.0}}}},
        {
            "components": {"Bus": {"a": {"name": "$name"}}},
            "math": {"constraints": {}},
        },
    ],
)
def test_a_component_entry_has_one_member_named_like_its_instance(component):
    from pypsa.composite_lib.ogs.entries import Entry  # noqa: PLC0415

    with pytest.raises(ValueError, match="one member named"):
        Entry(type="X", target="component", component=component)


# -- 9. stand-in ElectrolyserWithTank -------------------------------------------------


def test_electrolyser_with_tank(lib, tmp_path):
    d = doc(
        {
            "ACBus": [bus(2, "b0")],
            "ElectrolyserWithTank": [
                {
                    "id": 6,
                    "name": "ely",
                    "available": True,
                    "bus": 2,
                    "rating": 5.0,
                    "tank_capacity": 20.0,
                    "hydrogen_demand": 1.0,
                }
            ],
        }
    )
    n = lib.build(write(tmp_path, d), validate=False)
    link = n.c.links.static.loc["ely"]
    assert (link.bus0, link.p_nom, link.efficiency) == ("b0", 5.0, 0.7)
    h2 = link.bus1
    assert n.c.buses.static.at[h2, "carrier"] == "H2"
    store = n.c.stores.static.query("bus == @h2")
    demand = n.c.loads.static.query("bus == @h2")
    assert store.e_nom.tolist() == [20.0]
    assert demand.p_set.tolist() == [1.0]
    for c, member in (
        ("Link", "electrolyser"),
        ("Bus", "h2"),
        ("Store", "tank"),
        ("Load", "demand"),
    ):
        static = n.c[c].static
        row = static[static.get("composite", pd.Series(dtype=object)) == "ely"]
        assert len(row) == 1, c
        assert row.composite_type.iloc[0] == "electrolyser_with_tank"
        assert row.composite_member.iloc[0] == member


def test_build_minimal(lib, tmp_path):
    n = lib.build(write(tmp_path, two_bus_line()), validate=False)
    assert n.c.lines.static.loc["l", "bus0"] == "b0"


# -- 10. MinimumCapacityRequirements --------------------------------------------------


def test_minimum_capacity_requirement_binds(lib, tmp_path):
    d = doc(
        {
            "Area": [area()],
            "ACBus": [bus(2, "b0", area=1)],
            "PowerLoad": [load(3, 2, 10.0)],
            "SupplyTechnology": [supply(4, 2, capex=10.0, mc=5.0)],
            "MinimumCapacityRequirements": [
                {"id": 5, "name": "floor", "available": True, "min_capacity_mw": 50.0}
            ],
        },
        requirements_associations=[{"requirement_id": 5, "entity_id": 1}],
    )
    n = lib.build(write(tmp_path, d), validate=False)
    status, _ = n.optimize(solver_name="highs")
    assert status == "ok"
    assert n.c.generators.static.at["gas", "p_nom_opt"] >= 50.0 - 1e-6
