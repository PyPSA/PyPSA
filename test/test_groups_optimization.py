# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""User groups in the optimisation: dimensions, parameters, relations and duals."""

import numpy as np
import pandas as pd
import pytest
from test_groups_io import FILES, _saved

import pypsa
from pypsa.optimization.spec.sources import _SOURCES

CCL = """
constraints:
  ccl_min:
    description: the new generator capacity of a country and carrier is at least its minimum
    dims: [scenario, ccl]
    expression: sum(Generator_p_nom_ext, over=Generator, by=Generator_ccl[ccl]) >= ccl_min
  ccl_max:
    description: the new generator capacity of a country and carrier is at most its maximum
    dims: [scenario, ccl]
    expression: sum(Generator_p_nom_ext, over=Generator, by=Generator_ccl[ccl]) <= ccl_max
"""
LIMITS = {
    "country": ["DE", "DE", "FR"],
    "carrier": ["solar", "onwind", "solar"],
    "min": [np.nan, 400.0, 0.0],
    "max": [100.0, np.nan, 50.0],
}
SOLAR_LAND_USE = """
parameters:
  Generator_solar_land_use:
    description: >-
      the land one unit of capacity takes, relative to fixed-tilt solar. No
      value for a generator outside the solar potential
    dims: [Generator]
    missing: absent
"""
SOLAR_POTENTIAL = (
    SOLAR_LAND_USE
    + """
constraints:
  solar_land_area:
    description: the new solar capacity at a bus, weighted by its land use, fits on the land left
    dims: [scenario, solar_land]
    expression: >-
      sum(Generator_solar_land_use * Generator_p_nom_ext, over=Generator, by=Generator_solar_land[solar_land])
      <= solar_land_area
"""
)
SOLAR_POTENTIAL_BY_BUS = (
    SOLAR_LAND_USE
    + """
  Generator_solar_potential:
    description: whether the generator's `p_nom_max` is the solar potential of its bus
    dims: [Generator]
    dtype: bool
    missing: false
expressions:
  Generator_solar_area:
    dims: [scenario, Generator]
    cases:
      potential:
        when: Generator_solar_potential
        expression: Generator_p_nom_max
    otherwise: -Generator_solar_land_use * Generator_p_nom
  Bus_solar_area:
    dims: [scenario, bus]
    cases:
      left:
        when: sum(Generator_solar_area, over=Generator, by=Generator_bus[bus]) > 0
        expression: sum(Generator_solar_area, over=Generator, by=Generator_bus[bus])
    otherwise: 0
constraints:
  Bus_solar_potential:
    dims: [scenario, bus]
    where: sum(Generator_solar_land_use, over=Generator, by=Generator_bus[bus]) > 0
    expression: >-
      sum(Generator_solar_land_use * Generator_p_nom_ext, over=Generator, by=Generator_bus[bus])
      <= Bus_solar_area
"""
)
COUNTRY_CAP = """
constraints:
  country_cap:
    dims: [scenario, country]
    expression: sum(Generator_p_nom_ext, over=Generator, by=Generator_country[country]) <= country_cap
"""
COUNTRY_P_MAX = """
constraints:
  country_p_max:
    dims: [scenario, snapshot, country]
    expression: sum(Generator_p, over=Generator, by=Generator_country[country]) <= country_p_max
"""
COUNTRY = {
    "dimensions": {"country": {"description": "countries"}},
    "relations": {
        "Generator_country": {
            "key": "Generator",
            "values": "country",
            "missing": "absent",
        }
    },
}


@pytest.fixture
def n():
    n = pypsa.Network()
    n.set_snapshots(range(4))
    n.add("Carrier", ["solar", "solar-hsat", "onwind", "gas"])
    n.add("Bus", ["DE0", "DE1", "FR0"], country=["DE", "DE", "FR"])
    n.add("Line", "DE0-DE1", bus0="DE0", bus1="DE1", x=0.1, s_nom=20)
    n.add("Line", "DE1-FR0", bus0="DE1", bus1="FR0", x=0.1, s_nom=20)
    loads = n.buses.index + " load"
    demand = [[80, 60, 50], [90, 70, 60], [100, 80, 70], [70, 50, 40]]
    p_set = pd.DataFrame(demand, index=n.snapshots, columns=loads)
    n.add("Load", loads, bus=n.buses.index, p_set=p_set)
    availability = {
        "solar": [0, 0.5, 0.9, 0.2],
        "solar-hsat": [0, 0.6, 1.0, 0.3],
        "onwind": [0.6, 0.2, 0.4, 0.8],
    }
    cost = {"solar": 30, "solar-hsat": 45, "onwind": 70}
    for carrier, pu in availability.items():
        names = n.buses.index + " " + carrier
        n.add(
            "Generator",
            names,
            bus=n.buses.index,
            carrier=carrier,
            p_nom_extendable=True,
            capital_cost=cost[carrier] * np.array([1.0, 1.1, 1.2]),
            p_max_pu=pd.DataFrame(dict.fromkeys(names, pu), index=n.snapshots),
        )
    gas = n.buses.index + " gas"
    n.add(
        "Generator",
        gas,
        bus=n.buses.index,
        carrier="gas",
        p_nom=500,
        marginal_cost=[100, 110, 120],
    )
    n.groups.add("country", ["DE", "FR"])
    return n


def _ccl_by_hand(n, limits):
    """Add the limits per country and carrier as linopy constraints, as PyPSA-Eur did."""
    gens = n.generators
    group = gens.bus.map(n.buses.country) + " " + gens.carrier
    limits = limits.set_index(limits.country + " " + limits.carrier)

    def ccl(n, sns):
        p_nom = n.model.variables["Generator-p_nom"]
        grouper = group[p_nom.indexes["name"]].rename("ccl").rename_axis("name")
        total = p_nom.groupby(grouper.to_xarray()).sum()
        for bound, sign in [("min", ">="), ("max", "<=")]:
            rhs = limits[bound].dropna().rename_axis("ccl").to_xarray()
            lhs = total.sel(ccl=rhs.indexes["ccl"])
            n.model.add_constraints(lhs, sign, rhs, name=f"ccl_{bound}")

    return ccl


def test_ccl_of_pypsa_eur(n):
    limits = pd.DataFrame(LIMITS)
    reference = n.copy()
    reference.optimize(extra_functionality=_ccl_by_hand(reference, limits))
    n.groups.add("ccl", keys=["country", "carrier"], **LIMITS)
    n.optimize(overrides=[CCL])

    assert n.global_constraints.empty
    assert n.objective == pytest.approx(reference.objective)
    rows = (limits.country + " " + limits.carrier).set_axis(n.groups.ccl.names)
    for bound in ("min", "max"):
        dual = reference.model.constraints[f"ccl_{bound}"].dual.to_pandas()
        expected = rows.map(dual).rename(f"mu_{bound}")
        result = n.groups.ccl.static[f"mu_{bound}"]
        pd.testing.assert_series_equal(result, expected, check_names=False)
        assert result.abs().max() > 1


def _solar_data(n):
    gens = n.generators
    solar = gens.carrier.eq("solar")
    hsat = gens.carrier.eq("solar-hsat")
    n.generators.loc[solar, "p_nom_max"] = 60.0
    n.generators.loc[hsat, "p_nom"] = [0.0, 10.0, 50.0]
    n.generators["solar_land_use"] = np.where(solar, 1.0, np.where(hsat, 1.5, np.nan))
    return solar, hsat


def test_solar_potential_of_pypsa_eur(n):
    solar, hsat = _solar_data(n)
    reference = n.copy()
    reference.generators["solar_potential"] = solar
    reference.optimize(overrides=[SOLAR_POTENTIAL_BY_BUS])

    gens = n.generators
    taken = gens.solar_land_use * gens.p_nom
    area = gens.p_nom_max.where(solar, -taken)[solar | hsat].groupby(gens.bus).sum()
    area = area.clip(lower=0)
    n.groups.add("solar_land", keys=["bus"], bus=area.index, area=area.to_numpy())
    n.optimize(overrides=[SOLAR_POTENTIAL])

    assert n.global_constraints.empty
    assert n.objective == pytest.approx(reference.objective)
    dual = reference.model.constraints["Bus_solar_potential"].dual
    expected = dual.squeeze("scenario", drop=True).to_pandas()
    land = n.groups.solar_land.static
    result = land.set_index("bus").mu_area
    pd.testing.assert_series_equal(result, expected[result.index], check_names=False)
    assert result.abs().max() > 1


def test_duals_follow_scenarios(n):
    n.groups.country.static["cap"] = [150.0, 80.0]
    n.set_scenarios({"low": 0.5, "high": 0.5})
    n.groups.country.static.loc[("high", "FR"), "cap"] = 40.0
    n.optimize(overrides=[COUNTRY_CAP])

    dual = n.groups.country.static.mu_cap
    assert dual.index.names == ["scenario", "name"]
    assert dual["high", "FR"] < -1
    assert dual["low", "FR"] == 0
    french = n.generators.p_nom_opt.xs("low").filter(like="FR0")
    assert french.sum() == pytest.approx(40.0 + 500.0)


@pytest.mark.parametrize(
    ("rows", "cap"),
    [([], []), (["FR"], [50.0]), (["DE", "FR", "PL"], [50.0, 60.0, 0.0])],
    ids=["empty", "single-row", "row-without-members"],
)
def test_group_sizes(n, rows, cap):
    country = n.generators.bus.map(n.buses.country)
    n.groups.remove("country")
    n.buses["country"] = n.buses.country.where(n.buses.country.isin(rows), "")
    n.groups.add("country", rows, cap=cap)
    n.optimize(overrides=[COUNTRY_CAP])

    assert n.model.status == "ok"
    assert ("country_cap" in n.model.constraints) == bool(rows)
    assert ("mu_cap" in n.groups.country.static) == bool(rows)
    extendable = n.generators.p_nom_extendable
    built = n.generators.p_nom_opt[extendable].groupby(country).sum()
    assert (built.reindex(rows, fill_value=0.0) <= np.array(cap) + 1e-6).all()


@pytest.mark.parametrize("scenarios", [False, True])
def test_dynamic_column_and_dual(n, scenarios):
    limit = pd.DataFrame({"DE": [150.0, 1e3, 1e3, 1e3], "FR": 1e3}, index=n.snapshots)
    n.groups.country.add("ES")
    n.groups.country.dynamic["p_max"] = limit
    if scenarios:
        n.set_scenarios({"low": 0.5, "high": 0.5})
    n.optimize(overrides=[COUNTRY_P_MAX])

    dispatch = n.generators_t.p.loc[0]
    german = dispatch[dispatch.index.get_level_values("name").str.startswith("DE")]
    assert german.sum() == pytest.approx(150.0 * (1 + scenarios))
    dual = n.groups.country.dynamic["mu_p_max"]
    rows = dual.columns.get_level_values("name")
    assert list(rows.unique()) == ["DE", "FR", "ES"]
    assert dual.columns.nlevels == 1 + scenarios
    assert (dual.loc[0, rows == "DE"] < -1).all()
    assert dual.sum().sum() == pytest.approx(dual.loc[0, rows == "DE"].sum())


@pytest.mark.parametrize("form", FILES)
def test_duals_round_trip(n, form, tmp_path):
    n.groups.country.static["cap"] = [150.0, 80.0]
    n.groups.country.dynamic["p_max"] = pd.DataFrame(
        {"DE": [150.0, 1e3, 1e3, 1e3], "FR": 1e3}, index=n.snapshots
    )
    n.optimize(overrides=[COUNTRY_CAP, COUNTRY_P_MAX])
    country = n.groups.country
    assert country.static.mu_cap.abs().max() > 1

    loaded = pypsa.Network(_saved(n, form, tmp_path)).groups.country
    frames = [
        (loaded.static, country.static),
        (loaded.dynamic["mu_p_max"], country.dynamic["mu_p_max"]),
    ]
    for result, expected in frames:
        pd.testing.assert_frame_equal(
            result,
            expected,
            check_freq=False,
            check_column_type=False,
            check_dtype=form != "excel",
        )


@pytest.mark.parametrize(
    ("table", "relations"),
    [
        ("Generator", {"Generator_country": "country", "Generator_ccl": "ccl"}),
        ("Bus", {"Bus_country": "country", "Bus_ccl": "ccl"}),
        ("ccl", {"ccl_country": "country", "ccl_carrier": "carrier"}),
        ("country", {}),
        ("Line", {}),
        ("Carrier", {}),
    ],
)
def test_relations(n, table, relations):
    n.groups.add("ccl", keys=["country", "carrier"], **LIMITS)
    spec = n.optimize.spec()
    found = {
        k: r.pairs[-1][1]
        for k, r in spec.relations.items()
        if k.startswith(f"{table}_")
        and k not in pypsa.optimization.spec.spec().relations
    }
    assert found == relations
    assert {"country", "ccl"} <= spec.dimensions.keys()
    assert set(spec.parameters["ccl_max"].dims) == {"scenario", "ccl"}


def test_spec_follows_the_groups(n):
    assert "country_cap" not in n.optimize.spec().parameters
    n.groups.country.static["cap"] = [150.0, 80.0]
    assert "country_cap" in n.optimize.spec().parameters
    n.groups.remove("country")
    assert "country" not in n.optimize.spec().dimensions


@pytest.mark.parametrize("direct", [False, True])
def test_a_direct_column_wins_over_a_chain(n, direct):
    n.groups.country.static["cap"] = [1e4, 0.0]
    if direct:
        n.generators["country"] = "DE"
    n.optimize(overrides=[COUNTRY_CAP])
    french = n.generators.p_nom_opt.filter(like="FR0").sum() - 500.0
    assert (french > 1) == direct


def test_an_unknown_label_fails(n):
    n.buses.loc["FR0", "country"] = "ES"
    with pytest.raises(ValueError, match=r"'Bus_country' maps \['FR0'\] to \['ES'\]"):
        n.optimize.create_model()


def test_a_generated_entry_must_be_new(n):
    n.groups.add("operational", "all", limit=1.0)
    with pytest.raises(
        ValueError, match=r"generate the entries \['operational_limit'\]"
    ):
        n.optimize.create_model()


def test_a_registered_source_wins(n, monkeypatch):
    rows = ["DE", "FR", "ES"]
    monkeypatch.setitem(_SOURCES, "country", lambda s, name: pd.Index(rows))
    n.groups.country.static["cap"] = [150.0, 80.0]
    m = n.optimize.create_model(overrides=[COUNTRY_CAP])
    assert list(m.constraints["country_cap"].indexes["country"]) == rows


def _declare(n, override, stored):
    if stored:
        n.optimize.overrides.register(override, name="country")
    else:
        n.optimize.create_model(overrides=[override])


@pytest.mark.parametrize("order", ["per-call", "stored-after", "stored-before"])
def test_an_override_may_declare_what_a_group_generates(n, order):
    if order == "stored-before":
        n.groups.remove("country")
        n.generators["country"] = n.generators.bus.map(n.buses.country)
    if order != "per-call":
        n.optimize.overrides.register(COUNTRY, name="country")
    if order == "stored-before":
        n.groups.add("country", ["DE", "FR"])
    spec = n.optimize.spec(overrides=[COUNTRY] if order == "per-call" else [])
    assert spec.dimensions["country"].description == "countries"
    assert spec.relations["Generator_country"].missing == "absent"
    n.optimize.create_model(overrides=[COUNTRY] if order == "per-call" else [])


@pytest.mark.parametrize("stored", [False, True], ids=["per-call", "stored"])
@pytest.mark.parametrize(
    "entry",
    [
        {"dimensions": {"country": {"dtype": "int"}}},
        {"relations": {"Generator_country": {"key": "Generator", "values": "country"}}},
        {"relations": {"Generator_country": None}},
    ],
    ids=["dimension", "relation", "removal"],
)
def test_an_override_must_declare_a_generated_entry_as_the_group_does(n, stored, entry):
    with pytest.raises(ValueError, match="differently from the groups of the network"):
        _declare(n, entry, stored)
    assert not n.optimize.overrides


def test_a_stored_override_fails_once_a_group_generates_its_entry_differently(n):
    n.groups.remove("country")
    n.optimize.overrides.register(
        {
            "dimensions": {"country": {"dtype": "int"}},
            "relations": {
                "Generator_country": {"key": "Generator", "values": "country"}
            },
        },
        name="country",
    )
    n.groups.add("country", ["DE", "FR"])
    with pytest.raises(ValueError, match="stored override 'country' declares"):
        n.optimize.create_model()


PAIR = {"name": "pair", "components": {"Generator": {"up": {}, "down": {}}}}


@pytest.mark.parametrize("group", ["pair", "pair_limit", "composite_type"])
def test_a_group_name_is_no_composite_name(group):
    n = pypsa.Network()
    n.composites.register(PAIR)
    with pytest.raises(ValueError, match="composite"):
        n.groups.add(group)
    assert group not in n.groups


@pytest.mark.parametrize("group", ["pair", "pair_limit"])
def test_a_composite_name_is_no_group_name(group):
    n = pypsa.Network()
    n.groups.add(group)
    with pytest.raises(
        ValueError, match=f"group '{group}' and the composite type 'pair'"
    ):
        n.composites.register(PAIR)
    assert not n.composites


def test_merge_checks_group_names_against_composite_names():
    n, other = pypsa.Network(), pypsa.Network()
    n.composites.register(PAIR)
    other.groups.add("pair")
    with pytest.raises(ValueError, match="group 'pair' and the composite type 'pair'"):
        n.merge(other)


def test_no_group_takes_a_dimension_of_the_formulation():
    n = pypsa.Network()
    for name in pypsa.optimization.spec.spec().dimensions:
        with pytest.raises(ValueError, match="Group name"):
            n.groups.add(name)


CAPS = """
constraints:
  Generator_cap:
    dims: [Generator]
    expression: Generator_p_nom_ext <= 50
  bus_supply:
    dims: [scenario, snapshot, bus]
    expression: sum(Generator_p, over=Generator, by=Generator_bus[bus]) <= 85
"""


@pytest.mark.parametrize("assign_all_duals", [False, True])
def test_duals_of_components_follow_the_table(n, assign_all_duals):
    n.optimize(overrides=[CAPS], assign_all_duals=assign_all_duals)
    assert ("mu_cap" in n.generators) == assign_all_duals
    assert ("mu_bus_supply" in n.buses_t) == assign_all_duals
    if assign_all_duals:
        assert n.generators.mu_cap.min() < -1
        assert n.buses_t.mu_bus_supply.shape == (4, 3)
        assert n.buses_t.mu_bus_supply.min().min() < -1


def test_a_placeholder_column_takes_the_dual(n):
    n.generators["mu_cap"] = 0.0
    n.optimize(overrides=[CAPS])
    assert n.generators.mu_cap.min() < -1
    assert n.generators.mu_cap.loc[n.generators.carrier == "gas"].isna().all()
