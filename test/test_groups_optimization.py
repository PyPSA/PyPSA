# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""User groups in the optimisation: dimensions, parameters, relations and duals."""

import numpy as np
import pandas as pd
import pytest
from test_groups_io import FILES, _saved

import pypsa
from pypsa.optimization.spec.groups import patch
from pypsa.optimization.spec.sources import _SOURCES

CCL = """
constraints:
  ccl_min:
    description: the new generator capacity of a country and carrier is at least its minimum
    dims: [scenario, ccl]
    expression: sum(generators_p_nom, over=generators, by=generators_ccl[ccl]) >= ccl_min
  ccl_max:
    description: the new generator capacity of a country and carrier is at most its maximum
    dims: [scenario, ccl]
    expression: sum(generators_p_nom, over=generators, by=generators_ccl[ccl]) <= ccl_max
"""
LIMITS = {
    "country": ["DE", "DE", "FR"],
    "carrier": ["solar", "onwind", "solar"],
    "min": [np.nan, 400.0, 0.0],
    "max": [100.0, np.nan, 50.0],
}
SOLAR_LAND_USE = """
parameters:
  generators_solar_land_use:
    description: >-
      the land one unit of capacity takes, relative to fixed-tilt solar. No
      value for a generator outside the solar potential
    dims: [generators]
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
      sum(generators_solar_land_use * generators_p_nom, over=generators, by=generators_solar_land[solar_land])
      <= solar_land_area
"""
)
SOLAR_POTENTIAL_BY_BUS = (
    SOLAR_LAND_USE
    + """
  generators_solar_potential:
    description: whether the generator's `p_nom_max` is the solar potential of its bus
    dims: [generators]
    dtype: bool
    missing: false
expressions:
  generators_solar_area:
    dims: [scenario, generators]
    cases:
      potential:
        when: generators_solar_potential
        expression: generators_p_nom_max
    otherwise: -generators_solar_land_use * generators_p_nom_given
  buses_solar_area:
    dims: [scenario, bus]
    cases:
      left:
        when: sum(generators_solar_area, over=generators, by=generators_bus[bus]) > 0
        expression: sum(generators_solar_area, over=generators, by=generators_bus[bus])
    otherwise: 0
constraints:
  buses_solar_potential:
    dims: [scenario, bus]
    where: sum(generators_solar_land_use, over=generators, by=generators_bus[bus]) > 0
    expression: >-
      sum(generators_solar_land_use * generators_p_nom, over=generators, by=generators_bus[bus])
      <= buses_solar_area
"""
)
COUNTRY_CAP = """
constraints:
  country_cap:
    dims: [scenario, country]
    expression: sum(generators_p_nom, over=generators, by=generators_country[country]) <= country_cap
"""
COUNTRY_P_MAX = """
constraints:
  country_p_max:
    dims: [scenario, snapshot, country]
    expression: sum(generators_p, over=generators, by=generators_country[country]) <= country_p_max
"""
COUNTRY = {
    "dimensions": {"country": {"description": "countries"}},
    "relations": {
        "generators_country": {
            "key": "generators",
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
    loads = n.c.buses.static.index + " load"
    demand = [[80, 60, 50], [90, 70, 60], [100, 80, 70], [70, 50, 40]]
    p_set = pd.DataFrame(demand, index=n.snapshots, columns=loads)
    n.add("Load", loads, bus=n.c.buses.static.index, p_set=p_set)
    availability = {
        "solar": [0, 0.5, 0.9, 0.2],
        "solar-hsat": [0, 0.6, 1.0, 0.3],
        "onwind": [0.6, 0.2, 0.4, 0.8],
    }
    cost = {"solar": 30, "solar-hsat": 45, "onwind": 70}
    for carrier, pu in availability.items():
        names = n.c.buses.static.index + " " + carrier
        n.add(
            "Generator",
            names,
            bus=n.c.buses.static.index,
            carrier=carrier,
            p_nom_extendable=True,
            capital_cost=cost[carrier] * np.array([1.0, 1.1, 1.2]),
            p_max_pu=pd.DataFrame(dict.fromkeys(names, pu), index=n.snapshots),
        )
    gas = n.c.buses.static.index + " gas"
    n.add(
        "Generator",
        gas,
        bus=n.c.buses.static.index,
        carrier="gas",
        p_nom=500,
        marginal_cost=[100, 110, 120],
    )
    n.groups.add("country", ["DE", "FR"])
    return n


def _ccl_by_hand(n, limits):
    """Add the limits per country and carrier as linopy constraints, as PyPSA-Eur did."""
    gens = n.c.generators.static
    group = gens.bus.map(n.c.buses.static.country) + " " + gens.carrier
    limits = limits.set_index(limits.country + " " + limits.carrier)

    def ccl(n, sns):
        p_nom = n.model.variables["generators_p_nom"]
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

    assert n.c.global_constraints.static.empty
    assert n.objective == pytest.approx(reference.objective)
    rows = (limits.country + " " + limits.carrier).set_axis(n.groups.ccl.names)
    for bound in ("min", "max"):
        dual = reference.model.constraints[f"ccl_{bound}"].dual.to_pandas()
        expected = rows.map(dual).rename(f"mu_{bound}")
        result = n.groups.ccl.static[f"mu_{bound}"]
        pd.testing.assert_series_equal(result, expected, check_names=False)
        assert result.abs().max() > 1


def _solar_data(n):
    gens = n.c.generators.static
    solar = gens.carrier.eq("solar")
    hsat = gens.carrier.eq("solar-hsat")
    n.c.generators.static.loc[solar, "p_nom_max"] = 60.0
    n.c.generators.static.loc[hsat, "p_nom"] = [0.0, 10.0, 50.0]
    n.c.generators.static["solar_land_use"] = np.where(
        solar, 1.0, np.where(hsat, 1.5, np.nan)
    )
    return solar, hsat


def test_solar_potential_of_pypsa_eur(n):
    solar, hsat = _solar_data(n)
    reference = n.copy()
    reference.c.generators.static["solar_potential"] = solar
    reference.optimize(overrides=[SOLAR_POTENTIAL_BY_BUS])

    gens = n.c.generators.static
    taken = gens.solar_land_use * gens.p_nom
    area = gens.p_nom_max.where(solar, -taken)[solar | hsat].groupby(gens.bus).sum()
    area = area.clip(lower=0)
    n.groups.add("solar_land", keys=["bus"], bus=area.index, area=area.to_numpy())
    n.optimize(overrides=[SOLAR_POTENTIAL])

    assert n.c.global_constraints.static.empty
    assert n.objective == pytest.approx(reference.objective)
    dual = reference.model.constraints["buses_solar_potential"].dual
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
    french = n.c.generators.static.p_nom_opt.xs("low").filter(like="FR0")
    assert french.sum() == pytest.approx(40.0 + 500.0)


@pytest.mark.parametrize(
    ("rows", "cap"),
    [([], []), (["FR"], [50.0]), (["DE", "FR", "PL"], [50.0, 60.0, 0.0])],
    ids=["empty", "single-row", "row-without-members"],
)
def test_group_sizes(n, rows, cap):
    country = n.c.generators.static.bus.map(n.c.buses.static.country)
    n.groups.remove("country")
    n.c.buses.static["country"] = n.c.buses.static.country.where(
        n.c.buses.static.country.isin(rows), ""
    )
    n.groups.add("country", rows, cap=cap)
    n.optimize(overrides=[COUNTRY_CAP])

    assert n.model.status == "ok"
    assert ("country_cap" in n.model.constraints) == bool(rows)
    assert ("mu_cap" in n.groups.country.static) == bool(rows)
    extendable = n.c.generators.static.p_nom_extendable
    built = n.c.generators.static.p_nom_opt[extendable].groupby(country).sum()
    assert (built.reindex(rows, fill_value=0.0) <= np.array(cap) + 1e-6).all()


@pytest.mark.parametrize("scenarios", [False, True])
def test_dynamic_column_and_dual(n, scenarios):
    limit = pd.DataFrame({"DE": [150.0, 1e3, 1e3, 1e3], "FR": 1e3}, index=n.snapshots)
    n.groups.country.add("ES")
    n.groups.country.dynamic["p_max"] = limit
    if scenarios:
        n.set_scenarios({"low": 0.5, "high": 0.5})
    n.optimize(overrides=[COUNTRY_P_MAX])

    dispatch = n.c.generators.dynamic.p.loc[0]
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
    n.optimize.overrides.register(COUNTRY_CAP + COUNTRY_P_MAX[13:], name="caps")
    n.optimize()
    country = n.groups.country
    assert country.static.mu_cap.abs().max() > 1

    loaded = pypsa.Network(_saved(n, form, tmp_path))
    frames = [
        (loaded.groups.country.static.mu_cap, country.static.mu_cap),
        (loaded.groups.country.dynamic["mu_p_max"], country.dynamic["mu_p_max"]),
    ]
    for result, expected in frames:
        np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy())
    loaded.optimize()
    assert loaded.objective == pytest.approx(n.objective)


@pytest.mark.parametrize(
    ("values", "stated"),
    [
        ([150.0, 80.0], {"missing": "absent"}),
        ([150, 80], {"missing": "absent"}),
        ([150.0, np.nan], {"missing": "absent"}),
        ([True, False], {"dtype": "bool"}),
        ([True, np.nan], {"dtype": "bool"}),
        (["a", "b"], {"dtype": "str"}),
    ],
    ids=["float", "int", "blank-float", "bool", "blank-bool", "str"],
)
def test_the_dtype_of_a_parameter_follows_the_values(n, values, stated):
    n.groups.country.static["cap"] = pd.Series(
        values, n.groups.country.names, dtype=object
    )
    entry = patch(n, {"country_cap"})["parameters"]["country_cap"]
    assert (
        entry == {"description": entry["description"], "dims": entry["dims"]} | stated
    )


def test_a_blank_bool_is_false(n):
    n.groups.country.static["cap"] = [150.0, 80.0]
    n.groups.country.static["capped"] = [True, False]
    n.groups.country.add("ES", cap=10.0)
    capped = COUNTRY_CAP.replace(
        "dims: [scenario, country]",
        "dims: [scenario, country]\n    where: country_capped",
    )
    n.optimize(overrides=[capped])
    labels = n.model.constraints["country_cap"].labels.squeeze("scenario")
    assert (labels != -1).to_series().to_dict() == {
        "DE": True,
        "FR": False,
        "ES": False,
    }


def test_the_spec_holds_what_an_override_uses(n):
    n.groups.country.static["cap"] = [150.0, 80.0]
    assert n.optimize.spec() is pypsa.optimization.spec.spec()
    spec = n.optimize.spec(overrides=[COUNTRY_CAP])
    assert "country" in spec.dimensions
    assert spec.relations["generators_country"].missing == "absent"
    assert spec.parameters["country_cap"].dims == ("country", "scenario")
    n.groups.remove("country")
    with pytest.raises(ValueError, match="undeclared dimension 'country'"):
        n.optimize.spec(overrides=[COUNTRY_CAP])


@pytest.mark.parametrize("direct", [False, True])
def test_a_direct_column_wins_over_a_chain(n, direct):
    n.groups.country.static["cap"] = [1e4, 0.0]
    if direct:
        n.c.generators.static["country"] = "DE"
    n.optimize(overrides=[COUNTRY_CAP])
    french = n.c.generators.static.p_nom_opt.filter(like="FR0").sum() - 500.0
    assert (french > 1) == direct


def _unknown_label(n):
    n.c.buses.static.loc["FR0", "country"] = "ES"


def _tie(n):
    n.groups.add("region", ["north", "south"], country=["DE", "FR"])
    n.c.generators.static["region"] = "north"


def _no_path(n):
    n.c.buses.static.drop(columns="country", inplace=True)


@pytest.mark.parametrize(
    ("spoil", "match"),
    [
        (
            _unknown_label,
            r"rows \['FR0 .*\] of 'Generator' point to \['ES'\], which are no rows of the group 'country'",
        ),
        (_tie, r"'Generator' reaches 'country' through several paths"),
        (_no_path, r"rows of 'Generator' to reach the group 'country'"),
    ],
    ids=["unknown-label", "tie", "no-path"],
)
def test_group_data_fails_only_where_an_override_uses_it(n, spoil, match):
    n.groups.country.static["cap"] = [150.0, 80.0]
    spoil(n)
    n.optimize.create_model()
    with pytest.raises(ValueError, match=match):
        n.optimize.create_model(overrides=[COUNTRY_CAP])


@pytest.mark.parametrize(
    ("group", "column", "key"),
    [("operational", "limit", "operational_limit"), ("demand", None, "loads_demand")],
)
def test_a_generated_entry_the_formulation_holds_fails_where_used(
    n, group, column, key
):
    n.c.buses.static[group] = "x"
    n.groups.add(group, "x", **({column: 1.0} if column else {}))
    uses = {"constraints": {"c": {"dims": [], "expression": f"sum({key}) <= 1"}}}
    n.optimize.create_model()
    with pytest.raises(ValueError, match=rf"uses '{key}', which the formulation holds"):
        n.optimize.spec(overrides=[uses])


def test_a_registered_source_clashes(n, monkeypatch):
    monkeypatch.setitem(_SOURCES, "country", lambda s, name: pd.Index(["DE"]))
    n.groups.country.static["cap"] = [150.0, 80.0]
    with pytest.raises(ValueError, match=r"\['country'\] have two derivations"):
        n.optimize.create_model(overrides=[COUNTRY_CAP])


def _declare(n, override, stored):
    if stored:
        n.optimize.overrides.register(override, name="country")
    else:
        n.optimize.create_model(overrides=[override])


@pytest.mark.parametrize("order", ["per-call", "stored-after", "stored-before"])
def test_an_override_may_declare_what_a_group_generates(n, order):
    if order == "stored-before":
        n.groups.remove("country")
        n.c.generators.static["country"] = n.c.generators.static.bus.map(
            n.c.buses.static.country
        )
    if order != "per-call":
        n.optimize.overrides.register(COUNTRY, name="country")
    if order == "stored-before":
        n.groups.add("country", ["DE", "FR"])
    spec = n.optimize.spec(overrides=[COUNTRY] if order == "per-call" else [])
    assert spec.dimensions["country"].description == "countries"
    assert spec.relations["generators_country"].missing == "absent"
    n.optimize.create_model(overrides=[COUNTRY] if order == "per-call" else [])


@pytest.mark.parametrize("stored", [False, True], ids=["per-call", "stored"])
@pytest.mark.parametrize(
    "entry",
    [
        {"dimensions": {"country": {"dtype": "int"}}},
        {
            "relations": {
                "generators_country": {"key": "generators", "values": "country"}
            }
        },
        {"relations": {"generators_country": None}},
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
                "generators_country": {"key": "generators", "values": "country"}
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
  generators_cap:
    dims: [generators]
    expression: generators_p_nom <= 50
  bus_supply:
    dims: [scenario, snapshot, bus]
    expression: sum(generators_p, over=generators, by=generators_bus[bus]) <= 85
"""


@pytest.mark.parametrize("assign_all_duals", [False, True])
def test_duals_of_components_follow_the_table(n, assign_all_duals):
    n.optimize(overrides=[CAPS], assign_all_duals=assign_all_duals)
    assert ("mu_cap" in n.c.generators.static) == assign_all_duals
    assert ("mu_bus_supply" in n.c.buses.dynamic) == assign_all_duals
    if assign_all_duals:
        assert n.c.generators.static.mu_cap.min() < -1
        assert n.c.buses.dynamic.mu_bus_supply.shape == (4, 3)
        assert n.c.buses.dynamic.mu_bus_supply.min().min() < -1


def test_a_placeholder_column_takes_the_dual(n):
    n.c.generators.static["mu_cap"] = 0.0
    n.optimize(overrides=[CAPS])
    assert n.c.generators.static.mu_cap.min() < -1
    assert (
        n.c.generators.static.mu_cap.loc[n.c.generators.static.carrier == "gas"]
        .isna()
        .all()
    )


@pytest.mark.parametrize(
    "entry",
    [
        {"dimensions": {"country": {"dtype": "str"}}},
        {
            "parameters": {
                "country_cap": {"dims": ["country", "scenario"], "missing": "absent"}
            }
        },
    ],
    ids=["dimension-with-default", "dims-in-other-order"],
)
def test_an_override_may_restate_a_generated_entry_in_its_own_words(n, entry):
    n.groups.country.static["cap"] = [150, 80]
    n.optimize(overrides=[entry, COUNTRY_CAP])
    assert n.groups.country.static.mu_cap.min() < -1


@pytest.mark.parametrize("shared", [False, True], ids=["new-group", "shared-group"])
def test_merge_takes_an_override_on_the_groups_of_the_other_network(n, shared):
    other = pypsa.Network()
    other.set_snapshots(n.snapshots)
    other.add("Bus", "PL0", country="PL")
    other.add(
        "Generator", "PL0 solar", bus="PL0", p_nom_extendable=True, capital_cost=1
    )
    other.add("Generator", "PL0 gas", bus="PL0", p_nom=100, marginal_cost=50)
    other.add("Load", "PL0 load", bus="PL0", p_set=50)
    other.groups.add("country", ["PL"], cap=[20.0])
    other.optimize.overrides.register(COUNTRY_CAP, name="cap")
    if not shared:
        n.groups.remove("country")
        n.c.buses.static.drop(columns="country", inplace=True)
    merged = n.merge(other)
    merged.optimize()
    assert merged.groups.country.static.cap.dropna().to_dict() == {"PL": 20.0}
    assert merged.c.generators.static.p_nom_opt["PL0 solar"] == pytest.approx(20.0)


@pytest.mark.parametrize("dynamic", [False, True])
def test_a_new_solve_replaces_the_duals_of_the_groups(n, dynamic):
    country = n.groups.country
    if dynamic:
        limit = pd.DataFrame({"DE": [150.0, 1e3, 1e3, 1e3], "FR": 1e3}, n.snapshots)
        country.dynamic["p_max"] = limit
        n.optimize(overrides=[COUNTRY_P_MAX])
        assert country.dynamic["mu_p_max"].loc[0, "DE"] < -1
        country.dynamic["p_max"] = limit.assign(DE=np.nan)
        n.optimize(overrides=[COUNTRY_P_MAX])
        assert (country.dynamic["mu_p_max"]["DE"] == 0).all()
    else:
        country.static["cap"] = [150.0, 80.0]
        n.optimize(overrides=[COUNTRY_CAP])
        assert country.static.mu_cap.min() < -1
        assert patch(n, {"country_mu_cap"}) == {}
        n.optimize()
        assert "mu_cap" not in country.static


SOLAR_LAND_AREA = """
constraints:
  solar_land_area:
    dims: [scenario, solar_land]
    expression: sum(generators_p_nom, over=generators, by=generators_solar_land[solar_land]) <= solar_land_area
"""


def test_clustering_drops_the_duals_of_a_group(n):
    buses = n.c.buses.static.index
    n.groups.add("solar_land", keys=["bus"], bus=buses, area=[60.0] * 3)
    n.optimize(overrides=[SOLAR_LAND_AREA])
    assert n.groups.solar_land.static.mu_area.nunique() == 3
    busmap = pd.Series(["DE", "DE", "FR"], buses)
    clustered = n.cluster.spatial.cluster_by_busmap(busmap).groups.solar_land
    assert list(clustered.static.columns) == ["bus", "area"]


def test_a_group_a_stored_override_uses_stays(n):
    n.groups.country.static["cap"] = [150.0, 80.0]
    n.optimize.overrides.register(COUNTRY_CAP, name="cap")
    with pytest.raises(ValueError, match=r"\['cap'\] need the group 'country'"):
        n.groups.remove("country")
    assert "country" in n.groups
    n.optimize.overrides.unregister("cap")
    n.groups.remove("country")


def test_a_parameter_of_a_built_in_group_names_the_gap(n):
    n.c.carriers.static["cap"] = 1e4
    override = {
        "parameters": {"carriers_cap": {"dims": ["carrier"]}},
        "constraints": {
            "carrier_cap": {
                "dims": ["carrier"],
                "expression": "sum(generators_p_nom, over=generators, by=generators_carrier[carrier]) <= carriers_cap",
            }
        },
    }
    with pytest.raises(NotImplementedError, match="built-in group 'carriers'"):
        n.optimize.create_model(overrides=[override])


def _periods(n):
    n.set_snapshots(pd.MultiIndex.from_product([[2030, 2040], range(4)]))
    n.investment_periods = [2030, 2040]


@pytest.mark.parametrize("run", ["committable", "periods", "rolling-horizon"])
def test_a_group_constraint_holds_in_other_runs(n, run):
    n.groups.country.static["cap"] = [150.0, 80.0]
    if run == "committable":
        gas = n.c.generators.static.carrier == "gas"
        n.c.generators.static.loc[gas, ["committable", "p_min_pu", "start_up_cost"]] = [
            True,
            0.2,
            10.0,
        ]
        n.optimize(overrides=[COUNTRY_CAP], linearized_unit_commitment=True)
    elif run == "periods":
        _periods(n)
        n.optimize(overrides=[COUNTRY_CAP], multi_investment_periods=True)
    else:
        n.optimize.optimize_with_rolling_horizon(
            horizon=2, overlap=0, overrides=[COUNTRY_CAP]
        )
    gens = n.c.generators.static[n.c.generators.static.p_nom_extendable]
    built = gens.p_nom_opt.groupby(gens.bus.map(n.c.buses.static.country)).sum()
    assert (built <= pd.Series({"DE": 150.0, "FR": 80.0}) + 1e-6).all()
    assert n.groups.country.static.mu_cap.min() < -1


def test_a_dual_over_periods_warns(n, caplog):
    _periods(n)
    n.groups.country.static["cap"] = [150.0, 80.0]
    override = COUNTRY_CAP.replace("[scenario, country]", "[scenario, period, country]")
    override = override.replace(
        "generators_p_nom", "generators_first_active * generators_p_nom"
    )
    n.optimize(overrides=[override], multi_investment_periods=True)
    assert "country_cap over the groups ['country']" in caplog.text
    assert "mu_cap" not in n.groups.country.static
