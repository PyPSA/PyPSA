# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Tests for the unit-commitment fuel attributes stand_by_fuel and start_up_fuel."""

from typing import Any

import pandas as pd
import pytest

import pypsa


def _gas_network(
    component: str = "Link", load=(0, 80, 80, 0), weight: float = 1.0, **kwargs
) -> pypsa.Network:
    """Gas generator feeding a committable plant that serves a load."""
    n = pypsa.Network()
    n.set_snapshots(range(len(load)))
    n.snapshot_weightings.loc[:, :] = weight
    n.add("Bus", "gas", carrier="gas")
    n.add("Bus", "elec", carrier="elec")
    n.add("Generator", "supply", bus="gas", p_nom=1000, marginal_cost=1)
    n.add("Load", "load", bus="elec", p_set=list(load))
    plant: dict[str, Any] = {
        "bus0": "gas",
        "bus1": "elec",
        "p_nom": 100,
        "p_min_pu": 0.4,
        "committable": True,
        "up_time_before": 0,
    }
    if component == "Link":
        plant["efficiency"] = 1.0
    else:
        plant["rate0"] = -1.0
        plant["rate1"] = 1.0
    plant.update(kwargs)
    n.add(component, "plant", **plant)
    return n


def test_modular_link_scales_stand_by_fuel_with_modules():
    n = _gas_network(
        load=(100, 100, 100),
        p_nom_extendable=True,
        p_nom_mod=50,
        build_mode="modular",
        p_nom_min=100,
        p_nom_max=100,
        p_min_pu=0.0,
        stand_by_fuel=3.0,
    )
    n.optimize()
    c = n.c.links
    assert c.dynamic.status["plant"].tolist() == pytest.approx([2, 2, 2])
    diff = c.dynamic.p0["plant"] - c.dynamic.p["plant"]
    assert diff.tolist() == pytest.approx([6, 6, 6])


def test_rolling_horizon_start_up_fuel_burns_once():
    load = (0, 0, 80, 80, 0)
    n = _gas_network(load=load, stand_by_fuel=3.0, start_up_fuel=10.0)
    n.optimize()
    full = n.c.links.dynamic.p0["plant"].copy()
    assert full.sum() == pytest.approx(160 + 2 * 3 + 10)

    n_rh = _gas_network(load=load, stand_by_fuel=3.0, start_up_fuel=10.0)
    n_rh.optimize.optimize_with_rolling_horizon(horizon=2, overlap=1)
    rh = n_rh.c.links.dynamic.p0["plant"]
    assert rh.tolist() == pytest.approx(full.tolist())
    assert n_rh.c.generators.dynamic.p["supply"].sum() == pytest.approx(
        160 + 2 * 3 + 10
    )


def test_fix_optimal_dispatch_excludes_fuel():
    n = _gas_network(stand_by_fuel=5.0)
    n.optimize()
    p = n.c.links.dynamic.p["plant"].copy()
    assert (n.c.links.dynamic.p0["plant"] - p).abs().sum() > 0
    n.optimize.fix_optimal_dispatch()
    pd.testing.assert_series_equal(
        n.c.links.dynamic.p_set["plant"], p, check_names=False
    )


def _co2_network(
    limit: float, load=(0, 80, 80, 0), weight: float = 1.0, **kwargs
) -> pypsa.Network:
    """Committable gas Generator and a clean backup under a CO2 limit."""
    n = pypsa.Network()
    n.set_snapshots(range(len(load)))
    n.snapshot_weightings.loc[:, :] = weight
    n.add("Carrier", "gas", co2_emissions=0.2)
    n.add("Carrier", "clean")
    n.add("Bus", "elec")
    n.add("Load", "load", bus="elec", p_set=list(load))
    gas: dict[str, Any] = {
        "bus": "elec",
        "carrier": "gas",
        "p_nom": 100,
        "p_min_pu": 0.4,
        "efficiency": 0.5,
        "marginal_cost": 1,
        "committable": True,
        "up_time_before": 0,
        "start_up_cost": 0.01,
    }
    gas.update(kwargs)
    n.add("Generator", "gas", **gas)
    n.add("Generator", "backup", bus="elec", carrier="clean", p_nom=1000)
    n.c.generators.static.loc["backup", "marginal_cost"] = 100
    n.add(
        "GlobalConstraint",
        "co2",
        sense="<=",
        constant=limit,
        type="primary_energy",
        carrier_attribute="co2_emissions",
    )
    return n


def test_generator_fuel_counts_in_primary_energy_limit():
    n = _co2_network(limit=100, stand_by_fuel=3.0, start_up_fuel=10.0)
    n.optimize()
    assert n.c.generators.dynamic.p["gas"].tolist() == pytest.approx([0, 80, 80, 0])
    activity = n.model.constraints["GlobalConstraint-co2"].lhs.solution.item()
    assert activity == pytest.approx((320 + 2 * 3 + 10) * 0.2)


def test_generator_start_up_fuel_multi_invest_weighted_by_years_only():
    n = _co2_network(limit=1e5, stand_by_fuel=3.0, start_up_fuel=10.0)
    n.set_snapshots(range(3))
    n.snapshot_weightings.loc[:, :] = 2.0
    n.investment_periods = [2020, 2030]
    n.investment_period_weightings.loc[:, "years"] = 10
    n.loads_t.p_set = pd.DataFrame({"load": [0, 80, 80] * 2}, index=n.snapshots)
    n.optimize(multi_investment_periods=True)
    activity = n.model.constraints["GlobalConstraint-co2"].lhs.solution.item()
    per_period = 2 * (320 + 2 * 3) + 10
    assert activity == pytest.approx(2 * 10 * per_period * 0.2)


def test_generator_fuel_counts_per_scenario():
    n = _co2_network(limit=1000, stand_by_fuel=3.0, start_up_fuel=10.0)
    n.set_scenarios({"a": 0.5, "b": 0.5})
    n.c.generators.static.loc[("b", "gas"), ["stand_by_fuel", "start_up_fuel"]] = 0
    n.optimize()
    activity = n.model.constraints["GlobalConstraint-co2"].lhs.solution
    assert sorted(activity.values.ravel().tolist()) == pytest.approx([64.0, 67.2])


def test_link_fuel_per_scenario():
    n = _gas_network(stand_by_fuel=3.0, start_up_fuel=10.0)
    n.set_scenarios({"a": 0.5, "b": 0.5})
    n.c.links.static.loc[("b", "plant"), ["stand_by_fuel", "start_up_fuel"]] = 0
    n.optimize()
    c = n.c.links
    diff = c.dynamic.p0 - c.dynamic.p
    assert diff[("a", "plant")].tolist() == pytest.approx([0, 13, 3, 0])
    assert diff[("b", "plant")].tolist() == pytest.approx([0, 0, 0, 0])


def _chp_network(component: str, **kwargs) -> pypsa.Network:
    """Committable gas CHP whose CO2 port takes part in the fuel."""
    coeff = "efficiency" if component == "Link" else "rate"
    ports: dict[str, Any] = {
        "bus2": "heat",
        "bus3": "co2",
        f"{coeff}2": 0.5,
        f"{coeff}3": 0.2,
    }
    ports |= {f"stand_by_{coeff}3": 0.3, f"start_up_{coeff}3": 0.4}
    n = _gas_network(component, p_min_pu=0, **(ports | kwargs))
    n.add("Bus", ["heat", "co2"])
    n.add("Store", ["heat", "co2"], bus=["heat", "co2"], e_nom=1e4)
    return n


@pytest.mark.parametrize("component", ["Link", "Process"])
def test_fuel_reaches_ports_with_coefficient_only(component):
    n = _chp_network(component, weight=2.0, stand_by_fuel=10.0, start_up_fuel=5.0)
    n.optimize()
    dyn = n.c[component].dynamic
    p = pd.Series([0.0, 80, 80, 0], index=n.snapshots)
    stand_by = pd.Series([0.0, 10, 10, 0], index=n.snapshots)
    start_up = pd.Series([0.0, 2.5, 0, 0], index=n.snapshots)
    co2 = 0.2 * p + 0.3 * stand_by + 0.4 * start_up
    assert dyn.p["plant"].tolist() == pytest.approx(p.tolist())
    assert dyn.p0["plant"].tolist() == pytest.approx((p + stand_by + start_up).tolist())
    assert dyn.p1["plant"].tolist() == pytest.approx((-p).tolist())
    assert dyn.p2["plant"].tolist() == pytest.approx((-0.5 * p).tolist())
    assert dyn.p3["plant"].tolist() == pytest.approx((-co2).tolist())


def test_fuel_follows_port_delay():
    n = _chp_network("Link", stand_by_fuel=10.0, delay3=1, cyclic_delay3=False)
    n.optimize()
    assert n.c.links.dynamic.p3["plant"].tolist() == pytest.approx([0, 0, -19, -19])


@pytest.mark.parametrize("component", ["Link", "Process"])
def test_energy_balance_statistics_include_fuel(component):
    n = _chp_network(component, weight=2.0, stand_by_fuel=10.0, start_up_fuel=5.0)
    n.optimize()
    solved = n.statistics.energy_balance(groupby="bus")
    modelled = n.optimize.expressions.energy_balance(groupby="bus")
    assert solved.groupby("bus").sum().abs().max() < 1e-4
    assert solved[component, "co2"] == pytest.approx(2 * (0.2 * 160 + 0.3 * 20 + 1))
    pd.testing.assert_series_equal(
        modelled.solution.to_series().reindex(solved.index), solved, check_names=False
    )
