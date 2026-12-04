# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT


import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pypsa
from pypsa.statistics import groupers
from pypsa.statistics.expressions import (
    StatisticsAccessor,
    get_operation,
    port_efficiency,
)


def test_stats_alias(ac_dc_network):
    """Test that n.stats works as an alias for n.statistics."""
    n = ac_dc_network
    assert n.stats is n.statistics
    df_stats = n.stats()
    df_statistics = n.statistics()
    pd.testing.assert_frame_equal(df_stats, df_statistics)
    stats_installed_capacity = n.stats.installed_capacity()
    statistics_installed_capacity = n.statistics.installed_capacity()
    pd.testing.assert_series_equal(
        stats_installed_capacity, statistics_installed_capacity
    )


@pytest.mark.parametrize("stat_func", StatisticsAccessor._methods)
def test_all_methods(ac_dc_network_r, stat_func):
    df = getattr(ac_dc_network_r.statistics, stat_func)
    assert not df().empty


def test_default_solved(ac_dc_network_r):
    df = ac_dc_network_r.statistics()
    assert not df.empty

    df = ac_dc_network_r.statistics.energy_balance()
    assert not df.empty
    assert (
        round(
            df.groupby(level="bus_carrier").sum().sum()
            / df.where(lambda x: x > 0).groupby(level="bus_carrier").sum().sum(),
            3,
        )
        == 0
    )


@pytest.mark.parametrize(
    "groupby",
    [
        "carrier",
        groupers.carrier,
        ["bus_carrier", "carrier"],
        [groupers.bus_carrier, groupers.carrier],
    ],
)
def test_grouping_by_keys_unsolved(ac_dc_network, groupby):
    df = ac_dc_network.statistics(groupby=groupby)
    assert not df.empty


@pytest.mark.parametrize(
    "groupby",
    [
        "carrier",
        groupers.carrier,
        ["bus_carrier", "carrier"],
        [groupers.bus_carrier, groupers.carrier],
        ["bus", "carrier"],
        ["country", "carrier"],
    ],
)
def test_grouping_by_keys_solved(ac_dc_network_r, groupby):
    df = ac_dc_network_r.statistics(groupby=groupby)
    assert not df.empty


def test_grouping_by_keys_with_specific_column_solved(ac_dc_network_r):
    df = ac_dc_network_r.statistics(groupby=["bus0", "carrier"], components={"Link"})
    assert not df.empty


def test_grouping_by_new_registered_key(ac_dc_network_r):
    def new_grouper(n, c):
        return n.c[c].static.index.to_series()

    n = ac_dc_network_r
    pypsa.statistics.groupers.add_grouper("new_grouper", new_grouper)
    df = n.statistics.supply(groupby="new_grouper")
    assert not df.empty
    assert df.index.nlevels == 2

    df = n.statistics.supply(groupby=["new_grouper", "carrier"], components="Link")
    assert not df.empty
    assert df.index.nlevels == 2


def test_drop_zero(ac_dc_network):
    n = ac_dc_network
    df = n.statistics.optimal_capacity(drop_zero=True)
    assert df.empty

    df = n.statistics.optimal_capacity()
    assert df.empty

    df = n.statistics.optimal_capacity(drop_zero=False)
    assert not df.empty
    assert np.any(df == 0)


def test_zero_profit_rule_branches(ac_dc_network_r):
    n = ac_dc_network_r
    revenue = n.statistics.revenue(groupby_time="sum")
    capex = n.statistics.capex()
    comps = ["Line", "Link"]
    assert np.allclose(revenue[comps], capex[comps])


def test_net_and_gross_revenue(ac_dc_network_r):
    n = ac_dc_network_r
    target = n.statistics.revenue(groupby_time="sum")
    revenue_out = n.statistics.revenue(groupby_time="sum", direction="output")
    revenue_in = n.statistics.revenue(groupby_time="sum", direction="input")
    revenue = revenue_in.add(revenue_out, fill_value=0)
    comps = ["Generator", "Line", "Link"]
    assert np.allclose(revenue[comps], target[comps])


def test_lcoe_definition(ac_dc_network_r):
    n = ac_dc_network_r
    lcoe = n.statistics.lcoe(components="Generator", groupby=False, drop_zero=False)
    cost = n.statistics.system_cost(
        components="Generator", groupby=False, at_port=[0], drop_zero=False, round=10
    )
    energy = (
        n.c.generators.dynamic.p.abs()
        .mul(n.snapshot_weightings.generators, axis=0)
        .sum()
    )
    operating = energy > 1  # assets without throughput have no levelised cost
    expected = (cost / energy)[operating]
    assert np.allclose(lcoe.reindex(expected.index), expected)


def test_lcoe_gap_to_capture_price_is_rent(ac_dc_network_r):
    """Gas captures its unpaid CO2 cost above its LCOE, interior assets break even."""
    n = ac_dc_network_r
    kwargs = {"drop_zero": False, "round": None}
    supplied = n.statistics.supply(**kwargs)
    captured = n.statistics.revenue(direction="output", **kwargs)
    gap = captured - n.statistics.lcoe(**kwargs) * supplied
    co2_limit = n.c.global_constraints.static.loc["co2_limit"]
    assert gap["Generator", "gas"] == pytest.approx(
        abs(co2_limit.mu) * co2_limit.constant
    )
    interior = [("Generator", "wind"), ("Line", "AC"), ("Link", "DC")]
    assert np.allclose(gap[interior], 0, atol=1)


def test_lcoe_below_market_value_with_scarcity_rent():
    n = pypsa.Network(snapshots=range(2))
    n.add("Bus", "bus")
    n.add("Generator", "cheap", bus="bus", p_nom=50, marginal_cost=10)
    n.add("Generator", "peaker", bus="bus", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=80)
    n.optimize()

    lcoe = n.statistics.lcoe(groupby=False).xs("cheap", level="name").item()
    market_value = (
        n.statistics.market_value(groupby=False).xs("cheap", level="name").item()
    )
    assert lcoe == 10
    assert market_value == 100


@pytest.fixture(params=["Link", "Process"])
def chp_network(request):
    """Gas-fired CHP with electricity and heat outputs, both priced by a backup."""
    n = pypsa.Network(snapshots=range(3))
    n.add("Carrier", ["gas", "electricity", "heat", "chp", "backup", "boiler"])
    n.add("Bus", ["gas", "electricity", "heat"], carrier=["gas", "electricity", "heat"])
    n.add(
        "Generator", "gas supply", bus="gas", carrier="gas", p_nom=200, marginal_cost=20
    )
    ports = {"bus0": "gas", "bus1": "electricity", "bus2": "heat"}
    if request.param == "Link":
        ports |= {"efficiency": 0.4, "efficiency2": 0.4}
    else:
        ports |= {"rate0": -1, "rate1": 0.4, "rate2": 0.4}
    n.add(request.param, "chp", carrier="chp", p_nom=100, capital_cost=150, **ports)
    n.add(
        "Generator",
        "backup",
        bus="electricity",
        carrier="backup",
        p_nom=100,
        marginal_cost=100,
    )
    n.add(
        "Generator", "boiler", bus="heat", carrier="boiler", p_nom=100, marginal_cost=40
    )
    n.add("Load", "power demand", bus="electricity", p_set=50)
    n.add("Load", "heat demand", bus="heat", p_set=50)
    n.optimize()
    return n


@pytest.mark.parametrize(
    ("bus_carrier", "by_product_price", "expected"),
    [("electricity", 40, 135), ("heat", 100, 75)],
)
def test_lcoe_credits_by_products(chp_network, bus_carrier, by_product_price, expected):
    """Levelising over one output credits the revenue of the other output.

    The CHP burns 100 MW of gas at 20 EUR/MWh and delivers 40 MW of electricity at
    100 EUR/MWh and 40 MW of heat at 40 EUR/MWh in each of three snapshots.
    """
    capex, fuel, output = 150 * 100, 100 * 20 * 3, 40 * 3
    credit = 40 * by_product_price * 3
    lcoe = chp_network.statistics.lcoe(bus_carrier=bus_carrier, groupby=False)
    assert lcoe.xs("chp", level="name").item() == pytest.approx(
        (capex + fuel - credit) / output
    )
    assert lcoe.xs("chp", level="name").item() == pytest.approx(expected)


def test_lcoe_charges_inputs(chp_network):
    """Without a by-product filter, the gas bought is part of the cost."""
    lcoe = chp_network.statistics.lcoe(groupby=False)
    capex, fuel, output = 150 * 100, 100 * 20 * 3, 80 * 3
    assert lcoe.xs("chp", level="name").item() == pytest.approx((capex + fuel) / output)


@pytest.mark.parametrize(
    ("bus_carrier", "expected"),
    [("methanol", 170), (None, 170), ("hydrogen", np.nan)],
)
def test_lcoe_charges_several_inputs(bus_carrier, expected):
    """Methanolisation buys hydrogen, electricity and CO2 to supply 50 MW for 3 h.

    Per MWh of hydrogen, it buys 0.1 MWh of electricity and 0.2 t of CO2, at 60, 50
    and 50 EUR/MWh or EUR/t, and yields 0.5 MWh of methanol: inputs cost 75 / 0.5 =
    150 EUR/MWh of methanol. Its capital cost of 30 EUR/MW of hydrogen input adds
    30 * 100 / 150 = 20 EUR/MWh. Methanol is its only output, so levelising over all
    ports is the same, while the hydrogen port supplies nothing. At its interior
    optimum, its LCOE is the price it captures.
    """
    n = pypsa.Network(snapshots=range(3))
    carriers = ["hydrogen", "electricity", "co2", "methanol"]
    n.add("Bus", carriers, carrier=carriers)
    n.add(
        "Generator",
        carriers[:3],
        bus=carriers[:3],
        p_nom=1e3,
        marginal_cost=[60, 50, 50],
    )
    n.add(
        "Link",
        "methanolisation",
        bus0="hydrogen",
        bus1="methanol",
        bus2="electricity",
        bus3="co2",
        efficiency=0.5,
        efficiency2=-0.1,
        efficiency3=-0.2,
        p_nom_extendable=True,
        capital_cost=30,
    )
    n.add("Load", "demand", bus="methanol", p_set=50)
    n.optimize()

    kwargs = {"components": ["Link"], "groupby": False, "drop_zero": False}
    lcoe = n.statistics.lcoe(bus_carrier=bus_carrier, **kwargs)
    lcoe = lcoe["Link", "methanolisation"]
    assert lcoe == pytest.approx(expected, nan_ok=True)
    if bus_carrier == "methanol":
        captured = n.statistics.revenue(
            direction="output", bus_carrier="methanol", **kwargs
        )
        supplied = n.statistics.supply(bus_carrier="methanol", **kwargs)
        assert lcoe == pytest.approx((captured / supplied)["Link", "methanolisation"])


def test_lcoe_is_market_value_minus_co2_cost(ac_dc_network_r):
    """LCOE = MV - e * mu (Brown and Reichenberg, 2021): wind breaks even, gas pays CO2."""
    n = ac_dc_network_r
    kwargs = {"components": ["Generator"], "round": None}
    lcoe = n.statistics.lcoe(**kwargs)
    market_value = n.statistics.market_value(**kwargs)
    co2_limit = n.c.global_constraints.static.loc["co2_limit"]
    co2_cost = abs(co2_limit.mu) * co2_limit.constant / n.statistics.supply(**kwargs)
    assert lcoe["Generator", "wind"] == pytest.approx(market_value["Generator", "wind"])
    assert lcoe["Generator", "gas"] == pytest.approx(
        market_value["Generator", "gas"] - co2_cost["Generator", "gas"]
    )


@pytest.mark.parametrize(
    "variant",
    [
        "single",
        "investment-periods",
        pytest.param(
            "scenarios",
            marks=pytest.mark.xfail(strict=True, reason="stochastic prices, #2123"),
        ),
    ],
)
def test_lcoe_by_hand(variant):
    """A plant buys 100 MW of fuel at 20 EUR/MWh and sells 50 MW for two snapshots.

    With a capital cost of 100 EUR/MW, due in every period and scenario, its LCOE is
    (100 * 100 + 20 * 100 * 2) / (50 * 2) = 140 EUR/MWh.
    """
    n = pypsa.Network(snapshots=range(2))
    if variant == "investment-periods":
        n.snapshots = pd.MultiIndex.from_product([[2020, 2030], range(2)])
        n.investment_periods = [2020, 2030]
        n.investment_period_weightings["objective"] = [10, 6]
    n.add("Bus", ["fuel", "electricity"], carrier=["gas", "AC"])
    n.add("Generator", "fuel", bus="fuel", p_nom=1000, marginal_cost=20)
    n.add(
        "Link",
        "plant",
        bus0="fuel",
        bus1="electricity",
        efficiency=0.5,
        p_nom_extendable=True,
        capital_cost=100,
    )
    n.add("Load", "load", bus="electricity", p_set=50)
    if variant == "scenarios":
        n.set_scenarios({"low": 0.3, "high": 0.7})
    n.optimize(multi_investment_periods=variant == "investment-periods")

    lcoe = n.statistics.lcoe(components=["Link"], bus_carrier="AC", groupby=False)
    assert np.allclose(lcoe.xs("plant", level="name"), 140)


def test_lcoe_breaks_even_over_investment_periods():
    """Weighted over its lifetime, an asset at an interior optimum earns its LCOE."""
    n = pypsa.examples.ac_dc_meshed()
    n.remove("GlobalConstraint", "co2_limit")
    n.snapshots = pd.MultiIndex.from_product([[2020, 2030], n.snapshots])
    n.investment_periods = [2020, 2030]
    n.investment_period_weightings["objective"] = [10, 6]
    n.optimize(multi_investment_periods=True)

    kwargs = {"drop_zero": False, "round": None}
    lcoe = n.statistics.lcoe(**kwargs)
    supplied = n.statistics.supply(**kwargs)
    captured = n.statistics.revenue(direction="output", **kwargs)
    weights = n.investment_period_weightings.objective
    gap = (captured - lcoe * supplied).mul(weights, level="period").sum(axis=1)
    interior = [("Generator", "gas"), ("Line", "AC"), ("Link", "DC")]
    assert np.allclose(gap[interior], 0, atol=1)


def test_supply_withdrawal(ac_dc_network_r):
    n = ac_dc_network_r
    target = n.statistics.energy_balance()
    supply = n.statistics.energy_balance(direction="supply")
    withdrawal = n.statistics.energy_balance(direction="withdrawal")
    energy_balance = supply.sub(withdrawal, fill_value=0)
    assert np.allclose(energy_balance.reindex(target.index), target)


@pytest.mark.parametrize("stochastic", [False, True])
def test_opex_ramp_costs(stochastic):
    n = pypsa.Network(snapshots=range(4))
    n.snapshot_weightings.iloc[:, :] = 2
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[10, 50, 10, 50])
    n.add(
        "Generator",
        "cheap",
        bus="bus",
        carrier="cheap",
        p_nom=100,
        marginal_cost=10,
        ramp_up_cost=5,
        ramp_down_cost=1,
    )
    n.add(
        "Generator",
        "expensive",
        bus="bus",
        carrier="expensive",
        p_nom=100,
        marginal_cost=50,
    )
    n_scenarios = 1
    if stochastic:
        n.set_scenarios({"a": 0.5, "b": 0.5})
        n_scenarios = 2

    n.optimize()

    opex = n.statistics.opex()
    objective = n.objective + n.objective_constant
    assert opex.sum() == pytest.approx(n_scenarios * objective)

    ramp_up = n.statistics.opex(cost_types="ramp_up_cost")
    assert ramp_up.sum() == pytest.approx(n_scenarios * 2 * 40 * 5)
    ramp_down = n.statistics.opex(cost_types="ramp_down_cost")
    assert ramp_down.sum() == pytest.approx(n_scenarios * 40 * 1)


def test_opex():
    n = pypsa.Network()
    n.set_snapshots([0, 1, 2])
    n.snapshot_weightings.iloc[:, :] = 2
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[0, 0, 5])
    n.add(
        "Generator",
        "gen",
        bus="bus",
        carrier="gen",
        p_nom=10,
        p_max_pu=[0, 1, 0],
        marginal_cost=2,
        marginal_cost_quadratic=0.2,
    )
    n.add(
        "Store",
        "sto",
        bus="bus",
        carrier="sto",
        e_nom=10,
        e_initial=0,
        marginal_cost_storage=0.5,
    )
    n.add("Bus", "bus2")
    n.add(
        "StorageUnit",
        "su",
        bus="bus2",
        carrier="su",
        marginal_cost=5,
        p_nom=1,
        max_hours=2,
        inflow=1,
        spill_cost=20,
    )

    n.optimize()

    opex = n.statistics.opex()

    assert opex.loc["Store", "sto"] == 2 * 0.5 * 10
    assert opex.loc["Generator", "gen"] == 2 * 2 * 5 + 2 * 0.2 * 5**2
    assert opex.loc["StorageUnit", "su"] == 2 * 20 * 2

    n.c.generators.static.marginal_cost_quadratic = 0
    n.c.generators.static.committable = True
    n.c.generators.static.start_up_cost = 4
    n.c.generators.static.shut_down_cost = 5
    n.c.generators.static.stand_by_cost = 9

    n.optimize()

    opex = n.statistics.opex()

    assert opex.loc["Store", "sto"] == 2 * 0.5 * 10
    assert opex.loc["Generator", "gen"] == 2 * 2 * 5 + 1 * 4 + 2 * 5 + 2 * 1 * 9

    opex = n.statistics.opex(cost_types="marginal_cost")

    assert opex.loc["Generator", "gen"] == 2 * 2 * 5
    with pytest.raises(KeyError):
        opex.loc["StorageUnit", "su"]
    with pytest.raises(KeyError):
        opex.loc["Store", "sto"]

    opex = n.statistics.opex(cost_types="marginal_cost_storage")

    assert opex.loc["Store", "sto"] == 2 * 0.5 * 10
    with pytest.raises(KeyError):
        opex.loc["Generator", "gen"]


def test_no_grouping(ac_dc_network_r):
    df = ac_dc_network_r.statistics(groupby=False)
    assert not df.empty


def test_no_time_aggregation(ac_dc_network_r):
    df = ac_dc_network_r.statistics.supply(groupby_time=False)
    assert not df.empty
    assert isinstance(df, pd.DataFrame)


def test_carrier_selection(ac_dc_network_r):
    n = ac_dc_network_r
    df = n.statistics(carrier="AC")
    assert not df.empty
    assert "Line" in df.index.unique(0)
    assert list(df.index.unique(1)) == ["AC"]

    df = n.statistics(carrier=["AC"])
    assert "Line" in df.index.unique(0)
    assert list(df.index.unique(1)) == ["AC"]


def test_bus_carrier_selection(ac_dc_network_r):
    df = ac_dc_network_r.statistics(groupby=False, bus_carrier="AC")
    assert not df.empty


def test_bus_carrier_selection_with_list(ac_dc_network_r):
    df = ac_dc_network_r.statistics(
        groupby=groupers["bus", "carrier"], bus_carrier=["AC", "DC"]
    )
    assert not df.empty


@pytest.mark.parametrize(
    "stat_func",
    ["capex", "optimal_capacity", "installed_capacity"],
)
def test_bus_carrier_searches_all_ports(ac_dc_network_r, stat_func):
    n = ac_dc_network_r
    result = getattr(n.statistics, stat_func)(bus_carrier="DC")
    components = result.index.get_level_values("component")
    assert "Link" in components


def test_storage_capacity(ac_dc_network_r):
    n = ac_dc_network_r
    df = n.statistics.installed_capacity(storage=True)
    assert df.empty

    df = n.statistics.optimal_capacity(storage=True)
    assert df.empty

    n.add("Store", "example", carrier="any", bus="Manchester", e_nom=10, e_nom_opt=5)
    df = n.statistics.installed_capacity(storage=True)
    assert not df.empty
    assert df.sum() == 10

    df = n.statistics.optimal_capacity(storage=True)
    assert not df.empty
    assert df.sum() == 5


def test_expanded_capacity_storage(ac_dc_network_r):
    n = ac_dc_network_r
    n.add("Store", "example", carrier="any", bus="Manchester", e_nom=5, e_nom_opt=10)
    df = n.statistics.expanded_capacity(storage=True)
    assert not df.empty
    assert list(df.index.unique("component")) == ["Store"]
    assert df.sum() == 5


def test_single_component(ac_dc_network_r):
    n = ac_dc_network_r
    df = n.statistics.installed_capacity(components="Generator")
    assert not df.empty
    assert df.index.nlevels == 1


def test_aggregate_across_components(ac_dc_network_r):
    import warnings

    n = ac_dc_network_r
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        df = n.statistics.installed_capacity(
            components=["Generator", "Line"], aggregate_across_components=True
        )
        assert not df.empty
        assert "component" not in df.index.names

        df = n.statistics.supply(
            components=["Generator", "Line"],
            aggregate_across_components=True,
            groupby_time=False,
        )
        assert not df.empty
    assert "component" not in df.index.names


def test_multiindexed(ac_dc_periods):
    n = ac_dc_periods
    df = n.statistics()
    assert not df.empty
    assert df.columns.nlevels == 2
    assert df.columns.unique(1)[0] == 2013


def test_multiindexed_aggregate_across_components(ac_dc_periods):
    import warnings

    n = ac_dc_periods
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        df = n.statistics.installed_capacity(
            components=["Generator", "Line"], aggregate_across_components=True
        )
        assert not df.empty
        assert "component" not in df.index.names


def test_inactive_exclusion_in_static(ac_dc_network_r):
    n = ac_dc_network_r
    df = n.statistics()
    assert "Line" in df.index.unique(0)

    n.c.lines.static["active"] = False
    df = n.statistics()
    assert "Line" not in df.index.unique(0)

    n.c.lines.static["active"] = True


def test_transmission_carriers(ac_dc_network_r):
    n = ac_dc_network_r
    n.c.lines.static["carrier"] = "AC"
    df = pypsa.statistics.get_transmission_carriers(ac_dc_network_r)
    assert "AC" in df.unique(1)


def test_system_cost(ac_dc_network_r):
    n = ac_dc_network_r
    capex = n.statistics.capex().sum()
    opex = n.statistics.opex().sum()
    system_cost = n.statistics.system_cost().sum()
    assert system_cost == capex + opex


def test_system_cost_includes_fom():
    """system_cost must include fom_cost, matching the objective (GH #1868)."""
    n = pypsa.Network()
    n.set_snapshots([0])
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=1)
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom_extendable=True,
        capital_cost=100,
        fom_cost=10,
        marginal_cost=1,
    )
    n.optimize(inlude_objective_constant=False)

    assert n.statistics.capex().sum() == pytest.approx(100.0)
    assert n.statistics.fom().sum() == pytest.approx(10.0)
    system_cost = n.statistics.system_cost().sum()
    assert system_cost == pytest.approx(111.0)
    assert system_cost == pytest.approx(n.objective)


def test_system_cost_groupby_time_false_deprecated(ac_dc_network_r):
    """`groupby_time=False` is unsupported (capex has no time resolution)."""
    n = ac_dc_network_r
    with pytest.warns(DeprecationWarning, match="groupby_time=False"):
        result = n.statistics.system_cost(groupby_time=False)
    assert result.equals(n.statistics.system_cost())


def test_prices(ac_dc_network_r):
    n = ac_dc_network_r

    # Test basic prices (load-weighted by default)
    prices = n.statistics.prices()
    assert isinstance(prices, pd.Series)
    assert len(prices) == len(n.buses)

    time_weighted = n.statistics.prices(weighting="time")
    load_weighted = n.statistics.prices(weighting="load")
    assert not time_weighted.equals(load_weighted)

    # Test bus carrier filtering
    ac_prices = n.statistics.prices(bus_carrier="AC")
    assert len(ac_prices) == sum(n.c.buses.static.carrier == "AC")

    # Test groupby bus_carrier
    grouped = n.statistics.prices(groupby="bus_carrier")
    assert set(grouped.index) == set(n.c.buses.static.carrier.unique())

    # Test groupby static bus attributes
    by_country = n.statistics.prices(groupby="country")
    assert by_country.index.name == "country"
    assert set(by_country.index) <= set(n.c.buses.static.country.unique())

    full_ts = n.statistics.prices(groupby=["name", "country"], groupby_time=False)
    assert full_ts.index.names == ["name", "country"]
    assert len(full_ts) == len(n.buses)

    with pytest.raises(ValueError, match="not supported"):
        n.statistics.prices(groupby="not_an_attribute")


def test_prices_load_weighting_stochastic(ac_dc_network_r, ac_dc_stochastic_r):
    """Load weights align on (scenario, name), not on the bare bus name."""
    deterministic = ac_dc_network_r.statistics.prices(weighting="load")
    n = ac_dc_stochastic_r

    load_weighted = n.statistics.prices(weighting="load")
    time_weighted = n.statistics.prices(weighting="time")
    assert not load_weighted.equals(time_weighted)

    for scenario in ["low", "high"]:
        pd.testing.assert_series_equal(
            load_weighted.xs(scenario, level="scenario"),
            deterministic,
            check_names=False,
        )

    n.c.loads.dynamic.p.loc[:, ("high", "London")] *= 2
    load_weighted = n.statistics.prices(weighting="load")
    assert load_weighted.loc[("high", "London")] != deterministic.loc["London"]
    pd.testing.assert_series_equal(
        load_weighted.xs("low", level="scenario"),
        deterministic,
        check_names=False,
    )


def test_prices_load_weighting_misaligned_raises(ac_dc_stochastic_r, monkeypatch):
    """Weights that match no price column raise instead of falling back to 1."""
    n = ac_dc_stochastic_r
    withdrawal = n.statistics.withdrawal(
        groupby="bus", nice_names=False, groupby_time=False
    )
    misaligned = withdrawal.rename(lambda s: f"other-{s}", level="scenario")
    monkeypatch.setattr(
        type(n.statistics), "withdrawal", lambda self, **kwargs: misaligned
    )
    with pytest.raises(ValueError, match="do not align"):
        n.statistics.prices(weighting="load")


@pytest.fixture
def network_with_nice_name():
    n = pypsa.Network()
    n.set_snapshots([0])
    n.add("Carrier", "rural heat", nice_name="residential rural heat")
    n.add("Bus", "heat bus", carrier="rural heat", unit="MW")
    n.add(
        "Load",
        "heat load",
        bus="heat bus",
        carrier="rural heat",
        p_set=[1.0],
    )
    n.c.loads.dynamic.p = n.c.loads.dynamic.p_set.copy()
    return n


@pytest.mark.parametrize("bus_carrier", ["rural heat", ("rural heat",), ["rural heat"]])
def test_energy_balance_bus_carrier_filter(bus_carrier):
    n = pypsa.Network()
    n.set_snapshots([0])
    n.add("Carrier", "rural heat")
    n.add("Bus", "heat bus", carrier="rural heat", unit="MW")
    n.add(
        "Load",
        "heat load",
        bus="heat bus",
        carrier="rural heat",
        p_set=[1.0],
    )
    n.c.loads.dynamic.p = n.c.loads.dynamic.p_set.copy()

    result = n.statistics.energy_balance(bus_carrier=bus_carrier)
    assert not result.empty
    assert "bus_carrier" in result.index.names
    assert "rural heat" in result.index.get_level_values("bus_carrier")


def test_energy_balance_bus_carrier_nice_name_filter(network_with_nice_name):
    n = network_with_nice_name

    displayed = n.statistics.energy_balance(nice_names=True)
    assert "residential rural heat" in displayed.index.get_level_values("bus_carrier")

    result = n.statistics.energy_balance(
        bus_carrier="residential rural heat", nice_names=True
    )
    assert not result.empty
    assert "residential rural heat" in result.index.get_level_values("bus_carrier")


def test_energy_balance_carrier_nice_name_filter(network_with_nice_name):
    n = network_with_nice_name

    result = n.statistics.energy_balance(
        carrier="residential rural heat", nice_names=True
    )
    assert not result.empty

    result = n.statistics.energy_balance(
        carrier="residential rural heat", nice_names=False
    )
    assert result.empty


def build_multi_invest_network(fom_cost=0.0):
    n = pypsa.Network(snapshots=range(10))
    n.investment_periods = [2020, 2030, 2040]
    n.investment_period_weightings.loc[2020, "years"] = 10
    n.investment_period_weightings.loc[2020, "objective"] = 10
    n.investment_period_weightings.loc[2030, "years"] = 15
    n.investment_period_weightings.loc[2030, "objective"] = 15
    n.investment_period_weightings.loc[2040, "years"] = 5
    n.investment_period_weightings.loc[2040, "objective"] = 5
    n.add("Carrier", "wind")
    n.add("Carrier", "gas")
    n.add("Bus", "elec")
    n.add(
        "Generator",
        "wind-2020",
        bus="elec",
        carrier="wind",
        capital_cost=100,
        marginal_cost=0,
        p_nom_extendable=True,
        build_year=2020,
        lifetime=30,
    )
    n.add(
        "Generator",
        "gas-2020",
        bus="elec",
        carrier="gas",
        capital_cost=50,
        marginal_cost=30,
        p_nom_extendable=True,
        p_nom_min=10,
        build_year=2020,
        lifetime=20,
    )
    n.add(
        "Generator",
        "gas-2040",
        bus="elec",
        carrier="gas",
        capital_cost=40,
        marginal_cost=25,
        p_nom_extendable=True,
        build_year=2040,
        lifetime=20,
    )
    load = pd.DataFrame({"load": range(100, 100 + len(n.snapshots))}, index=n.snapshots)
    n.add("Load", "load", bus="elec", p_set=load["load"])
    n.c.generators.static["fom_cost"] = fom_cost
    n.optimize(solver_name="highs", multi_investment_periods=True)
    return n


@pytest.fixture(scope="module")
def multi_invest_network():
    return build_multi_invest_network()


class TestMultiInvest:
    @pytest.fixture(scope="class")
    @staticmethod
    def capex(multi_invest_network):
        return multi_invest_network.statistics.capex()

    @pytest.fixture(scope="class")
    @staticmethod
    def capex_ungrouped(multi_invest_network):
        return multi_invest_network.statistics.capex(groupby=False)

    @pytest.fixture(scope="class")
    @staticmethod
    def opex(multi_invest_network):
        return multi_invest_network.statistics.opex()

    @pytest.fixture(scope="class")
    @staticmethod
    def opex_ungrouped(multi_invest_network):
        return multi_invest_network.statistics.opex(groupby=False)

    @pytest.fixture(scope="class")
    @staticmethod
    def system_cost(multi_invest_network):
        return multi_invest_network.statistics.system_cost()

    def test_capex_structure(self, capex):
        assert isinstance(capex, pd.DataFrame)
        assert list(capex.columns) == [2020, 2030, 2040]
        assert (capex.fillna(0) >= 0).all().all()

    def test_capex_weighted(self, multi_invest_network, capex):
        weights = multi_invest_network.investment_period_weightings["objective"]
        annualized_2020 = capex[2020].dropna() / weights[2020]
        annualized_2030 = capex[2030].dropna() / weights[2030]
        pd.testing.assert_series_equal(
            annualized_2020, annualized_2030, rtol=1e-3, check_names=False
        )

    def test_capex_active_assets_filtering(self, capex_ungrouped):
        assert pd.isna(capex_ungrouped.loc[("Generator", "gas-2040"), 2020])
        assert capex_ungrouped.loc[("Generator", "gas-2040"), 2040] > 0.0

    def test_opex_structure(self, opex):
        assert isinstance(opex, pd.DataFrame)
        assert list(opex.columns) == [2020, 2030, 2040]
        assert not opex.empty
        assert (opex.fillna(0) >= 0).all().all()

    def test_opex_matches_marginal_cost(self, multi_invest_network, opex_ungrouped):
        n = multi_invest_network
        pw = n.investment_period_weightings["objective"]
        sw = n.snapshot_weightings.objective
        for period in n.investment_periods:
            active = n.c.generators.get_active_assets(period)
            mc = n.c.generators.static.loc[active, "marginal_cost"]
            mc = mc[mc > 0]
            p = n.c.generators.dynamic.p.loc[period, mc.index]
            expected = (p * mc).multiply(sw.loc[period], axis=0).sum() * pw[period]
            actual = (
                opex_ungrouped.loc["Generator"]
                .reindex(expected.index)[period]
                .fillna(0)
            )
            pd.testing.assert_series_equal(
                actual, expected, rtol=1e-3, atol=1e-6, check_names=False
            )

    def test_system_cost_equals_capex_plus_opex(self, capex, opex, system_cost):
        expected = capex.add(opex, fill_value=0).reindex(system_cost.index)
        pd.testing.assert_frame_equal(expected, system_cost, atol=1e-3)

    def test_system_cost_consistent_with_objective(
        self, multi_invest_network, system_cost
    ):
        assert np.nansum(system_cost.values) == pytest.approx(
            multi_invest_network.objective, rel=1e-3
        )

    def test_system_cost_with_fom_consistent_with_objective(self):
        n = build_multi_invest_network(fom_cost=5.0)
        assert np.nansum(n.statistics.system_cost().values) == pytest.approx(
            n.objective, rel=1e-3
        )


class TestGetOperation:
    @pytest.mark.parametrize(
        ("component", "expected_attr"),
        [("Link", "p0"), ("Line", "p0"), ("Generator", "p"), ("Store", "e")],
    )
    def test_get_operation(self, ac_dc_network_r, component, expected_attr):
        n = ac_dc_network_r
        pd.testing.assert_frame_equal(
            get_operation(n, component), n.components[component].dynamic[expected_attr]
        )

    def test_get_operation_multi_port(self, multiport_process_network):
        pd.testing.assert_frame_equal(
            get_operation(multiport_process_network, "Process"),
            multiport_process_network.c.processes.dynamic["p"],
        )


class TestMarketValue:
    mv_kwargs = {"nice_names": False, "round": None, "drop_zero": False}
    rtol = 1e-6

    def test_multiport(self, multiport_process_network):
        n = multiport_process_network
        mv = n.statistics.market_value(**self.mv_kwargs)

        operation = n.c.processes.dynamic["p"]["electrolyser"]
        prices = n.c.buses.dynamic["marginal_price"]
        rev_per_t = -(
            n.c.processes.dynamic["p0"]["electrolyser"] * prices["elec"]
            + n.c.processes.dynamic["p1"]["electrolyser"] * prices["h2"]
            + n.c.processes.dynamic["p2"]["electrolyser"] * prices["heat"]
        )
        expected = rev_per_t.mean() / operation.mean()
        np.testing.assert_allclose(
            mv.loc[("Process", "electrolyser")], expected, rtol=self.rtol
        )

    @pytest.mark.parametrize(
        ("bus_carrier", "port", "bus"),
        [
            ("AC", "p0", "elec"),
            ("H2", "p1", "h2"),
            ("heat", "p2", "heat"),
        ],
    )
    def test_with_bus_carrier(self, multiport_process_network, bus_carrier, port, bus):
        n = multiport_process_network
        mv = n.statistics.market_value(bus_carrier=bus_carrier, **self.mv_kwargs)

        reference_operation = n.c.processes.dynamic["p"]["electrolyser"]
        operation = n.c.processes.dynamic[port]["electrolyser"]
        prices = n.c.buses.dynamic["marginal_price"][bus]
        expected = -(operation * prices).mean() / reference_operation.mean()
        np.testing.assert_allclose(
            mv.loc[("Process", "electrolyser")], expected, rtol=self.rtol
        )

    def test_bus_carrier_additivity(self, multiport_process_network):
        n = multiport_process_network
        mv_kw = {**self.mv_kwargs, "groupby": False}
        mv_total = n.statistics.market_value(**mv_kw)
        mv_ac = n.statistics.market_value(bus_carrier="AC", **mv_kw)
        mv_h2 = n.statistics.market_value(bus_carrier="H2", **mv_kw)
        mv_heat = n.statistics.market_value(bus_carrier="heat", **mv_kw)

        expected = (
            mv_ac.loc[("Process", "electrolyser")]
            + mv_h2.loc[("Process", "electrolyser")]
            + mv_heat.loc[("Process", "electrolyser")]
        )
        np.testing.assert_allclose(
            mv_total.loc[("Process", "electrolyser")], expected, rtol=self.rtol
        )

    def test_generator(self, multiport_process_network):
        n = multiport_process_network
        mv = n.statistics.market_value(components="Generator", **self.mv_kwargs)
        operation = n.c.generators.dynamic["p"]["gen"]
        prices = n.c.buses.dynamic["marginal_price"]["elec"]
        expected = (operation * prices).mean() / operation.mean()
        np.testing.assert_allclose(mv.loc["AC"], expected, rtol=self.rtol)

    def test_withdrawing_load_sign(self):
        n = pypsa.Network()
        n.set_snapshots([0, 1])
        n.add("Carrier", "AC")
        n.add("Carrier", "load")
        n.add("Bus", "b", carrier="AC")
        n.add("Load", "l", bus="b", carrier="load", p_set=[10.0, 20.0])
        n.c.loads.dynamic["p"] = n.c.loads.dynamic["p_set"].copy()

        marginal_price = pd.DataFrame({"b": [50.0, 100.0]}, index=n.snapshots)
        marginal_price.columns.name = "name"
        n.c.buses.dynamic["marginal_price"] = marginal_price

        mv = n.statistics.market_value(components="Load", **self.mv_kwargs)

        p_load = np.array([10.0, 20.0])
        price_load = np.array([50.0, 100.0])
        expected = -(p_load * price_load).mean() / p_load.mean()
        np.testing.assert_allclose(mv.loc["load"], expected, rtol=self.rtol)
        assert mv.loc["load"] < 0

    def test_grouped_branches_is_finite(self, ac_dc_network_r):
        n = ac_dc_network_r
        mv = n.statistics.market_value(**self.mv_kwargs)

        assert np.isfinite(mv.loc[("Link", "DC")])
        assert np.isfinite(mv.loc[("Line", "AC")])


class TestStatisticsWithPiecewise:
    """Tests for piecewise variables affecting statistics."""

    @pytest.fixture(scope="class")
    @staticmethod
    def piecewise_network_solved(piecewise_network):
        piecewise_network.optimize(include_objective_constant=False)
        return piecewise_network

    def test_stats_capex(self, piecewise_network_solved):
        """Piecewise capital cost of StorageUnit shows in capex statistic."""
        stat = piecewise_network_solved.stats.capex(groupby=["name"])
        assert stat.loc[("StorageUnit", "storage1")] > 0

    def test_stats_opex(self, piecewise_network_solved):
        """Piecewise marginal cost of Generator shows in opex statistic."""
        stat = piecewise_network_solved.stats.opex(groupby=["name"])
        assert stat.loc[("Generator", "gen0")] > 0

    @staticmethod
    def _process_network(**proc_kwargs):
        n = pypsa.Network()
        n.add("Bus", ["b0", "b1"])
        n.add("Generator", "src", bus="b0", p_nom=100)
        n.add("Load", "load", bus="b1", p_set=50.0)
        n.add("Process", "proc", bus0="b0", bus1="b1", rate0=-1, rate1=1, **proc_kwargs)
        n.optimize()
        return n

    def test_stats_capex_process(self):
        """Piecewise capital cost of Process is written back and shows in capex."""
        n = self._process_network(
            p_nom_extendable=True,
            p_nom_max=100,
            capital_cost=pd.DataFrame(
                {"p_nom": [0.0, 100.0], "capital_cost": [0.5, 1.5]}
            ),
        )
        assert n.stats.capex().sum() == n.objective == 75.0

    def test_stats_opex_process(self):
        """Piecewise marginal cost of Process is written back and shows in opex."""
        n = self._process_network(
            p_nom=100,
            marginal_cost={0.0: 10.0, 0.5: 20.0, 1.0: 40.0},
        )
        assert n.stats.opex().sum() == n.objective == 1000.0

    def test_stats_energy_balance(self, piecewise_network_solved):
        """Piecewise efficiency of Link shows in energy balance statistic."""
        stat = piecewise_network_solved.stats.energy_balance(groupby=["name"])
        assert stat.loc[("Link", "link")] < 0

    def test_stats_withdrawal_supply(self, piecewise_network_solved):
        """Piecewise efficiency of Link shows between supply and withdrawal."""
        supply = piecewise_network_solved.stats.supply(groupby=["name"])
        withdrawal = piecewise_network_solved.stats.withdrawal(groupby=["name"])
        assert supply.loc[("Link", "link")] < withdrawal.loc[("Link", "link")]


class TestPortEfficiency:
    """Tests for port_efficiency (static and dynamic numeric efficiencies)."""

    @pytest.fixture(scope="class")
    @staticmethod
    def base_network():
        idx = pd.Index([0, 1, 2])
        n = pypsa.Network()
        n.set_snapshots(idx)
        n.add("Bus", ["bus0", "bus1", "bus2", "bus3"], carrier="AC")
        n.add("Generator", "gen", bus="bus0", p_nom=100)
        return n

    @pytest.fixture(scope="class", params=["Link", "Process"])
    @staticmethod
    def component(request):
        return request.param

    @pytest.fixture(scope="class")
    @staticmethod
    def eff_param(component):
        if component == "Link":
            return "efficiency"
        if component == "Process":
            return "rate"
        raise ValueError(f"Unexpected component type: {component}")

    @pytest.fixture(scope="class")
    @staticmethod
    def eff1(eff_param, component):
        return f"{eff_param}1" if component == "Process" else eff_param

    @pytest.fixture(scope="class")
    @staticmethod
    def static_link_eff(base_network, eff_param, eff1, component):
        """Minimal network with a multi-port Link and piecewise efficiency."""
        n = base_network.copy()
        n.add(
            component,
            f"{component.lower()}_static",
            bus0="bus0",
            bus1="bus1",
            bus2="bus2",
            **{eff1: 0.8, f"{eff_param}2": 0.5},
        )
        return n

    @pytest.fixture(scope="class")
    @staticmethod
    def dynamic_link_eff(base_network, eff_param, eff1, component):
        """Minimal network with a multi-port Link and piecewise efficiency."""
        n = base_network.copy()
        n.add(
            component,
            f"{component.lower()}_dyn",
            bus0="bus0",
            bus1="bus1",
            bus2="bus2",
            **{
                eff1: pd.Series([0.7, 0.8, 0.9], index=n.snapshots),
                f"{eff_param}2": pd.Series([0.1, 0.2, 0.3], index=n.snapshots),
            },
        )
        return n

    @pytest.fixture(scope="class")
    @staticmethod
    def piecewise_link_eff(base_network, eff1, component):
        """Network with a Link whose efficiency is defined piecewise per breakpoint."""
        n = base_network.copy()
        n.add(
            component,
            f"{component.lower()}_seg",
            bus0="bus0",
            bus1="bus1",
            p_nom=100,
            **{eff1: {0.0: 0.4, 0.5: 0.5, 1.0: 0.6}},
        )
        return n

    @pytest.fixture(scope="class")
    @staticmethod
    def mixed_link_eff(base_network, eff_param, eff1, component):
        """Network with a Link whose efficiency is defined piecewise per breakpoint."""
        n = base_network.copy()
        n.add(
            component,
            f"{component.lower()}_mix",
            bus0="bus0",
            bus1="bus1",
            bus2="bus2",
            bus3="bus3",
            p_nom=100,
            **{
                eff1: 0.5,
                f"{eff_param}2": {0.0: 0.4, 0.5: 0.5, 1.0: 0.6},
                f"{eff_param}3": pd.Series([0.1, 0.2, 0.3], index=n.snapshots),
            },
        )
        return n

    @pytest.fixture(scope="class")
    @staticmethod
    def default_dynamic_eff(mixed_link_eff, component):
        """Return default dynamic efficiency that is generated when a Link port has no dynamic efficiency defined."""
        dyn_eff = pd.DataFrame(
            1.0,
            index=mixed_link_eff.snapshots,
            columns=pd.Index([f"{component.lower()}_mix"], name="name"),
        )
        return dyn_eff

    # --- one-port components ---

    def test_one_port_returns_ones(self, base_network):
        result = port_efficiency(base_network, "Generator", port=0)
        assert (result == 1).all()

    # --- passive branches ---

    def test_passive_branch_port0_returns_minus_ones(self, ac_dc_network):
        result = port_efficiency(ac_dc_network, "Line", port=0)
        assert (result == -1).all()

    def test_passive_branch_port1_returns_ones(self, ac_dc_network):
        result = port_efficiency(ac_dc_network, "Line", port=1)
        assert (result == 1).all()

    # --- Link static efficiency ---

    def test_static_link_port0_returns_minus_ones(self, static_link_eff, component):
        result = port_efficiency(static_link_eff, component, port=0)
        assert (result == -1).all()

    def test_static_link_port1_returns_efficiency(self, static_link_eff, component):
        result = port_efficiency(static_link_eff, component, port=1)
        assert result[f"{component.lower()}_static"] == pytest.approx(0.8)

    def test_static_link_port2_returns_efficiency2(self, static_link_eff, component):
        result = port_efficiency(static_link_eff, component, port=2)
        assert result[f"{component.lower()}_static"] == pytest.approx(0.5)

    # --- Link dynamic efficiency ---

    @pytest.mark.parametrize(
        ("as_xarray", "expected_type"), [(False, pd.DataFrame), (True, xr.DataArray)]
    )
    def test_dynamic_link_port1_return_type(
        self, dynamic_link_eff, component, as_xarray, expected_type
    ):
        result = port_efficiency(
            dynamic_link_eff, component, port=1, dynamic=True, as_xarray=as_xarray
        )
        assert isinstance(result, expected_type)

    @pytest.mark.parametrize("port", [1, 2])
    def test_dynamic_link_port_values(
        self, dynamic_link_eff, component, eff1, eff_param, port
    ):
        result = port_efficiency(dynamic_link_eff, component, port=port, dynamic=True)
        attr = eff1 if port == 1 else f"{eff_param}2"
        expected = dynamic_link_eff.components[component].dynamic[attr]
        pd.testing.assert_frame_equal(result, expected)

    # --- piecewise efficiency is not port_efficiency's concern ---

    def test_piecewise_link_returns_static_fallback(
        self, piecewise_link_eff, component, eff1
    ):
        """port_efficiency ignores piecewise data and returns the static fallback."""
        result = port_efficiency(piecewise_link_eff, component, port=1)
        expected = pd.Series(
            1.0,
            index=piecewise_link_eff.components[component].static.index,
            name=eff1,
        )
        pd.testing.assert_series_equal(result, expected)

    # --- mixed efficiency (parametrized over all combinations) ---

    def test_mixed_link_port0_always_minus_one(self, mixed_link_eff, component):
        result = port_efficiency(mixed_link_eff, component, port=0)
        assert (result == -1).all()

    @pytest.mark.parametrize("dynamic", [True, False])
    def test_mixed_link_port1_static(
        self, mixed_link_eff, default_dynamic_eff, dynamic, component
    ):
        result = port_efficiency(mixed_link_eff, component, port=1, dynamic=dynamic)
        if dynamic:
            pd.testing.assert_frame_equal(result, default_dynamic_eff * 0.5)
        else:
            assert result.item() == 0.5

    def test_mixed_link_port2_static_request(self, mixed_link_eff, component):
        """A piecewise-only port has no scalar static value, so it falls back to one."""
        result = port_efficiency(mixed_link_eff, component, port=2, dynamic=False)
        assert result.item() == 1

    def test_mixed_link_port2_dynamic_request(
        self, mixed_link_eff, default_dynamic_eff, component
    ):
        result = port_efficiency(mixed_link_eff, component, port=2, dynamic=True)
        pd.testing.assert_frame_equal(result, default_dynamic_eff)

    def test_mixed_link_port3_static_request(self, mixed_link_eff, component):
        """A time-varying port returns the weighted mean of its series."""
        result = port_efficiency(mixed_link_eff, component, port=3, dynamic=False)
        assert result.item() == pytest.approx(0.2)

    def test_mixed_link_port3_dynamic_dynamic(
        self, mixed_link_eff, component, eff_param
    ):
        result = port_efficiency(mixed_link_eff, component, port=3, dynamic=True)
        expected = mixed_link_eff.components[component].dynamic[f"{eff_param}3"]
        pd.testing.assert_frame_equal(result, expected)

    @pytest.fixture(scope="class")
    @staticmethod
    def shadowed_link_eff(base_network, eff1, component):
        """Network whose static efficiency is overridden by a later series."""
        n = base_network.copy()
        n.snapshot_weightings.loc[:, "generators"] = [1.0, 1.0, 2.0]
        name = f"{component.lower()}_shadow"
        n.add(component, name, bus0="bus0", bus1="bus1", p_nom=100, **{eff1: 0.5})
        n.c[component].dynamic[eff1] = pd.DataFrame(
            {name: [0.7, 0.8, 0.9]}, index=n.snapshots
        )
        return n

    # Weighted by snapshot_weightings.generators: (0.7 + 0.8 + 2 * 0.9) / 4
    shadowed_mean = 0.825

    def test_shadowed_static_returns_weighted_mean(self, shadowed_link_eff, component):
        result = port_efficiency(shadowed_link_eff, component, port=1)
        assert result.item() == pytest.approx(self.shadowed_mean)

    def test_shadowed_static_xarray_returns_weighted_mean(
        self, shadowed_link_eff, component
    ):
        result = port_efficiency(shadowed_link_eff, component, port=1, as_xarray=True)
        assert result.item() == pytest.approx(self.shadowed_mean)

    def test_shadowed_static_installed_capacity(self, shadowed_link_eff, component):
        result = shadowed_link_eff.statistics.installed_capacity(
            components=component, at_port=1
        )
        assert result.item() == pytest.approx(100 * self.shadowed_mean)


def test_1144():
    """
    See https://github.com/PyPSA/PyPSA/issues/1144.
    """
    n = pypsa.examples.ac_dc_meshed()
    n.c.generators.static["build_year"] = [2020, 2020, 2030, 2030, 2040, 2040]
    n.investment_periods = [2020, 2030, 2040]
    capacity = n.statistics.installed_capacity(components="Generator")
    assert capacity[2020].sum() < capacity[2030].sum() < capacity[2040].sum()


def test_statistics_groupby_time_true():
    """
    See https://github.com/PyPSA/PyPSA/issues/1534.
    """
    n = pypsa.examples.ac_dc_meshed()
    n.optimize()
    result = n.statistics.revenue(groupby_time=True)
    expected = n.statistics.revenue(groupby_time="sum")
    pd.testing.assert_series_equal(result, expected)


def test_installed_capex_honours_cost_attribute():
    n = pypsa.Network()
    n.add("Bus", "b")
    n.add("Generator", "g", bus="b", p_nom=100, capital_cost=10, fom_cost=3)

    default = n.statistics.installed_capex(drop_zero=False)
    fom = n.statistics.installed_capex(cost_attribute="fom_cost", drop_zero=False)
    assert default.sum() == 1000.0
    assert fom.sum() == 300.0
