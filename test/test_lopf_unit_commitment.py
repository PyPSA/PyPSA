# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

from typing import Any

import numpy as np
import pandas as pd
import pytest
from conftest import built_rows
from linopy.testing import assert_linequal
from numpy.testing import assert_array_almost_equal as equal

import pypsa


@pytest.mark.parametrize(
    ("component", "p_attr"), [("Generator", "p"), ("Link", "p0"), ("Process", "p")]
)
@pytest.mark.parametrize("extendable", [False, True], ids=["fixed", "extendable"])
def test_modular_status_max(component, p_attr, extendable):
    n = pypsa.Network(snapshots=range(3))
    n.add("Carrier", "power")
    n.add("Bus", ["input", "output"], carrier="power")
    n.add("Generator", "supply", bus="input", carrier="power", p_nom=200)
    n.add(
        "Generator",
        "backup",
        bus="output",
        carrier="power",
        p_nom=200,
        marginal_cost=100,
    )
    n.add("Load", "load", bus="output", p_set=150)
    buses = (
        {"bus": "output"}
        if component == "Generator"
        else {"bus0": "input", "bus1": "output"}
    )
    n.add(
        component,
        "fleet",
        **buses,
        carrier="power",
        p_nom=0 if extendable else 200,
        p_nom_mod=100,
        build_mode="modular",
        p_nom_extendable=extendable,
        p_nom_max=200,
        committable=True,
        up_time_before=0,
        marginal_cost=1,
        stand_by_cost=10,
        status_max=[np.nan, 1, 0],
    )

    assert n.optimize(solver_name="highs") == ("ok", "optimal")
    c = n.c[component]
    equal(c.dynamic.status["fleet"], [2, 1, 0])
    equal(c.dynamic[p_attr]["fleet"], [150, 100, 0])
    equal(n.c.generators.dynamic.p["backup"], [0, 50, 150])
    assert n.objective == pytest.approx(150 + 100 + 3 * 10 + 200 * 100)


@pytest.mark.parametrize("linearized", [False, True])
def test_static_status_max_only_applies_to_committable_units(linearized):
    n = pypsa.Network(snapshots=range(2))
    n.add("Carrier", "power")
    n.add("Bus", "bus", carrier="power")
    n.add("Load", "load", bus="bus", p_set=120)
    n.add(
        "Generator",
        "offline",
        bus="bus",
        carrier="power",
        p_nom=60,
        marginal_cost=1,
        committable=True,
        status_max=0,
    )
    n.add(
        "Generator",
        "available",
        bus="bus",
        carrier="power",
        p_nom=70,
        marginal_cost=10,
        committable=True,
    )
    n.add(
        "Generator",
        "backup",
        bus="bus",
        carrier="power",
        p_nom=80,
        marginal_cost=100,
        status_max=0,
    )

    assert n.optimize(solver_name="highs", linearized_unit_commitment=linearized) == (
        "ok",
        "optimal",
    )
    equal(n.c.generators.dynamic.status["offline"], [0, 0])
    equal(n.c.generators.dynamic.p["available"], [70, 70])
    equal(n.c.generators.dynamic.p["backup"], [50, 50])


def test_unit_commitment():
    """
    This test is based on https://docs.pypsa.org/latest/examples/unit-commitment/
    and is not very comprehensive.
    """
    n = pypsa.Network()

    snapshots = range(4)

    n.set_snapshots(snapshots)

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        p_nom=10000,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        marginal_cost=70,
        p_min_pu=0.1,
        p_nom=1000,
    )

    n.add("Load", "load", bus="bus", p_set=[4000, 6000, 5000, 800])

    n.optimize()

    expected_status = np.array([[1, 1, 1, 0], [0, 0, 0, 1]], dtype=float).T

    equal(n.c.generators.dynamic.status.values, expected_status)

    expected_dispatch = np.array([[4000, 6000, 5000, 0], [0, 0, 0, 800]], dtype=float).T

    equal(n.c.generators.dynamic.p.values, expected_dispatch)


def test_minimum_up_time():
    """
    This test is based on https://docs.pypsa.org/latest/examples/unit-commitment/
    and is not very comprehensive.
    """
    n = pypsa.Network()

    snapshots = range(4)

    n.set_snapshots(snapshots)

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        p_nom=10000,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        marginal_cost=70,
        p_min_pu=0.1,
        up_time_before=0,
        min_up_time=3,
        p_nom=1000,
    )

    n.add("Load", "load", bus="bus", p_set=[4000, 800, 5000, 3000])

    n.optimize()

    expected_status = np.array([[1, 0, 1, 1], [1, 1, 1, 0]], dtype=float).T

    equal(n.c.generators.dynamic.status.values, expected_status)

    expected_dispatch = np.array(
        [[3900, 0, 4900, 3000], [100, 800, 100, 0]], dtype=float
    ).T

    equal(n.c.generators.dynamic.p.values, expected_dispatch)


@pytest.mark.parametrize("offset", [0, 2], ids=["full", "subset"])
def test_minimum_up_time_up_time_before(offset):
    """
    This test is based on https://docs.pypsa.org/latest/examples/unit-commitment/
    and is not very comprehensive.
    """
    n = pypsa.Network()

    n.set_snapshots(range(-offset, 4))

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        p_nom=10000,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        marginal_cost=70,
        p_min_pu=0.1,
        up_time_before=1,
        min_up_time=4,
        p_nom=1000,
    )

    n.add("Load", "load", bus="bus", p_set=[0] * offset + [4000, 800, 5000, 3000])

    n.optimize(snapshots=range(4))

    expected_status = np.array([[1, 0, 1, 1], [1, 1, 1, 0]], dtype=float).T

    equal(n.c.generators.dynamic.status.iloc[offset:].values, expected_status)

    expected_dispatch = np.array(
        [[3900, 0, 4900, 3000], [100, 800, 100, 0]], dtype=float
    ).T

    equal(n.c.generators.dynamic.p.iloc[offset:].values, expected_dispatch)


def test_minimum_down_time():
    """
    This test is based on https://docs.pypsa.org/latest/examples/unit-commitment/
    and is not very comprehensive.
    """
    n = pypsa.Network()

    n.set_snapshots(range(4))

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        min_down_time=2,
        down_time_before=1,
        p_nom=10000,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        marginal_cost=70,
        p_min_pu=0.1,
        p_nom=4000,
    )

    n.add("Load", "load", bus="bus", p_set=[3000, 800, 3000, 8000])

    n.optimize()

    expected_status = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=float).T

    equal(n.c.generators.dynamic.status.values, expected_status)

    expected_dispatch = np.array([[0, 0, 3000, 8000], [3000, 800, 0, 0]], dtype=float).T

    equal(n.c.generators.dynamic.p.values, expected_dispatch)


@pytest.mark.parametrize("offset", [0, 2], ids=["full", "subset"])
def test_minimum_down_time_up_time_before(offset):
    """
    This test is based on https://docs.pypsa.org/latest/examples/unit-commitment/
    and is not very comprehensive.
    """
    n = pypsa.Network()

    n.set_snapshots(range(-offset, 4))

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        min_down_time=3,
        down_time_before=2,
        up_time_before=0,
        p_nom=10000,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        marginal_cost=70,
        p_min_pu=0.1,
        p_nom=4000,
    )

    n.add("Load", "load", bus="bus", p_set=[0] * offset + [3000, 800, 3000, 8000])

    n.optimize(snapshots=range(4))

    expected_status = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=float).T

    equal(n.c.generators.dynamic.status.iloc[offset:].values, expected_status)

    expected_dispatch = np.array([[0, 0, 3000, 8000], [3000, 800, 0, 0]], dtype=float).T

    equal(n.c.generators.dynamic.p.iloc[offset:].values, expected_dispatch)


def test_start_up_costs():
    n = pypsa.Network()

    n.snapshots = range(4)

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.1,
        up_time_before=0,
        marginal_cost=20,
        start_up_cost=3000,
        p_nom=10000,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        marginal_cost=70,
        p_min_pu=0.0,
        up_time_before=1,
        start_up_cost=1000,
        p_nom=10000,
    )

    n.add("Load", "load", bus="bus", p_set=[4000, 6000, 5000, 800])

    n.optimize()

    assert n.objective == 359000


def test_shut_down_costs():
    n = pypsa.Network()

    n.snapshots = range(4)

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        shut_down_cost=1000,
        p_nom=10000,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        marginal_cost=70,
        shut_down_cost=1000,
        p_min_pu=0.1,
        p_nom=1000,
    )

    n.add("Load", "load", bus="bus", p_set=[4000, 6000, 5000, 800])

    n.optimize()

    assert n.objective == 358000


@pytest.mark.parametrize("cost_attr", ["start_up_cost", "shut_down_cost"])
def test_start_up_and_shut_down_costs_multi_investment_period(cost_attr):
    """Start-up and shut-down costs follow the investment period objective weighting."""
    n = pypsa.Network(snapshots=range(2))
    n.investment_periods = [2020, 2030]
    n.investment_period_weightings["objective"] = [1, 10]

    n.add("Bus", "bus")
    n.add(
        "Generator",
        "committable",
        bus="bus",
        committable=True,
        p_nom=100,
        p_min_pu=0.5,
        up_time_before=0,
        marginal_cost=1,
        **{cost_attr: 1000},
    )
    n.add("Generator", "backup", bus="bus", p_nom=1000, marginal_cost=100)
    n.add(
        "Load",
        "load",
        bus="bus",
        p_set=pd.Series([60.0, 0.0, 60.0, 0.0], index=n.snapshots),
    )

    status, _ = n.optimize(solver_name="highs", multi_investment_periods=True)
    assert status == "ok"

    # Per period the committable generator runs for one snapshot at 60 MW
    # (marginal cost 60) and changes state once (cost 1000). Periods are
    # weighted 1 and 10: (60 + 1000) * (1 + 10) = 11660.
    expected_status = pd.Series(
        [1.0, 0.0, 1.0, 0.0], index=n.snapshots, name="committable"
    )
    pd.testing.assert_series_equal(
        n.c.generators.dynamic.status["committable"],
        expected_status,
        check_dtype=False,
        check_index_type=False,
    )
    assert n.objective == pytest.approx(11660)


def test_unit_commitment_rolling_horizon():
    n = pypsa.Network()
    n.snapshots = range(7)

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.1,
        up_time_before=1,
        marginal_cost=20,
        min_up_time=2,
        min_down_time=2,
        start_up_cost=10000,
        p_nom=10000,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        marginal_cost=70,
        p_min_pu=0.01,
        start_up_cost=100,
        up_time_before=0,
        p_nom=10000,
    )
    n.add("Load", "load", bus="bus", p_set=[4000, 6000, 800, 5000, 3000, 950, 800])

    n.optimize(snapshots=[0, 1, 2])
    n.optimize(snapshots=[2, 3, 4])
    n.optimize(snapshots=[4, 5, 6])

    expected_status = np.array(
        [[1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1, 1]], dtype=float
    ).T
    equal(n.c.generators.dynamic.status.values, expected_status)

    expected_dispatch = np.array(
        [[4000, 6000, 0, 0, 0, 0, 0], [0, 0, 800, 5000, 3000, 950, 800]]
    ).T

    equal(n.c.generators.dynamic.p.values, expected_dispatch)


def test_linearized_unit_commitment():
    n = pypsa.Network()
    n.snapshots = pd.date_range("2022-01-01", "2022-02-09", freq="D")

    load = np.zeros(len(n.snapshots))
    load[:5] = 5
    load[5:10] = 6
    load[10:15] = 8
    load[15:20] = 10
    load[20:30] = 7
    load[30:40] = 6
    load *= 100

    n.add("Bus", "bus")

    for seed, i in enumerate(range(40), start=1):
        rng = np.random.default_rng(seed)  # Create a random number generator
        p_min_pu = rng.integers(1, 5) / 10
        marginal_cost = rng.integers(1, 11) * 10
        min_up_time = rng.integers(0, 6)
        min_down_time = rng.integers(0, 6)
        p_nom = rng.integers(1, 10) * 5
        start_up_cost = rng.integers(1, 5) * 100

        # the constraint tightening proposed in Baldick et al. depends on start_up_cost
        # and shut_down_cost being equal therefore, we force them to be equal for first
        # 20 generators
        shut_down_cost = rng.integers(1, 5) * 100 if i >= 20 else start_up_cost

        n.add(
            "Generator",
            f"{i}",
            bus="bus",
            committable=True,
            up_time_before=0,
            p_min_pu=p_min_pu,
            marginal_cost=marginal_cost,
            min_up_time=min_up_time,
            min_down_time=min_down_time,
            p_nom=p_nom,
            start_up_cost=start_up_cost,
            shut_down_cost=shut_down_cost,
        )
    n.add("Load", "load", bus="bus", p_set=load)

    n.optimize(linearized_unit_commitment=True)

    MILP_objective = 1241100
    assert round(n.objective / MILP_objective, 2) == 1


def test_linearized_unit_commitment_committable_extendable():
    # linearized relaxation must not exclude the integer optimum for a
    # committable extendable generator
    n = pypsa.Network()
    n.set_snapshots([0, 1, 2, 3])
    n.add("Bus", "hub")
    n.add(
        "Generator",
        "flex",
        bus="hub",
        committable=True,
        p_nom_extendable=True,
        p_min_pu=0.4,
        p_nom_max=100.0,
        marginal_cost=40.0,
        capital_cost=100.0,
    )
    n.add(
        "Generator",
        "peak",
        bus="hub",
        p_nom_extendable=True,
        p_nom_max=100.0,
        marginal_cost=120.0,
        capital_cost=50.0,
    )
    n.add("Load", "demand", bus="hub", p_set=[75, 30, 75, 0])

    n.optimize()
    integer_objective = n.objective

    n.optimize(linearized_unit_commitment=True)
    assert n.objective == pytest.approx(integer_objective)


def test_link_unit_commitment():
    n = pypsa.Network()

    snapshots = range(4)

    n.set_snapshots(snapshots)

    n.add("Bus", ["gas", "electricity"])

    n.add("Generator", "gas", bus="gas", marginal_cost=10, p_nom=20000)

    n.add(
        "Link",
        "OCGT",
        bus0="gas",
        bus1="electricity",
        committable=True,
        p_min_pu=0.1,
        efficiency=0.5,
        up_time_before=0,
        min_up_time=3,
        start_up_cost=3333,
        p_nom=12000,
    )

    n.add(
        "Generator",
        "wind",
        bus="electricity",
        p_nom=800,
    )

    n.add("Load", "load", bus="electricity", p_set=[4000, 6000, 800, 5000])

    n.optimize()

    expected_status = [1.0, 1.0, 1.0, 1.0]

    equal(n.c.links.dynamic.status["OCGT"].values, expected_status)

    expected_dispatch = [3200.0, 5200.0, 600.0, 4200.0]

    equal(-n.c.links.dynamic.p1["OCGT"].values, expected_dispatch)

    assert round(n.objective, 1) == 267333.0


def test_link_ramp_limits():
    """
    Test that ramp limits work for Links.
    """
    n = pypsa.Network()

    snapshots = range(6)
    n.set_snapshots(snapshots)

    n.add("Bus", ["gas", "electricity"])

    n.add("Generator", "gas", bus="gas", marginal_cost=10, p_nom=20000)

    n.add(
        "Link",
        "OCGT",
        bus0="gas",
        bus1="electricity",
        p_min_pu=0.1,
        efficiency=0.5,
        p_nom=10000,
        ramp_limit_up=0.3,  # 30% of p_nom per timestep = 3000 MW
        ramp_limit_down=0.4,  # 40% of p_nom per timestep = 4000 MW
        marginal_cost=20,
    )

    n.add("Generator", "backup", bus="electricity", marginal_cost=100, p_nom=10000)

    # Varying load to induce ramping
    n.add("Load", "load", bus="electricity", p_set=[2000, 7000, 1500, 5500, 5000, 2500])

    n.optimize()

    # Check that ramp limits are respected
    # For Links, use p0 (the power at bus0) which is the optimization variable
    p_diff = n.c.links.dynamic.p0["OCGT"].diff()
    max_ramp_up = 0.3 * 10000  # 3000 MW
    max_ramp_down = 0.4 * 10000  # 4000 MW

    # Check ramp up (positive changes)
    ramp_ups = p_diff[p_diff > 0]
    if not ramp_ups.empty:
        assert ramp_ups.max() <= max_ramp_up + 1e-4, (
            f"Ramp up limit violated: {ramp_ups.max()} > {max_ramp_up}"
        )

    # Check ramp down (negative changes)
    ramp_downs = p_diff[p_diff < 0].abs()
    if not ramp_downs.empty:
        assert ramp_downs.max() <= max_ramp_down + 1e-4, (
            f"Ramp down limit violated: {ramp_downs.max()} > {max_ramp_down}"
        )


def test_link_ramp_limits_rolling_horizon():
    """
    Test that ramp limits work for Links in rolling horizon optimization.
    This specifically tests the historical data retrieval for p0 in Links
    when sns[0] != n.snapshots[0].
    """
    n = pypsa.Network()

    snapshots = range(12)
    n.set_snapshots(snapshots)

    n.add("Bus", ["gas", "electricity"])

    n.add("Generator", "gas", bus="gas", marginal_cost=10, p_nom=20000)

    n.add(
        "Link",
        "OCGT",
        bus0="gas",
        bus1="electricity",
        p_min_pu=0.1,
        efficiency=0.5,
        p_nom=10000,
        ramp_limit_up=0.3,  # 30% of p_nom per timestep = 3000 MW
        ramp_limit_down=0.4,  # 40% of p_nom per timestep = 4000 MW
        marginal_cost=20,
    )

    n.add("Generator", "backup", bus="electricity", marginal_cost=100, p_nom=10000)

    # Varying load to induce ramping with jumps > ramp limits (3000 up, 4000 down)
    n.add(
        "Load",
        "load",
        bus="electricity",
        p_set=[2000, 6000, 1000, 5500, 9000, 3000, 7500, 2500, 7000, 1500, 6000, 2000],
    )

    n.optimize.optimize_with_rolling_horizon(horizon=4, overlap=1)

    # Check that ramp limits are respected across all snapshots
    # For Links, use p0 (the power at bus0)
    p_diff = n.c.links.dynamic.p0["OCGT"].diff()
    max_ramp_up = 0.3 * 10000  # 3000 MW
    max_ramp_down = 0.4 * 10000  # 4000 MW

    # Check ramp up (positive changes)
    ramp_ups = p_diff[p_diff > 0]
    if not ramp_ups.empty:
        assert ramp_ups.max() <= max_ramp_up + 1e-4, (
            f"Ramp up limit violated: {ramp_ups.max()} > {max_ramp_up}"
        )

    # Check ramp down (negative changes)
    ramp_downs = p_diff[p_diff < 0].abs()
    if not ramp_downs.empty:
        assert ramp_downs.max() <= max_ramp_down + 1e-4, (
            f"Ramp down limit violated: {ramp_downs.max()} > {max_ramp_down}"
        )


def test_dynamic_ramp_rates():
    """
    This test checks that dynamic ramp rates are correctly applied when
    considering a unit outage represented by p_max_pu.
    """
    n = pypsa.Network()

    snapshots = range(15)
    n.set_snapshots(snapshots)
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=100)

    # vary marginal price of gen1 to induce ramping
    gen1_marginal = pd.Series(100, index=n.snapshots)
    gen1_marginal[[4, 5, 6, 10, 11, 12]] = 200

    static_ramp_up = 0.8
    static_ramp_down = 1
    p_max_pu = pd.Series(1, index=n.snapshots).astype(float)
    p_max_pu.loc[n.snapshots[0:6]] = 0.5  # 50% capacity outage for 6 periods

    n.add(
        "Generator",
        "gen1",
        bus="bus",
        p_nom=100,
        p_max_pu=p_max_pu,
        ramp_limit_up=static_ramp_up * p_max_pu,
        ramp_limit_down=static_ramp_down * p_max_pu,
        marginal_cost=gen1_marginal,
    )

    n.add("Generator", "gen2", bus="bus", p_nom=100, marginal_cost=150)

    n.optimize()

    assert (n.c.generators.dynamic.p.diff().loc[0:6, "gen1"]).max() <= 0.5 * 80
    assert (n.c.generators.dynamic.p.diff().loc[0:6, "gen1"]).min() >= -0.5 * 100
    assert (n.c.generators.dynamic.p.diff().loc[6:, "gen1"]).max() <= 80
    assert (n.c.generators.dynamic.p.diff().loc[6:, "gen1"]).min() >= -100


@pytest.mark.parametrize("direction", ["up", "down"])
def test_generator_ramp_constraints_unsorted_names(direction):
    """
    See https://github.com/PyPSA/PyPSA/issues/1675

    With one fixed and one extendable generator on the same component,
    a non-alphabetical insertion order used to leak the extendable's
    p_nom variable into the fixed generator's ramp constraint.
    """
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2025-01-01", periods=3, freq="h"))

    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=100)

    # Fixed generator's name sorts AFTER the extendable's; this ordering
    # is what triggered the bug.
    n.add(
        "Generator",
        "fixed_lignite",
        bus="bus",
        p_nom=944,
        marginal_cost=30,
        **{f"ramp_limit_{direction}": 0.04},
    )
    n.add(
        "Generator",
        "ext_gas",
        bus="bus",
        p_nom_extendable=True,
        marginal_cost=95,
        capital_cost=52_000,
    )

    n.optimize.create_model()

    con = n.model.constraints[f"generators_ramp_limit_{direction}"]
    p_nom_ext_label = int(
        n.model.variables["generators_p_nom"].labels.sel(name="ext_gas")
    )
    vars_for_fixed = con.vars.sel(name="fixed_lignite").values
    assert (vars_for_fixed != p_nom_ext_label).all(), (
        f"ramp_{direction} for 'fixed_lignite' references the extendable's "
        f"p_nom variable (issue #1675)"
    )


@pytest.mark.parametrize("direction", ["up", "down"])
def test_generator_ramp_constraints_mask_nan(direction):
    """
    See https://github.com/PyPSA/PyPSA/issues/1493
    """
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2025-01-01", periods=2, freq="h"))

    n.add("Bus", "bus")
    # Add load with sudden change to trigger ramping up/down
    p_set = [0.0, 50.0] if direction == "up" else [50.0, 10.0]
    n.add(
        "Load",
        "load",
        bus="bus",
        p_set=pd.Series(p_set, index=n.snapshots),
    )

    ramp_kw = {f"ramp_limit_{direction}": 0.5}

    # Generator with ramp limits
    n.add(
        "Generator",
        "gen_limited",
        bus="bus",
        p_nom=10,
        marginal_cost=1,
        **ramp_kw,
    )

    # Generator without ramp limits
    n.add(
        "Generator",
        "gen_unlimited",
        bus="bus",
        p_nom=1000,
        marginal_cost=10,
    )

    n.optimize(solver_name="highs")

    # Check labels to see which generators have active ramp constraints applied
    # Generator with undefined ramp limits should have label -1 (no constraint)
    # Limited generators should not have label -1 except for the very first snapshot
    key = f"generators_ramp_limit_{direction}"
    constraints = n.model.constraints[key]
    labels_gen_limited = constraints.labels.sel(
        name="gen_limited", scenario="base"
    ).to_pandas()
    assert (labels_gen_limited.loc[n.snapshots[1:]] != -1).all(), (
        f"ramp_{direction} constraint should be active for 'gen_limited'."
    )

    labels_gen_unlimited = constraints.labels.reindex(
        name=["gen_unlimited"], fill_value=-1
    )
    assert (labels_gen_unlimited == -1).all(), (
        f"ramp_{direction} constraint should have no row for 'gen_unlimited'."
    )


@pytest.mark.parametrize("direction", ["up", "down"])
def test_link_ramp_constraints_mask_nan(direction):
    """
    See https://github.com/PyPSA/PyPSA/issues/1493
    """
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2025-01-01", periods=2, freq="h"))

    n.add("Bus", "bus0")
    n.add("Bus", "bus1")

    # Add load with sudden change to trigger ramping up/down
    p_set = [0.0, 50.0] if direction == "up" else [50.0, 10.0]
    n.add(
        "Load",
        "load",
        bus="bus1",
        p_set=pd.Series(p_set, index=n.snapshots),
    )

    ramp_kw = {
        f"ramp_limit_{direction}": 0.5,
    }

    # Link with ramp limits
    n.add(
        "Link",
        "link_limited",
        bus0="bus0",
        bus1="bus1",
        p_nom=10,
        efficiency=1.0,
        marginal_cost=1,
        **ramp_kw,
    )

    # Link without ramp limits
    n.add(
        "Link",
        "link_unlimited",
        bus0="bus0",
        bus1="bus1",
        p_nom=1000,
        efficiency=1.0,
        marginal_cost=10,
    )

    n.add(
        "Generator",
        "generator",
        bus="bus0",
        p_nom=1000,
        marginal_cost=0.0,
    )

    n.optimize(solver_name="highs")

    # Check labels to see which links have active ramp constraints applied
    # Link with undefined ramp limits should have label -1 (no constraint)
    key = f"links_ramp_limit_{direction}"
    constraints = n.model.constraints[key]
    labels_link_limited = constraints.labels.sel(
        name="link_limited", scenario="base"
    ).to_pandas()
    assert (labels_link_limited.loc[n.snapshots[1:]] != -1).all(), (
        f"ramp_{direction} constraint should be active for 'link_limited'."
    )

    labels_link_unlimited = constraints.labels.reindex(
        name=["link_unlimited"], fill_value=-1
    )
    assert (labels_link_unlimited == -1).all(), (
        f"ramp_{direction} constraint should have no row for 'link_unlimited'."
    )


def test_dynamic_start_up_rates_for_commitables():
    """
    This test checks that start up ramp rate constraints within unit commitment functionality runs through and is considered correctly.
    """
    n = pypsa.Network()

    snapshots = range(15)
    n.set_snapshots(snapshots)
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=100)

    # vary marginal price of gen1 to induce ramping
    gen1_marginal = pd.Series(100, index=n.snapshots)
    gen1_marginal[[4, 5, 6, 10, 11, 12]] = 200

    n.add(
        "Generator",
        "gen1",
        bus="bus",
        p_nom=100,
        committable=True,
        p_min_pu=0.3,
        p_max_pu=1,
        ramp_limit_up=1,
        ramp_limit_start_up=0.3,
        ramp_limit_shut_down=1,
        start_up_cost=10,
        shut_down_cost=10,
        marginal_cost=gen1_marginal,
    )

    n.add("Generator", "gen2", bus="bus", p_nom=100, marginal_cost=150)

    status, _ = n.optimize(snapshots=n.snapshots)

    assert status == "ok"

    # Check that ramp_limit_start_up constraint is respected
    gen1_status = n.c.generators.dynamic.status["gen1"]
    gen1_p = n.c.generators.dynamic.p["gen1"]

    # Find startup events (status changes from 0 to 1)
    startup_snapshots = gen1_status[
        (gen1_status == 1) & (gen1_status.shift(1) == 0)
    ].index

    for snapshot in startup_snapshots:
        expected_max_startup = 0.3 * 100  # ramp_limit_start_up * p_nom
        assert gen1_p[snapshot] <= expected_max_startup, (
            f"Startup ramp limit violated at snapshot {snapshot}: {gen1_p[snapshot]} > {expected_max_startup}"
        )


def test_time_varying_start_up_shut_down_ramp_limits():
    """
    Time-varying ramp_limit_start_up and ramp_limit_shut_down are respected
    per snapshot. Each start-up and shut-down snapshot has a different limit,
    so a misaligned or static selection would dispatch differently.
    """
    n = pypsa.Network()
    n.set_snapshots(range(15))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=100)

    # vary marginal cost of gen1 to induce start-ups and shut-downs
    gen1_marginal = pd.Series(100, index=n.snapshots)
    gen1_marginal[[4, 5, 6, 10, 11, 12]] = 400

    # gen1 starts up at snapshots 7 and 13 and shuts down at 4 and 10
    ramp_start_up = pd.Series(1.0, index=n.snapshots)
    ramp_start_up[7] = 0.3
    ramp_start_up[13] = 0.5
    ramp_shut_down = pd.Series(1.0, index=n.snapshots)
    ramp_shut_down[4] = 0.35
    ramp_shut_down[10] = 0.6

    n.add(
        "Generator",
        "gen1",
        bus="bus",
        p_nom=100,
        committable=True,
        p_min_pu=0.3,
        p_max_pu=1,
        ramp_limit_up=1,
        ramp_limit_down=1,
        ramp_limit_start_up=ramp_start_up,
        ramp_limit_shut_down=ramp_shut_down,
        start_up_cost=10,
        shut_down_cost=10,
        marginal_cost=gen1_marginal,
    )
    n.add("Generator", "gen2", bus="bus", p_nom=100, marginal_cost=150)

    status, _ = n.optimize()
    assert status == "ok"

    gen1_status = n.c.generators.dynamic.status["gen1"]
    gen1_p = n.c.generators.dynamic.p["gen1"]

    # the unit is off while gen2 is cheaper
    assert (gen1_status[[4, 5, 6, 10, 11, 12]] == 0).all()

    # dispatch in the snapshot before a shut-down is capped by the
    # shut-down limit of the shut-down snapshot
    assert gen1_p[3] == pytest.approx(0.35 * 100)
    assert gen1_p[9] == pytest.approx(0.6 * 100)

    # dispatch in a start-up snapshot is capped by that snapshot's
    # start-up limit
    assert gen1_p[7] == pytest.approx(0.3 * 100)
    assert gen1_p[13] == pytest.approx(0.5 * 100)


def test_ramp_limits_multi_investment_period():
    n = pypsa.Network()
    sns = pd.date_range("2025-01-01", periods=5, freq="h").append(
        pd.date_range("2026-01-01", periods=5, freq="h")
    )
    n.set_snapshots(pd.MultiIndex.from_arrays([sns.year, sns]))
    n.investment_periods = [2025, 2026]
    n.investment_period_weightings["years"] = 5

    n.add("Bus", "bus")
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom_extendable=True,
        ramp_limit_up=0.5,
        marginal_cost=10,
    )
    n.add("Load", "load", bus="bus", p_set=100)

    status, _ = n.optimize()
    assert status == "ok"


def test_committable_start_up_only_ramp_limit():
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.add("Bus", "bus")

    load_profile = [0, 50, 100, 100, 50, 0]
    n.add("Load", "load", bus="bus", p_set=load_profile)

    n.add(
        "Generator",
        "gen_commit",
        bus="bus",
        p_nom=100,
        committable=True,
        p_min_pu=0.1,
        ramp_limit_start_up=0.4,
        marginal_cost=10,
    )
    n.add("Generator", "gen_backup", bus="bus", p_nom=200, marginal_cost=100)

    status, _ = n.optimize()
    assert status == "ok"

    gen_status = n.c.generators.dynamic.status["gen_commit"]
    gen_p = n.c.generators.dynamic.p["gen_commit"]
    startup_snapshots = gen_status[(gen_status == 1) & (gen_status.shift(1) == 0)].index

    for snapshot in startup_snapshots:
        expected_max = 0.4 * 100
        assert gen_p[snapshot] <= expected_max + 1e-5


def test_committable_shut_down_only_ramp_limit():
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.add("Bus", "bus")

    load_profile = [100, 100, 50, 20, 10, 0]
    n.add("Load", "load", bus="bus", p_set=load_profile)

    n.add(
        "Generator",
        "gen_commit",
        bus="bus",
        p_nom=100,
        committable=True,
        p_min_pu=0.1,
        up_time_before=1,
        ramp_limit_shut_down=0.3,
        marginal_cost=10,
    )
    n.add("Generator", "gen_backup", bus="bus", p_nom=200, marginal_cost=100)

    status, _ = n.optimize()
    assert status == "ok"

    gen_status = n.c.generators.dynamic.status["gen_commit"]
    gen_p = n.c.generators.dynamic.p["gen_commit"]
    shutdown_snapshots = gen_status[
        (gen_status == 0) & (gen_status.shift(1) == 1)
    ].index

    for snapshot in shutdown_snapshots:
        prev_snapshot = snapshot - 1
        if prev_snapshot >= 0:
            expected_max_prev = 0.3 * 100
            assert gen_p[prev_snapshot] <= expected_max_prev + 1e-5


def test_committable_ramp_limits_multi_investment_period():
    n = pypsa.Network()
    sns = pd.date_range("2025-01-01", periods=5, freq="h").append(
        pd.date_range("2026-01-01", periods=5, freq="h")
    )
    n.set_snapshots(pd.MultiIndex.from_arrays([sns.year, sns]))
    n.investment_periods = [2025, 2026]
    n.investment_period_weightings["years"] = 5

    n.add("Bus", "bus")

    load_profile = [50, 80, 100, 80, 50, 50, 80, 100, 80, 50]
    n.add("Load", "load", bus="bus", p_set=load_profile)

    n.add(
        "Generator",
        "gen_commit",
        bus="bus",
        p_nom=100,
        committable=True,
        p_min_pu=0.3,
        ramp_limit_up=0.5,
        ramp_limit_start_up=0.4,
        ramp_limit_down=0.5,
        ramp_limit_shut_down=0.3,
        marginal_cost=10,
    )
    n.add("Generator", "gen_backup", bus="bus", p_nom=200, marginal_cost=100)

    status, _ = n.optimize()
    assert status == "ok"

    gen_p = n.c.generators.dynamic.p["gen_commit"]
    gen_status = n.c.generators.dynamic.status["gen_commit"]

    for i in range(1, len(n.snapshots)):
        curr_sns = n.snapshots[i]
        prev_sns = n.snapshots[i - 1]
        curr_status = gen_status[curr_sns]
        prev_status = gen_status[prev_sns]
        curr_p = gen_p[curr_sns]
        prev_p = gen_p[prev_sns]

        if curr_status == 1 and prev_status == 1:
            assert curr_p - prev_p <= 0.5 * 100 + 1e-5
            assert prev_p - curr_p <= 0.5 * 100 + 1e-5


def test_ramp_limit_start_up_binary_uc():
    """
    Test that ramp_limit_start_up parameter works correctly in binary unit commitment.
    """
    n = pypsa.Network()
    n.set_snapshots(range(4))

    n.add("Bus", ["gas", "electricity"])
    n.add("Generator", "gas", bus="gas", marginal_cost=10, p_nom=20000)

    # Committable link with ramp_limit_start_up set, but ramp_limit_up is NaN
    n.add(
        "Link",
        "OCGT",
        bus0="gas",
        bus1="electricity",
        committable=True,
        p_min_pu=0.1,
        efficiency=0.5,
        ramp_limit_start_up=0.4,  # 40% of p_nom on start-up
        p_nom=10000,
        up_time_before=0,  # Starts from OFF state
        start_up_cost=3333,
    )

    # Backstop generator to ensure feasibility
    n.add(
        "Generator",
        "expensive_backstop",
        bus="electricity",
        p_nom=5000,
        marginal_cost=1e5,
    )

    n.add("Load", "load", bus="electricity", p_set=[4000, 5000, 2000, 5000])

    status, condition = n.optimize()

    assert status == "ok", f"Optimization failed with status {status}"

    # Get the link output (convert p1 to positive power output)
    link_output = -n.c.links.dynamic.p1.loc[:, "OCGT"].values

    # Expected ramp limit on start-up: 0.4 * 10000 = 4000 MW
    max_start_up_output = 0.4 * 10000

    # First snapshot: unit starts from OFF, should respect ramp_limit_start_up
    assert link_output[0] <= max_start_up_output * 1.01, (
        f"First snapshot output {link_output[0]} exceeds start-up ramp limit {max_start_up_output}"
    )

    # Verify unit is committed (status = 1)
    assert n.c.links.dynamic.status.loc[0, "OCGT"] == 1, (
        "Link should be committed at first snapshot"
    )

    # Verify start_up variable catches the start-up event
    assert n.c.links.dynamic.start_up.loc[0, "OCGT"] == 1, (
        "Link should show start-up at first snapshot"
    )


def test_infeasible_start_up_limit():
    """Test that introduction of infeasible start-up limit results in infeasible solution"""
    n = pypsa.Network()

    snapshots = range(4)

    n.set_snapshots(snapshots)

    n.add("Bus", ["gas", "electricity"])

    n.add("Generator", "gas", bus="gas", marginal_cost=10, p_nom=20000)

    n.add(
        "Link",
        "OCGT",
        bus0="gas",
        bus1="electricity",
        committable=True,
        p_min_pu=0.1,
        efficiency=0.5,
        min_up_time=3,
        start_up_cost=3333,
        p_nom=12000,
        up_time_before=0,
    )

    n.add(
        "Generator",
        "wind",
        bus="electricity",
        p_nom=800,
    )

    n.add("Load", "load", bus="electricity", p_set=[4000, 6000, 800, 5000])

    status, condition = n.optimize()
    assert status == "ok"

    n.c.links.static.loc["OCGT", "ramp_limit_start_up"] = 0.01

    status, condition = n.optimize()
    assert status == "warning"
    assert condition == "infeasible"


def test_ramp_limit_shut_down_binary_uc():
    """
    Test that ramp_limit_shut_down parameter works correctly in binary unit commitment (excluding first period as special case).
    """
    n = pypsa.Network()
    snapshots = range(4)
    n.set_snapshots(snapshots)

    n.add("Bus", ["gas", "electricity"])
    n.add("Generator", "gas", bus="gas", marginal_cost=10, p_nom=20000)

    n.add(
        "Link",
        "OCGT",
        bus0="gas",
        bus1="electricity",
        committable=True,
        p_min_pu=0.1,
        efficiency=0.5,
        ramp_limit_start_up=0.4,
        start_up_cost=3333,
        p_nom=10000,
        status=1,
        ramp_limit_shut_down=0.1,  # 10% of p_nom on shut-down
    )

    n.add(
        "Generator",
        "expensive_backstop",
        bus="electricity",
        p_nom=5000,
        marginal_cost=1e5,
    )

    n.add(
        "Generator",
        "slack_dump",
        bus="electricity",
        p_nom=20000,
        marginal_cost=1e6,
        sign=-1,
    )

    n.add("Load", "load", bus="electricity", p_set=[4000, 5000, 2000, 0])

    status, condition = n.optimize()

    assert status == "ok", f"Optimization failed with status {status}"

    # Get generator outputs
    gas_output = n.c.generators.dynamic.p.loc[:, "gas"].values
    backstop_output = n.c.generators.dynamic.p.loc[:, "expensive_backstop"].values

    # Expected pattern based on ramp_limit_shut_down constraint
    # Snapshot 0: 9000.0 MW (gas), 0.0 MW (backstop), 500.0 MW (slack)
    # Snapshot 1: 10000.0 MW (gas), 0.0 MW (backstop), 0.0 MW (slack)
    # Snapshot 2: 1000.0 MW (gas), 1500.0 MW (backstop), 0.0 MW (slack)
    # Snapshot 3: 0.0 MW (gas), 0.0 MW (backstop), 0.0 MW (slack)

    assert abs(gas_output[1] - 10000.0) < 1e-3, (
        f"Snapshot 1: Expected gas output 10000.0, got {gas_output[1]}"
    )
    assert abs(backstop_output[1] - 0.0) < 1e-3, (
        f"Snapshot 1: Expected backstop output 0.0, got {backstop_output[1]}"
    )

    assert abs(gas_output[2] - 1000.0) < 1e-3, (
        f"Snapshot 2: Expected gas output 1000.0, got {gas_output[2]}"
    )
    assert abs(backstop_output[2] - 1500.0) < 1e-3, (
        f"Snapshot 2: Expected backstop output 1500.0, got {backstop_output[2]}"
    )

    assert abs(gas_output[3] - 0.0) < 1e-3, (
        f"Snapshot 3: Expected gas output 0.0, got {gas_output[3]}"
    )
    assert abs(backstop_output[3] - 0.0) < 1e-3, (
        f"Snapshot 3: Expected backstop output 0.0, got {backstop_output[3]}"
    )


def test_ramp_limit_shut_down_first_snapshot_with_slack():
    """
    Test that ramp_limit_down and ramp_limit_shut_down constrain dispatch
    at snapshot 0 when unit starts ON at full capacity with zero demand.
    """
    n = pypsa.Network()
    n.set_snapshots(range(4))

    n.add("Bus", ["gas", "electricity"])
    n.add("Generator", "gas", bus="gas", marginal_cost=10, p_nom=20000)

    n.add(
        "Link",
        "OCGT",
        bus0="gas",
        bus1="electricity",
        committable=True,
        p_min_pu=0.1,
        efficiency=0.5,
        ramp_limit_start_up=0.4,
        start_up_cost=3333,
        p_nom=10000,
        p_init=10000,
        ramp_limit_down=0.1,
        ramp_limit_shut_down=0.1,
    )

    n.add(
        "Generator",
        "expensive_backstop",
        bus="electricity",
        p_nom=5000,
        marginal_cost=1e5,
    )
    n.add(
        "Generator",
        "slack_dump",
        bus="electricity",
        p_nom=20000,
        marginal_cost=1e6,
        sign=-1,
    )
    n.add("Load", "load", bus="electricity", p_set=[0, 5000, 2000, 0])

    status, condition = n.optimize()

    assert status == "ok", f"Optimization failed with status {status}"

    gas_output = n.c.generators.dynamic.p.loc[:, "gas"].values
    slack_output = n.c.generators.dynamic.p.loc[:, "slack_dump"].values

    assert abs(gas_output[0] - 9000.0) < 1e-3, (
        f"Snapshot 0: Expected gas output 9000.0, got {gas_output[0]}"
    )
    assert abs(slack_output[0] - 4500.0) < 1e-3, (
        f"Snapshot 0: Expected slack output 4500.0, got {slack_output[0]}"
    )


@pytest.mark.parametrize(
    "generator_kwargs",
    [
        {},
        {"p_nom_extendable": True, "p_nom_mod": 50, "build_mode": "modular"},
        {"ramp_limit_up": 0.5},
    ],
    ids=["fixed", "extendable-modular", "ramp-limited"],
)
@pytest.mark.parametrize("committable", [False, True], ids=["sole", "alongside-active"])
def test_inactive_committable_generator(generator_kwargs, committable):
    """Inactive committables get no status variable, so must not be constrained."""
    n = pypsa.Network(snapshots=range(2))
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "active",
        bus="bus",
        p_nom=100,
        marginal_cost=50,
        committable=committable,
        **(generator_kwargs if committable else {}),
    )
    n.add(
        "Generator",
        "inactive",
        bus="bus",
        p_nom=100,
        committable=True,
        active=False,
        marginal_cost=60,
        **generator_kwargs,
    )
    n.add("Load", "load", bus="bus", p_set=50)

    n.optimize.create_model(include_objective_constant=False)

    if committable:
        assert (
            "inactive"
            not in n.model.variables["generators_status_strict"].indexes["name"]
        )
    else:
        assert "generators_status_strict" not in n.model.variables


def test_inactive_committable_generator_multi_investment():
    """Narrowing to active assets must not drop assets active in only some periods."""
    n = pypsa.Network(snapshots=range(2))
    n.investment_periods = [2020, 2030]
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "active",
        bus="bus",
        p_nom=100,
        marginal_cost=50,
        committable=True,
        ramp_limit_up=0.5,
    )
    n.add(
        "Generator",
        "later",
        bus="bus",
        p_nom=100,
        marginal_cost=70,
        committable=True,
        ramp_limit_up=0.5,
        build_year=2030,
        lifetime=20,
    )
    n.add(
        "Generator",
        "inactive",
        bus="bus",
        p_nom=100,
        marginal_cost=60,
        committable=True,
        active=False,
    )
    n.add("Load", "load", bus="bus", p_set=50)

    n.optimize.create_model(
        include_objective_constant=False, multi_investment_periods=True
    )

    names = n.model.variables["generators_status_strict"].indexes["name"]
    assert "inactive" not in names
    assert "later" in names


def test_inactive_asset_with_modular_committable_ramp():
    """Ramp limits on a modular extendable committable, alongside any inactive asset."""
    n = pypsa.Network(snapshots=range(3))
    n.add("Bus", "bus")
    n.add("Generator", "backup", bus="bus", p_nom=500, marginal_cost=200)
    n.add(
        "Generator",
        "com_mod_ext",
        bus="bus",
        p_nom_extendable=True,
        p_nom_mod=50,
        build_mode="modular",
        p_nom_max=200,
        committable=True,
        marginal_cost=12,
        ramp_limit_up=0.5,
    )
    n.add("Generator", "inactive", bus="bus", p_nom=100, active=False, marginal_cost=99)
    n.add("Load", "load", bus="bus", p_set=120)

    n.optimize.create_model(include_objective_constant=False)

    ramp_up = n.model.constraints["generators_ramp_limit_up"]
    assert "inactive" not in ramp_up.indexes["name"]


def test_modular_committable_ramp_across_windows():
    """A later window ramps from the modules the earlier window left on, not from all installed."""
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", "bus")
    n.add("Generator", "backup", bus="bus", p_nom=500, marginal_cost=200)
    n.add(
        "Generator",
        "com_mod",
        bus="bus",
        p_nom=400,
        p_nom_mod=100,
        build_mode="modular",
        committable=True,
        marginal_cost=10,
        start_up_cost=1000,
        ramp_limit_up=0.2,
        up_time_before=0,
    )
    n.add("Load", "load", bus="bus", p_set=100)

    n.optimize(snapshots=[0, 1])
    n.optimize(snapshots=[2, 3])

    equal(n.c.generators.dynamic.status["com_mod"], [1, 1, 1, 1])
    equal(n.c.generators.dynamic.p["com_mod"], [100, 100, 100, 100])


@pytest.mark.parametrize("min_down_time", [0, 1, 2])
def test_modular_min_down_time_keeps_other_modules_available(min_down_time):
    """Min down time only holds back the shut-down modules, not the whole unit."""
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[100, 150, 150, 100])
    n.add("Generator", "shed", bus="bus", p_nom=1e3, marginal_cost=1e3)
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=150,
        p_nom_mod=50,
        build_mode="modular",
        p_min_pu=1,
        committable=True,
        marginal_cost=10,
        min_down_time=min_down_time,
        up_time_before=0,
    )

    status, _ = n.optimize(solver_name="highs")
    assert status == "ok"
    assert n.generators_t.status["gen"].tolist() == [2, 3, 3, 2]
    assert n.generators_t.p["shed"].round(6).eq(0).all()


@pytest.mark.parametrize("extendable", [False, True])
def test_modular_min_down_time_holds_back_shut_down_module(extendable):
    """A shut-down module stays off for ``min_down_time`` while the others run."""
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[150, 100, 150, 150])
    # shedding at the first snapshot is dearer, so the solution is unique
    n.add("Generator", "shed", bus="bus", p_nom=1e3, marginal_cost=[2e3, 1e3, 1e3, 1e3])
    capacity = (
        {"p_nom_extendable": True, "p_nom_max": 150, "capital_cost": 1}
        if extendable
        else {"p_nom": 150}
    )
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom_mod=50,
        build_mode="modular",
        p_min_pu=1,
        committable=True,
        marginal_cost=10,
        min_down_time=2,
        up_time_before=0,
        **capacity,
    )

    status, _ = n.optimize(solver_name="highs")
    assert status == "ok"
    assert n.c.generators.static.p_nom_opt["gen"] == 150
    assert n.generators_t.status["gen"].tolist() == [3, 2, 2, 3]
    assert n.generators_t.p["shed"].round(6).tolist() == [0, 0, 50, 0]
    if extendable:
        n_mod_label = int(n.model.variables["generators_n_mod"].labels.sel(name="gen"))
        con = n.model.constraints["generators_min_down_time"]
        assert (con.lhs.vars == n_mod_label).any()


def _modular_unit_network(rolling: bool = False, **unit: Any) -> pypsa.Network:
    n = pypsa.Network(snapshots=range(3))
    n.add("Bus", "b")
    n.add("Load", "load", bus="b", p_set=40)
    n.add("Generator", "backup", bus="b", p_nom=100, marginal_cost=100)
    n.add(
        "Generator",
        "unit",
        bus="b",
        p_nom=40,
        p_nom_mod=10,
        build_mode="modular",
        committable=True,
        marginal_cost=1,
        **unit,
    )
    if rolling:
        n.optimize.optimize_with_rolling_horizon(
            horizon=1, overlap=0, solver_name="highs"
        )
    else:
        status, _ = n.optimize(solver_name="highs")
        assert status == "ok"
    return n


def test_modular_up_time_before_counts_all_modules():
    """A unit on before the horizon has all its modules on (issue #2114)."""
    n = _modular_unit_network(start_up_cost=100, up_time_before=1)
    assert n.c.generators.dynamic.start_up["unit"].tolist() == [0, 0, 0]
    assert n.objective == pytest.approx(120)


def test_modular_down_time_before_holds_back_all_modules():
    """A unit shut down before the horizon keeps all modules off (issue #2114)."""
    n = _modular_unit_network(min_down_time=3, up_time_before=0, down_time_before=1)
    assert n.c.generators.dynamic.status["unit"].tolist() == [0, 0, 4]
    assert n.objective == pytest.approx(8040)


def test_modular_down_time_before_rolling_horizon():
    """Windows mix solved status with the status before the horizon (issue #2114)."""
    n = _modular_unit_network(
        rolling=True, min_down_time=3, up_time_before=0, down_time_before=1
    )
    assert n.c.generators.dynamic.status["unit"].tolist() == [0, 0, 4]


@pytest.mark.parametrize("linearized", [False, True])
def test_time_varying_start_up_and_shut_down_costs(linearized):
    """Cheap start-up before and cheap shut-down after the peak extend the commitment."""
    n = pypsa.Network(snapshots=range(5))
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "cheap",
        bus="bus",
        committable=True,
        p_nom=10,
        p_min_pu=0.01,
        stand_by_cost=10,
        up_time_before=0,
        start_up_cost=pd.Series([0.0, 0.0, 100.0, 100.0, 100.0], index=n.snapshots),
        shut_down_cost=pd.Series([100.0, 100.0, 100.0, 100.0, 0.0], index=n.snapshots),
    )
    n.add("Generator", "expensive", bus="bus", p_nom=10, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=[0.0, 0.1, 10.0, 0.1, 0.1])

    status, _ = n.optimize(solver_name="highs", linearized_unit_commitment=linearized)
    assert status == "ok"
    if linearized:
        return
    expected = pd.Series([0.0, 1.0, 1.0, 1.0, 0.0], index=n.snapshots, name="cheap")
    pd.testing.assert_series_equal(n.c.generators.dynamic.status["cheap"], expected)
    assert n.objective == pytest.approx(10 * 3 + 0.1 * 100)


def test_linearized_uc_tightening_with_time_varying_costs(caplog):
    """Tightening applies per unit only if costs are equal in every snapshot."""
    n = pypsa.Network(snapshots=range(3))
    n.add("Bus", "bus")
    equal = pd.Series([10.0, 20.0, 30.0], index=n.snapshots)
    n.add(
        "Generator",
        "equal",
        bus="bus",
        committable=True,
        p_nom=100,
        start_up_cost=equal,
        shut_down_cost=equal,
    )
    n.add(
        "Generator",
        "unequal",
        bus="bus",
        committable=True,
        p_nom=100,
        start_up_cost=equal,
        shut_down_cost=equal + [0.0, 1.0, 0.0],
    )
    n.add("Load", "load", bus="bus", p_set=50)

    n.optimize.create_model(linearized_unit_commitment=True)

    rows = built_rows(n.model.constraints["generators_p_upper_tightened"])
    assert list(rows.indexes["name"]) == ["equal"]
    assert "cannot be tightened" in caplog.text


PORTS: dict[str, dict[str, Any]] = {
    "Generator": {"bus": "bus"},
    "Link": {"bus0": "fuel", "bus1": "bus"},
}
PORTS["Process"] = PORTS["Link"]


def _two_committables(component: str, relaxed: list[str]) -> pypsa.Network:
    n = pypsa.Network(snapshots=range(6))
    n.add("Bus", ["bus", "fuel"])
    n.add("Generator", "supply", bus="fuel", p_nom=1000)
    n.add("Generator", "peak", bus="bus", p_nom=200, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=[10, 60, 110, 130, 70, 15])
    n.add(
        component,
        ["big", "small"],
        **PORTS[component],
        committable=True,
        p_nom=[100, 40],
        p_min_pu=[0.5, 0.6],
        marginal_cost=[20, 30],
        start_up_cost=[500, 100],
        shut_down_cost=[500, 100],
    )
    n.c[component].static.loc[relaxed, "committable_linearized"] = True
    return n


@pytest.mark.parametrize("component", ["Generator", "Link", "Process"])
def test_committable_linearized_relaxes_selected_units(component):
    cases = {"milp": [], "mixed": ["small"], "all": ["big", "small"]}
    solved = {k: _two_committables(component, v) for k, v in cases.items()}
    for n in solved.values():
        n.optimize()
    flag = _two_committables(component, [])
    with pytest.warns(FutureWarning, match="committable_linearized"):
        flag.optimize(linearized_unit_commitment=True)

    objective = {k: n.objective for k, n in solved.items()}
    assert objective["all"] == pytest.approx(flag.objective)
    assert objective["all"] < objective["mixed"] < objective["milp"]
    assert not flag.c[component].static.committable_linearized.any()

    relaxed = solved["all"].c[component].dynamic.status
    assert np.allclose(relaxed, flag.c[component].dynamic.status)

    units = ["big", "small"]
    c = solved["mixed"].c[component]
    status = c.dynamic.status[units]
    assert np.allclose(status["big"], status["big"].round())
    assert not np.allclose(status["small"], status["small"].round())
    switch = status.diff().fillna(status.iloc[0] - 1)
    assert np.allclose(c.dynamic.start_up[units], switch.clip(lower=0))
    assert np.allclose(c.dynamic.shut_down[units], (-switch).clip(lower=0))
    on = status * c.static.p_nom[units]
    p = c.dynamic.p[units]
    assert (p >= on * c.static.p_min_pu[units] - 1e-6).all(axis=None)
    assert (p <= on + 1e-6).all(axis=None)

    model, prefix = solved["mixed"].model, c.list_name
    assert model.variables[f"{prefix}_status_strict"].attrs["integer"]
    assert not model.variables[f"{prefix}_status_linearized"].attrs["integer"]
    assert f"{prefix}_status" not in model.variables
    tightened = built_rows(model.constraints[f"{prefix}_p_upper_tightened"])
    assert set(tightened.indexes["name"]) == {"small"}


@pytest.mark.parametrize("relaxed", [[], ["small"], ["big", "small"]])
@pytest.mark.parametrize("component", ["Generator", "Link", "Process"])
def test_a_custom_constraint_reads_the_status_of_all_committables(component, relaxed):
    prefix = pypsa.Network().c[component].list_name

    def one_unit_on(n, snapshots):
        status = n.model.expressions[f"{prefix}_status"]
        n.model.add_constraints(status.sum("name") <= 1, name="one_unit_on")

    n = _two_committables(component, relaxed)
    n.optimize(extra_functionality=one_unit_on)
    status = n.c[component].dynamic.status[["big", "small"]]
    assert (status.sum(axis=1) <= 1 + 1e-6).all()

    override = {
        "constraints": {
            "one_unit_on": {
                "dims": ["scenario", "snapshot"],
                "expression": f"sum({prefix}_status, over={component.lower()}) <= 1",
            }
        }
    }
    same = _two_committables(component, relaxed)
    same.optimize(overrides=[override])
    assert n.objective == pytest.approx(same.objective)
    free = _two_committables(component, relaxed)
    free.optimize()
    assert n.objective > free.objective


@pytest.mark.parametrize("relaxed", [[], ["small"], ["big", "small"]])
@pytest.mark.parametrize("decision", ["status", "start_up", "shut_down"])
def test_commitment_expressions_equal_those_of_the_spec(decision, relaxed):
    n = _two_committables("Generator", relaxed)
    name = f"generators_{decision}"
    built = n.optimize.create_model().expressions[name]
    stated = n.optimize.create_model(include_expressions=True).expressions[name]
    assert built.coord_dims == stated.coord_dims
    assert_linequal(built, stated)


def test_an_overridden_commitment_expression_is_built_on_request(caplog):
    n = _two_committables("Generator", ["small"])
    twice = {
        "cases": None,
        "otherwise": None,
        "expression": "2 * generators_status_strict",
    }
    overrides = [{"expressions": {"generators_status": twice}}]
    with caplog.at_level("INFO"):
        m = n.optimize.create_model(overrides=overrides)
    assert "generators_status" not in m.expressions
    assert "generators_start_up" in m.expressions
    assert "include_expressions=True" in caplog.text
    m = n.optimize.create_model(overrides=overrides, include_expressions=True)
    status = m.expressions["generators_status"].sel(name="big", scenario="base")
    assert (status.coeffs == 2).all()


@pytest.mark.parametrize("linearized", ["flag", "attribute"])
def test_modular_unit_outside_its_lifetime_may_be_relaxed(linearized):
    n = _two_committables("Generator", ["small"])
    n.snapshots = pd.MultiIndex.from_product([[2020, 2030], range(3)])
    n.investment_periods = [2020, 2030]
    n.c.loads.dynamic.p_set["load"] = 60.0
    n.add(
        "Generator",
        "old",
        bus="bus",
        p_nom=100,
        p_nom_mod=50,
        build_mode="modular",
        committable=True,
        committable_linearized=linearized == "attribute",
        build_year=1990,
        lifetime=5,
    )
    kwargs = {"linearized_unit_commitment": True} if linearized == "flag" else {}
    status, _ = n.optimize(multi_investment_periods=True, **kwargs)
    assert status == "ok"
    assert (n.c.generators.dynamic.p["old"] == 0).all()

    n.c.generators.static.loc["old", "lifetime"] = np.inf
    message = "Drop the argument" if kwargs else "Set `committable_linearized=False`"
    with pytest.raises(ValueError, match=message):
        n.optimize.create_model(multi_investment_periods=True, **kwargs)


def _scenarios(n: pypsa.Network) -> None:
    n.set_scenarios({"low": 0.5, "high": 0.5})
    n.c.loads.dynamic.p_set["high"] *= 1.2


def _periods(n: pypsa.Network) -> None:
    n.snapshots = pd.MultiIndex.from_product([[2020, 2030], range(3)])
    n.investment_periods = [2020, 2030]
    n.c.loads.dynamic.p_set["load"] = [10.0, 60, 110, 130, 70, 15]
    n.c.generators.static.loc["small", ["build_year", "lifetime"]] = [2030, 10]


def _semi_continuous(n: pypsa.Network) -> None:
    columns = ["p_nom_extendable", "p_nom_min", "p_nom_max", "capital_cost"]
    n.c.generators.static.loc["small", columns] = [True, 20, 60, 5]


@pytest.mark.parametrize("change", [_scenarios, _periods, _semi_continuous])
def test_strict_and_relaxed_units_mix(change):
    solved = {}
    for relaxed in ([], ["small"], ["big", "small"]):
        n = _two_committables("Generator", relaxed)
        change(n)
        status, _ = n.optimize(multi_investment_periods=n.has_investment_periods)
        assert status == "ok"
        solved[len(relaxed)] = n
    milp, mixed, linear = (solved[k].objective for k in range(3))
    assert linear < mixed < milp
    status = solved[1].c.generators.da.status.sel(name="big")
    assert np.allclose(status, status.round())


@pytest.mark.parametrize("dtype", [int, object])
def test_linearized_flag_accepts_untyped_committable(dtype):
    n = _two_committables("Generator", [])
    n.c.generators.static["committable"] = n.c.generators.static.committable.astype(
        dtype
    )
    with pytest.warns(FutureWarning, match="committable_linearized"):
        n.optimize.create_model(linearized_unit_commitment=True)
    relaxed = built_rows(n.model.variables["generators_status_linearized"])
    assert set(relaxed.indexes["name"]) == {"big", "small"}


@pytest.mark.parametrize("short_time", [None, 0, 1])
def test_minimum_time_rows_at_window_boundary(short_time: int | None) -> None:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2026-01-01", periods=6, freq="h"))
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "generator",
        bus="bus",
        p_nom=10,
        committable=True,
        marginal_cost=1,
        min_up_time=3,
        min_down_time=3,
        up_time_before=0,
    )
    if short_time is not None:
        n.add(
            "Generator",
            "short",
            bus="bus",
            p_nom=10,
            committable=True,
            marginal_cost=2,
            min_up_time=short_time,
            min_down_time=short_time,
            up_time_before=0,
        )
    n.add("Load", "load", bus="bus", p_set=1)
    model = n.optimize.create_model()
    base = {"scenario": "base"}
    status = model.variables["generators_status_strict"].labels.sel(base).T.values
    for kind, sign, transition in [
        ("up", -1, "start_up"),
        ("down", 1, "shut_down"),
    ]:
        values = (
            model.variables[f"generators_{transition}_strict"].labels.sel(base).T.values
        )
        constraint = model.constraints[f"generators_min_{kind}_time"]
        generators = n.c.generators.static.index
        labels = constraint.labels.sel(base).reindex(name=generators, fill_value=-1)
        labels = labels.T.values
        terms: dict[int, dict[int, float]] = {}
        for label, variable, coefficient in (
            constraint.to_polars().select("labels", "vars", "coeffs").iter_rows()
        ):
            terms.setdefault(label, {})[variable] = coefficient
        np.testing.assert_array_equal(
            labels >= 0,
            np.tile(
                [True, short_time != 0] if short_time is not None else [True],
                (6, 1),
            ),
        )
        for generator, duration in enumerate(
            [3, short_time] if short_time is not None else [3]
        ):
            assert duration is not None
            if duration == 0:
                continue
            for snapshot in range(6):
                actual = terms[int(labels[snapshot, generator])]
                expected = {int(status[snapshot, generator]): float(sign)} | {
                    int(values[t, generator]): 1.0
                    for t in range(max(0, snapshot - duration + 1), snapshot + 1)
                }
                assert actual == expected


@pytest.mark.parametrize(
    "flex_kwargs",
    [{"p_nom": 10}, {"p_nom_extendable": True, "capital_cost": 1}],
    ids=["fixed", "extendable"],
)
@pytest.mark.parametrize("with_committable", [False, True])
def test_noncommittable_first_snapshot_ramp(flex_kwargs, with_committable):
    """Regression test for issue #1943.

    The first-snapshot ramp limit of a non-committable unit neither reads
    `up_time_before` nor depends on other units being committable.
    """
    n = pypsa.Network(snapshots=range(2))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=5)
    n.add(
        "Generator",
        "flex",
        bus="bus",
        marginal_cost=1,
        ramp_limit_up=0.5,
        up_time_before=0,
        **flex_kwargs,
    )
    if with_committable:
        n.add(
            "Generator", "unit", bus="bus", p_nom=10, marginal_cost=2, committable=True
        )

    status, _ = n.optimize()

    assert status == "ok"
    assert n.c.generators.dynamic.p.loc[0, "flex"] == pytest.approx(5)


@pytest.mark.parametrize("relaxed", [False, True])
@pytest.mark.parametrize("ramp_limit_down", [0.6, 0.15])
def test_tight_ramp_limit_down_allows_start_up(ramp_limit_down, relaxed):
    """The relaxed ramp-down row held a starting unit to a power above its capacity."""
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "gen",
        bus="bus",
        committable=True,
        committable_linearized=relaxed,
        p_nom=100,
        p_min_pu=0.1,
        marginal_cost=1,
        ramp_limit_down=ramp_limit_down,
        up_time_before=0,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=100)
    n.optimize()
    equal(n.c.generators.dynamic.p["gen"], [100] * 4)
