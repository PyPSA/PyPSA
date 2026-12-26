# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from conftest import built_rows

import pypsa
from pypsa.consistency import ConsistencyError


@pytest.fixture
def basic_network():
    n = pypsa.Network()
    n.set_snapshots(range(10))
    n.add("Bus", "bus")
    return n


def test_basic_maintenance_scheduling(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=3,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    assert maint.sum() == pytest.approx(3)
    diffs = np.diff(np.where(maint > 0.5)[0])
    assert (diffs == 1).all()


def test_optimal_timing(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "cheap",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Generator", "expensive", bus="bus", p_nom=100, marginal_cost=100)
    load = [80] * 10
    load[0] = 10
    load[1] = 10
    n.add("Load", "load", bus="bus", p_set=load)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["cheap"].values
    maint_periods = np.where(maint > 0.5)[0]
    assert set(maint_periods) == {0, 1}


def test_partial_maintenance(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=2,
        maintenance_pu=0.5,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    assert maint.sum() == pytest.approx(2)
    for t in range(len(maint)):
        if maint[t] > 0.5:
            assert p[t] <= 50 + 1e-5


def test_multiple_events(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=2,
        maintenance_events=2,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    starts = n.c.generators.dynamic.maintenance_start["gen"].values
    assert maint.sum() == pytest.approx(4)
    assert starts.sum() == pytest.approx(2)
    assert all(
        maint[t : t + 2].sum() == pytest.approx(2) for t in np.where(starts > 0.5)[0]
    )


def test_committable_maintainable(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        committable=True,
        p_min_pu=0.3,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    assert maint.sum() == pytest.approx(2)
    for t in range(len(maint)):
        if maint[t] > 0.5:
            assert p[t] < 1e-5


@pytest.mark.parametrize("maintenance_pu", [0.3, 0.5, 0.8])
def test_committable_fractional_maintenance_allows_shutdown(
    basic_network, maintenance_pu
):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=50,
        committable=True,
        p_min_pu=0.3,
        maintainable=True,
        maintenance_duration=2,
        maintenance_pu=maintenance_pu,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=10)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    com_status = n.c.generators.dynamic.status["gen"].values
    in_maint = maint > 0.5
    assert in_maint.sum() == 2
    assert (p[in_maint] < 1e-5).all()
    assert (com_status[in_maint] < 0.5).all()


def test_committable_full_maintenance_allows_shutdown(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=50,
        committable=True,
        p_min_pu=0.3,
        start_up_cost=100,
        maintainable=True,
        maintenance_duration=2,
        maintenance_pu=1.0,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=10)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    com_status = n.c.generators.dynamic.status["gen"].values
    in_maint = maint > 0.5
    assert in_maint.sum() == 2
    assert (p < 1e-5).all()
    assert (com_status[in_maint] < 0.5).all()
    assert "maintenance_status" not in n.c.generators.dynamic


def test_linearized_uc_maintenance(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        committable=True,
        p_min_pu=0.3,
        maintainable=True,
        maintenance_duration=2,
        maintenance_pu=1.0,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize(linearized_unit_commitment=True)
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    in_maint = maint > 0.5
    assert in_maint.sum() == 2
    assert (p[in_maint] < 1e-4).all()


def test_modular_committable_maintenance(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom_mod=50,
        build_mode="modular",
        p_nom_extendable=True,
        p_nom_max=100,
        capital_cost=1,
        marginal_cost=10,
        committable=True,
        maintainable=True,
        maintenance_duration=2,
        maintenance_pu=1.0,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    in_maint = maint > 0.5
    assert in_maint.sum() == 2
    assert (p[in_maint] < 1e-4).all()
    assert "maintenance_status" not in n.c.generators.dynamic
    assert "maintenance_capacity" not in n.c.generators.dynamic


def test_modular_committable_fractional_maintenance(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom_mod=50,
        build_mode="modular",
        p_nom_extendable=True,
        p_nom_max=100,
        capital_cost=1,
        marginal_cost=10,
        committable=True,
        maintainable=True,
        maintenance_duration=2,
        maintenance_pu=0.5,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=80)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    backup = n.c.generators.dynamic.p["backup"].values
    in_maint = maint > 0.5
    assert in_maint.sum() == 2
    assert (p[in_maint] <= 50 + 1e-4).all()
    assert (backup[in_maint] >= 30 - 1e-4).all()


def test_extendable_maintainable(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom_extendable=True,
        p_nom_min=50,
        p_nom_max=200,
        capital_cost=1,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Generator", "backup", bus="bus", p_nom=200, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=80)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    assert maint.sum() == pytest.approx(2)
    for t in range(len(maint)):
        if maint[t] > 0.5:
            assert p[t] < 1e-5


def test_link_maintenance(basic_network):
    n = basic_network
    n.add("Bus", "bus1")
    n.add("Generator", "gen", bus="bus", p_nom=200, marginal_cost=10)
    n.add(
        "Link",
        "link",
        bus0="bus",
        bus1="bus1",
        p_nom=100,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Generator", "backup", bus="bus1", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus1", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.links.dynamic.maintenance["link"].values
    assert maint.sum() == pytest.approx(2)
    p = n.c.links.dynamic.p0["link"].values
    for t in range(len(maint)):
        if maint[t] > 0.5:
            assert p[t] < 1e-5


def test_process_maintenance(basic_network):
    n = basic_network
    n.add("Bus", "bus1")
    n.add("Generator", "gen", bus="bus", p_nom=200, marginal_cost=10)
    n.add(
        "Process",
        "process",
        bus0="bus",
        bus1="bus1",
        p_nom=100,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Generator", "backup", bus="bus1", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus1", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.processes.dynamic.maintenance["process"].values
    assert maint.sum() == pytest.approx(2)
    p = n.c.processes.dynamic.p["process"].values
    for t in range(len(maint)):
        if maint[t] > 0.5:
            assert p[t] < 1e-5


@pytest.mark.parametrize(
    ("component", "p_attr"), [("Generator", "p"), ("Link", "p0"), ("Process", "p")]
)
def test_fixed_modular_committable_maintenance(component, p_attr):
    """Fixed modular committable units take their modules out in maintenance.

    The number of modules was taken from ``p_nom_max``, which is infinite for a
    unit that is not extendable, so the solver refused the model (#2094).
    """
    modules = 100 / 25
    for extendable in [False, True]:
        n = pypsa.Network()
        n.set_snapshots(range(6))
        n.add("Bus", ["bus", "bus1"])
        n.add("Generator", "supply", bus="bus", p_nom=200)
        buses = (
            {"bus": "bus1"}
            if component == "Generator"
            else {"bus0": "bus", "bus1": "bus1"}
        )
        n.add(
            component,
            "unit",
            **buses,
            p_nom=100,
            p_nom_mod=25,
            build_mode="modular",
            p_nom_extendable=extendable,
            p_nom_min=100 if extendable else 0,
            p_nom_max=100 if extendable else np.inf,
            committable=True,
            marginal_cost=1,
            maintainable=True,
            maintenance_duration=2,
            maintenance_pu=1.0,
        )
        n.add("Generator", "backup", bus="bus1", p_nom=200, marginal_cost=100)
        n.add("Load", "load", bus="bus1", p_set=80)

        status = n.optimize()
        assert status == ("ok", "optimal")

        le_maint = n.model.constraints[
            f"{n.c[component].list_name}_maintenance_status_upper_switch_modular"
        ]
        lb = n.model.constraints[
            f"{n.c[component].list_name}_maintenance_status_lower_modular"
        ]
        bound = (
            "modules bound is p_nom_max/p_nom_mod if extendable, else p_nom/p_nom_mod"
        )
        np.testing.assert_array_equal(
            np.unique(le_maint.to_polars()["coeffs"]), [-modules, 1], err_msg=bound
        )
        np.testing.assert_array_equal(
            np.unique(lb.to_polars()["coeffs"]), [-modules, -1, 1], err_msg=bound
        )
        rhs = built_rows(lb, lb.rhs)
        np.testing.assert_array_equal(rhs, -modules, err_msg=bound)

        c = n.c[component]
        in_maint = c.dynamic.maintenance["unit"].values > 0.5
        p = c.dynamic[p_attr]["unit"].values
        assert in_maint.sum() == 2
        np.testing.assert_allclose(p[in_maint], 0, atol=1e-5)
        np.testing.assert_allclose(p[~in_maint], 80, atol=1e-5)
        assert n.objective == pytest.approx(2 * 80 * 100 + 4 * 80 * 1), (
            "backup serves 80 at 100 in 2 maintenance snapshots, the unit at 1 in 4"
        )


def test_multiple_generators_no_simultaneous_overlap(basic_network):
    n = basic_network
    for i in range(2):
        n.add(
            "Generator",
            f"gen{i}",
            bus="bus",
            p_nom=100,
            marginal_cost=10,
            maintainable=True,
            maintenance_duration=2,
        )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=150)

    status = n.optimize()
    assert status[0] == "ok"

    m0 = n.c.generators.dynamic.maintenance["gen0"].values
    m1 = n.c.generators.dynamic.maintenance["gen1"].values
    simultaneous = (m0 > 0.5) & (m1 > 0.5)
    assert not simultaneous.any()


def test_no_maintenance_without_flag(basic_network):
    n = basic_network
    n.add("Generator", "gen", bus="bus", p_nom=100, marginal_cost=10)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    assert (
        "maintenance" not in n.c.generators.dynamic
        or n.c.generators.dynamic.maintenance.empty
    )


def test_mixed_fixed_generators_with_maintenance(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "maint",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Generator", "plain", bus="bus", p_nom=100, marginal_cost=20)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"
    assert n.c.generators.dynamic.maintenance["maint"].sum() == pytest.approx(2)


def test_mixed_committable_generators_with_maintenance(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "maint",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        committable=True,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add(
        "Generator", "plain", bus="bus", p_nom=100, marginal_cost=20, committable=True
    )
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"
    assert n.c.generators.dynamic.maintenance["maint"].sum() == pytest.approx(2)


def test_mixed_extendable_generators_with_maintenance(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "maint",
        bus="bus",
        p_nom_extendable=True,
        p_nom_max=100,
        capital_cost=1,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add(
        "Generator",
        "plain",
        bus="bus",
        p_nom_extendable=True,
        p_nom_max=100,
        capital_cost=1,
        marginal_cost=20,
    )
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"
    assert n.c.generators.dynamic.maintenance["maint"].sum() == pytest.approx(2)


def test_single_snapshot_duration(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=1,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    assert maint.sum() == pytest.approx(1)


def test_full_horizon_duration():
    n = pypsa.Network()
    n.set_snapshots(range(5))
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=5,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    assert maint.sum() == pytest.approx(5)
    assert (maint > 0.5).all()


def test_extendable_committable_maintainable(basic_network):
    n = basic_network
    n.add(
        "Generator",
        "gen",
        bus="bus",
        committable=True,
        p_nom_extendable=True,
        p_nom_max=200,
        capital_cost=1,
        marginal_cost=10,
        p_min_pu=0.3,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Generator", "backup", bus="bus", p_nom=200, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=80)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    p = n.c.generators.dynamic.p["gen"].values
    assert maint.sum() == pytest.approx(2)
    for t in range(len(maint)):
        if maint[t] > 0.5:
            assert p[t] < 1e-5


def test_invalid_zero_duration(basic_network):
    n = basic_network.copy()
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=0,
    )
    n.add("Load", "load", bus="bus", p_set=50)

    with pytest.raises(ConsistencyError, match="maintenance_duration <= 0"):
        n.consistency_check(strict=["maintenance"])


def test_invalid_duration_exceeds_horizon(basic_network):
    n = basic_network.copy()
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=20,
    )
    n.add("Load", "load", bus="bus", p_set=50)

    with pytest.raises(ConsistencyError, match="maintenance_duration > total weighted"):
        n.consistency_check(strict=["maintenance"])


def test_invalid_zero_events(basic_network):
    n = basic_network.copy()
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=2,
        maintenance_events=0,
    )
    n.add("Load", "load", bus="bus", p_set=50)

    with pytest.raises(ConsistencyError, match="maintenance_events <= 0"):
        n.consistency_check(strict=["maintenance"])


def test_invalid_total_duration_exceeds_horizon(basic_network):
    n = basic_network.copy()
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=4,
        maintenance_events=3,
    )
    n.add("Load", "load", bus="bus", p_set=50)

    with pytest.raises(
        ConsistencyError,
        match="maintenance_duration .* maintenance_events > total weighted",
    ):
        n.consistency_check(strict=["maintenance"])


def test_invalid_infinite_p_nom_max(basic_network):
    n = basic_network.copy()
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom_extendable=True,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Load", "load", bus="bus", p_set=50)

    with pytest.raises(ConsistencyError, match="infinite p_nom_max"):
        n.consistency_check(strict=["maintenance"])


@pytest.mark.parametrize(("duration", "expected_snapshots"), [(4, 2), (3, 2), (2, 1)])
def test_weighted_duration(duration, expected_snapshots):
    n = pypsa.Network()
    n.set_snapshots(range(10))
    n.snapshot_weightings.loc[:, :] = 2.0
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=duration,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values
    assert maint.sum() == pytest.approx(expected_snapshots)
    assert (np.diff(np.where(maint > 0.5)[0]) == 1).all()


def test_non_uniform_weightings():
    n = pypsa.Network()
    n.set_snapshots(range(10))
    n.snapshot_weightings["stores"] = [3.0] * 5 + [1.0] * 5
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=3,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    load = [80.0] * 5 + [10.0] * 5
    n.add("Load", "load", bus="bus", p_set=load)

    status = n.optimize()
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"].values > 0.5
    weights = n.snapshot_weightings.stores.values
    assert weights[maint].sum() >= 3
    assert set(np.where(maint)[0]) <= set(range(5, 10))


def two_period_network(duration):
    n = pypsa.Network(snapshots=range(4))
    n.investment_periods = [2020, 2030]
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        maintainable=True,
        maintenance_duration=duration,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=[90, 90, 80, 10, 10, 70, 90, 90])
    return n


@pytest.mark.parametrize(
    ("multi_invest", "expected"),
    [(False, [0, 0, 0, 1, 1, 0, 0, 0]), (True, [0, 0, 0, 0, 1, 1, 0, 0])],
)
def test_maintenance_ends_with_its_period(multi_invest, expected):
    n = two_period_network(duration=2)
    n.optimize(multi_investment_periods=multi_invest)
    maintenance = n.c.generators.dynamic.maintenance["gen"]
    np.testing.assert_allclose(maintenance, expected, atol=1e-6)


def test_maintenance_longer_than_a_period_raises():
    n = two_period_network(duration=5)
    n.optimize.create_model()
    with pytest.raises(ValueError, match="maintenance_events_fit"):
        n.optimize.create_model(multi_investment_periods=True)


def test_maintenance_ends_before_the_unit_retires():
    n = two_period_network(duration=2)
    n.c.generators.static["lifetime"] = [10.0, np.inf]
    n.c.generators.static["build_year"] = [2020, 0]
    n.optimize()
    maintenance = n.c.generators.dynamic.maintenance["gen"]
    np.testing.assert_allclose(maintenance, [0, 0, 1, 1, 0, 0, 0, 0], atol=1e-6)


def test_maintenance_in_each_rolling_window():
    n = two_period_network(duration=2)
    n.optimize.optimize_with_rolling_horizon(horizon=4)
    maintenance = n.c.generators.dynamic.maintenance["gen"]
    np.testing.assert_allclose(maintenance, [0, 0, 1, 1, 1, 1, 0, 0], atol=1e-6)


@pytest.mark.parametrize(("events", "fits"), [(2, True), (3, False)])
def test_events_must_fit_beside_each_other(events, fits):
    n = two_period_network(duration=3)
    n.c.generators.static.loc["gen", "maintenance_events"] = events
    if fits:
        n.optimize.create_model(multi_investment_periods=True)
        return
    with pytest.raises(ValueError, match="maintenance_events_fit"):
        n.optimize.create_model(consistency_check=False)


@pytest.mark.parametrize("events", [1, 2])
def test_maintenance_fills_a_horizon_of_rounded_hours(events):
    n = pypsa.Network(snapshots=range(12 * events))
    n.snapshot_weightings["stores"] = 0.083
    n.snapshot_weightings["generators"] = 0.01
    n.add("Bus", "bus")
    attrs = {"maintenance_duration": 1, "maintenance_events": events}
    n.add("Generator", "gen", bus="bus", marginal_cost=1, maintainable=True, **attrs)
    n.optimize()
    np.testing.assert_allclose(n.c.generators.dynamic.maintenance["gen"], 1)


def test_maintenance_respects_active_periods():
    n = pypsa.Network(snapshots=range(5))
    n.investment_periods = [2020, 2030]
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        build_year=2030,
        lifetime=30,
        maintainable=True,
        maintenance_duration=2,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=50)

    status = n.optimize(multi_investment_periods=True)
    assert status[0] == "ok"

    maint = n.c.generators.dynamic.maintenance["gen"]
    assert maint.loc[2020].sum() == pytest.approx(0, abs=1e-6)
    assert maint.loc[2030].sum() == pytest.approx(2)
