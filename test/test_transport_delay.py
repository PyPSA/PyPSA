# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest

import pypsa
import pypsa.consistency


class LinkSpec:
    type = "Link"

    @staticmethod
    def add(n, name, *, efficiency=0.9, **kw):
        n.add("Link", name, efficiency=efficiency, **kw)

    @staticmethod
    def dispatch(n, col, port):
        return n.c.links.dynamic[f"p{port}"][col]

    @staticmethod
    def delay_key(port):
        return "delay" if port == 1 else f"delay{port}"

    @staticmethod
    def cyclic_key(port):
        return "cyclic_delay" if port == 1 else f"cyclic_delay{port}"

    @staticmethod
    def eff_key(port):
        return f"efficiency{port}"

    @staticmethod
    def nom_opt(n, name):
        return n.c.links.static.at[name, "p_nom_opt"]


class ProcessSpec:
    type = "Process"

    @staticmethod
    def add(n, name, *, efficiency=0.9, **kw):
        n.add("Process", name, rate0=-1, rate1=efficiency, **kw)

    @staticmethod
    def dispatch(n, col, port):
        key = "p" if port == 0 else f"p{port}"
        return n.c.processes.dynamic[key][col]

    @staticmethod
    def delay_key(port):
        return f"delay{port}"

    @staticmethod
    def cyclic_key(port):
        return f"cyclic_delay{port}"

    @staticmethod
    def eff_key(port):
        return f"rate{port}"

    @staticmethod
    def nom_opt(n, name):
        return n.c.processes.static.at[name, "p_nom_opt"]


@pytest.fixture(params=[LinkSpec, ProcessSpec], ids=["Link", "Process"])
def spec(request):
    return request.param


@pytest.fixture
def base_network():
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    n.add("Generator", "gen0", bus="bus0", p_nom=200, marginal_cost=10)
    n.add("Generator", "gen1", bus="bus1", p_nom=200, marginal_cost=50)
    return n


# ---------------------------------------------------------------------------
# Parametrized tests (Link + Process)
# ---------------------------------------------------------------------------


def test_delay_cyclic(base_network, spec):
    n = base_network
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    spec.add(
        n,
        "comp",
        bus0="bus0",
        bus1="bus1",
        p_nom=100,
        **{spec.delay_key(1): 2, spec.cyclic_key(1): True},
    )
    n.optimize()
    p0 = spec.dispatch(n, "comp", 0).values
    p1 = spec.dispatch(n, "comp", 1).values
    for t in range(6):
        np.testing.assert_allclose(p1[t], -0.9 * p0[(t - 2) % 6], atol=1e-5)


def test_delay_non_cyclic(base_network, spec):
    n = base_network
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    spec.add(
        n,
        "comp",
        bus0="bus0",
        bus1="bus1",
        p_nom=100,
        **{spec.delay_key(1): 2, spec.cyclic_key(1): False},
    )
    n.optimize()
    p0 = spec.dispatch(n, "comp", 0).values
    p1 = spec.dispatch(n, "comp", 1).values
    np.testing.assert_allclose(p1[0], 0.0, atol=1e-5)
    np.testing.assert_allclose(p1[1], 0.0, atol=1e-5)
    for t in range(2, 6):
        np.testing.assert_allclose(p1[t], -0.9 * p0[t - 2], atol=1e-5)


def test_multiport_different_delays(base_network, spec):
    n = base_network
    n.add("Bus", "bus2")
    n.add("Generator", "gen2", bus="bus2", p_nom=200, marginal_cost=50)
    n.add("Load", "load1", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    n.add("Load", "load2", bus="bus2", p_set=[5, 10, 15, 20, 25, 30])
    spec.add(
        n,
        "comp",
        bus0="bus0",
        bus1="bus1",
        bus2="bus2",
        efficiency=0.9,
        p_nom=100,
        **{spec.eff_key(2): 0.8},
        **{
            spec.delay_key(1): 1,
            spec.cyclic_key(1): True,
            spec.delay_key(2): 3,
            spec.cyclic_key(2): True,
        },
    )
    n.optimize()
    p0 = spec.dispatch(n, "comp", 0).values
    p1 = spec.dispatch(n, "comp", 1).values
    p2 = spec.dispatch(n, "comp", 2).values
    for t in range(6):
        np.testing.assert_allclose(p1[t], -0.9 * p0[(t - 1) % 6], atol=1e-5)
        np.testing.assert_allclose(p2[t], -0.8 * p0[(t - 3) % 6], atol=1e-5)


def test_delay_mixed_delayed_and_non_delayed(base_network, spec):
    n = base_network
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    spec.add(
        n,
        "delayed",
        bus0="bus0",
        bus1="bus1",
        efficiency=0.9,
        p_nom=100,
        **{spec.delay_key(1): 2, spec.cyclic_key(1): True},
    )
    spec.add(n, "instant", bus0="bus0", bus1="bus1", efficiency=0.8, p_nom=100)
    n.optimize()
    p0_d = spec.dispatch(n, "delayed", 0).values
    p1_d = spec.dispatch(n, "delayed", 1).values
    p0_i = spec.dispatch(n, "instant", 0).values
    p1_i = spec.dispatch(n, "instant", 1).values
    for t in range(6):
        np.testing.assert_allclose(p1_d[t], -0.9 * p0_d[(t - 2) % 6], atol=1e-5)
    np.testing.assert_allclose(p1_i, -0.8 * p0_i, atol=1e-5)


def test_delay_extendable(base_network, spec):
    n = base_network
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    spec.add(
        n,
        "comp",
        bus0="bus0",
        bus1="bus1",
        p_nom_extendable=True,
        p_nom_max=200,
        capital_cost=1,
        **{spec.delay_key(1): 2, spec.cyclic_key(1): True},
    )
    n.optimize()
    assert spec.nom_opt(n, "comp") > 0
    p0 = spec.dispatch(n, "comp", 0).values
    p1 = spec.dispatch(n, "comp", 1).values
    for t in range(6):
        np.testing.assert_allclose(p1[t], -0.9 * p0[(t - 2) % 6], atol=1e-5)


UNEVEN = [1, 3, 1, 1, 0.5, 5.5]


def hourly_arrival(sent, hours, delay, cyclic, steps=4):
    """Mean power in each snapshot, delayed on an axis of `1 / steps` hours."""
    snapshot = np.repeat(np.arange(len(hours)), (np.array(hours) * steps).astype(int))
    fine = np.roll(sent[snapshot], int(delay * steps))
    if not cyclic:
        fine[: int(delay * steps)] = 0
    return np.bincount(snapshot, fine) / np.bincount(snapshot)


@pytest.mark.parametrize("cyclic", [True, False])
@pytest.mark.parametrize("delay", [0.25, 1, 2.5, 4])
def test_delay_keeps_the_energy_on_uneven_snapshots(base_network, spec, delay, cyclic):
    n = base_network
    n.snapshot_weightings["stores"] = UNEVEN
    n.snapshot_weightings["generators"] = 1
    n.add("Generator", "dump", bus="bus1", p_nom=500, sign=-1)
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    port = {spec.delay_key(1): delay, spec.cyclic_key(1): cyclic}
    spec.add(n, "comp", bus0="bus0", bus1="bus1", p_nom=100, **port)
    n.optimize()
    p0 = spec.dispatch(n, "comp", 0).to_numpy()
    p1 = spec.dispatch(n, "comp", 1).to_numpy()
    assert p0.max() > 0
    np.testing.assert_allclose(
        p1, -0.9 * hourly_arrival(p0, UNEVEN, delay, cyclic), atol=1e-5
    )
    if cyclic:
        np.testing.assert_allclose(p1 @ UNEVEN, -0.9 * p0 @ UNEVEN)
    supply = n.generators_t.p[["gen1", "dump"]] @ [1, -1]
    np.testing.assert_allclose(supply - p1, n.loads_t.p["load"], atol=1e-5)


def test_delay_reports_the_efficiency_at_arrival(base_network):
    n = base_network
    efficiency = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    n.add("Load", "load", bus="bus1", p_set=30)
    n.add("Link", "link", bus0="bus0", bus1="bus1", p_nom=100, delay=2)
    n.c.links.dynamic.efficiency["link"] = efficiency
    n.optimize()
    p0 = n.c.links.dynamic.p0["link"].to_numpy()
    np.testing.assert_allclose(p0, 30 / np.roll(efficiency, -2))
    np.testing.assert_allclose(n.c.links.dynamic.p1["link"], -30)


def test_delay_beside_an_inactive_component(base_network, spec):
    n = base_network
    n.add("Load", "load", bus="bus1", p_set=30)
    for name, active in {"on": True, "off": False}.items():
        port = {spec.delay_key(1): 1}
        spec.add(n, name, bus0="bus0", bus1="bus1", p_nom=100, active=active, **port)
    n.optimize()
    np.testing.assert_allclose(spec.dispatch(n, "on", 1), -30)


@pytest.mark.parametrize("cyclic", [True, False])
def test_get_delay_shares_keeps_periods_apart(cyclic):
    n = pypsa.Network(snapshots=pd.MultiIndex.from_product([[2020, 2030], range(4)]))
    pairs = n.c.links.get_delay_shares(n.snapshots, delay=2, is_cyclic=cyclic)
    found = pairs.set_index("target").source.to_dict()
    late = {2: 0, 3: 1, 6: 4, 7: 5}
    assert found == (late | {0: 2, 1: 3, 4: 6, 5: 7} if cyclic else late)
    assert (pairs.share == 1).all()


def test_cyclic_delay_without_hours_raises():
    n = pypsa.Network(snapshots=range(3))
    n.snapshot_weightings["stores"] = 0
    with pytest.raises(ValueError, match="positive total"):
        n.c.links.get_delay_shares(n.snapshots, delay=1)


def test_delay_multi_invest_cyclic(spec):
    n = pypsa.Network()
    periods = [2020, 2030]
    snapshots = pd.MultiIndex.from_product([periods, range(6)])
    n.set_snapshots(snapshots)
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    n.add("Generator", "gen0", bus="bus0", p_nom=200, marginal_cost=10)
    n.add("Generator", "gen1", bus="bus1", p_nom=200, marginal_cost=50)
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60] * 2)
    spec.add(
        n,
        "comp",
        bus0="bus0",
        bus1="bus1",
        p_nom=100,
        **{spec.delay_key(1): 2, spec.cyclic_key(1): True},
    )
    n.optimize()
    for period in periods:
        p0 = spec.dispatch(n, "comp", 0).loc[period].values
        p1 = spec.dispatch(n, "comp", 1).loc[period].values
        for t in range(6):
            np.testing.assert_allclose(p1[t], -0.9 * p0[(t - 2) % 6], atol=1e-5)


def test_delay_with_scenarios(spec):
    n = pypsa.Network()
    n.set_snapshots(range(5))
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    n.add("Generator", "gen0", bus="bus0", p_nom=500, marginal_cost=10)
    n.add("Generator", "gen1", bus="bus1", p_nom=500, marginal_cost=100)
    n.add("Load", "load1", bus="bus1", p_set=[0, 20, 40, 0, 0])
    spec.add(
        n,
        "delayed",
        bus0="bus0",
        bus1="bus1",
        p_nom=300,
        **{spec.delay_key(1): 1, spec.cyclic_key(1): True},
    )
    n.set_scenarios({"low": 0.5, "high": 0.5})
    status, _ = n.optimize()
    assert status == "ok"

    for scenario in n.scenarios:
        p0 = spec.dispatch(n, (scenario, "delayed"), 0).to_numpy()
        p1 = spec.dispatch(n, (scenario, "delayed"), 1).to_numpy()
        np.testing.assert_allclose(p1, -0.9 * np.roll(p0, 1), atol=1e-5)


def test_consistency_negative_delay(spec):
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    spec.add(n, "comp", bus0="bus0", bus1="bus1", p_nom=100, **{spec.delay_key(1): -1})
    with pytest.raises(pypsa.consistency.ConsistencyError, match="Negative delay"):
        n.consistency_check()


def test_consistency_delay_exceeds_horizon(spec):
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.snapshot_weightings["generators"] = 2
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    spec.add(n, "comp", bus0="bus0", bus1="bus1", p_nom=100, **{spec.delay_key(1): 6})
    with pytest.raises(pypsa.consistency.ConsistencyError, match="equal or exceed"):
        n.consistency_check()


# ---------------------------------------------------------------------------
# Link-only tests
# ---------------------------------------------------------------------------


def test_link_delay_zero_unchanged(base_network):
    n = base_network
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    n.add(
        "Link",
        "link",
        bus0="bus0",
        bus1="bus1",
        p_nom=100,
        efficiency=0.9,
        delay=0,
    )
    n.optimize()
    p0 = n.c.links.dynamic.p0["link"].values
    p1 = n.c.links.dynamic.p1["link"].values
    np.testing.assert_allclose(p1, -0.9 * p0)


def test_link_delay_equal_to_horizon(base_network):
    n = base_network
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    n.add(
        "Link",
        "link",
        bus0="bus0",
        bus1="bus1",
        p_nom=100,
        efficiency=0.9,
        delay=6,
        cyclic_delay=True,
    )
    n.optimize()
    p0 = n.c.links.dynamic.p0["link"].values
    p1 = n.c.links.dynamic.p1["link"].values
    np.testing.assert_allclose(p1, -0.9 * p0)


def test_link_delay_with_scenarios_non_delayed_regression():
    n = pypsa.examples.ac_dc_meshed()
    n.set_scenarios({"low": 0.3, "high": 0.7})
    status, _ = n.optimize()
    assert status == "ok"


def test_link_delay_with_scenarios_multiport():
    n = pypsa.Network()
    n.set_snapshots(range(5))
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    n.add("Bus", "bus2")
    n.add("Generator", "gen0", bus="bus0", p_nom=500, marginal_cost=10)
    n.add("Generator", "gen1", bus="bus1", p_nom=500, marginal_cost=100)
    n.add("Generator", "gen2", bus="bus2", p_nom=500, marginal_cost=100)
    n.add("Load", "load1", bus="bus1", p_set=[0, 20, 40, 0, 0])
    n.add("Load", "load2", bus="bus2", p_set=[10, 0, 0, 10, 0])
    n.add(
        "Link",
        "delayed",
        bus0="bus0",
        bus1="bus1",
        bus2="bus2",
        p_nom=300,
        efficiency=0.9,
        efficiency2=0.8,
        delay=1,
        cyclic_delay=True,
        delay2=2,
        cyclic_delay2=False,
    )
    n.add(
        "Link",
        "instant",
        bus0="bus0",
        bus1="bus1",
        bus2="bus2",
        p_nom=300,
        efficiency=0.95,
        efficiency2=0.85,
        delay=0,
        delay2=0,
    )
    n.set_scenarios({"low": 0.5, "high": 0.5})
    status, _ = n.optimize()
    assert status == "ok"

    for scenario in n.scenarios:
        p0 = n.c.links.dynamic.p0[(scenario, "delayed")].to_numpy()
        p1 = n.c.links.dynamic.p1[(scenario, "delayed")].to_numpy()
        p2 = n.c.links.dynamic.p2[(scenario, "delayed")].to_numpy()
        np.testing.assert_allclose(p1, -0.9 * np.roll(p0, 1))
        np.testing.assert_allclose(p2, -0.8 * np.r_[0, 0, p0[:-2]])


def test_link_delay_multi_invest_non_cyclic():
    n = pypsa.Network()
    periods = [2020, 2030]
    snapshots = pd.MultiIndex.from_product([periods, range(6)])
    n.set_snapshots(snapshots)
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    n.add("Generator", "gen0", bus="bus0", p_nom=200, marginal_cost=10)
    n.add("Generator", "gen1", bus="bus1", p_nom=200, marginal_cost=50)
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60] * 2)
    n.add(
        "Link",
        "link",
        bus0="bus0",
        bus1="bus1",
        p_nom=100,
        efficiency=0.9,
        delay=2,
        cyclic_delay=False,
    )
    n.optimize()
    for period in periods:
        p0 = n.c.links.dynamic.p0["link"].loc[period].values
        p1 = n.c.links.dynamic.p1["link"].loc[period].values
        np.testing.assert_allclose(p1[0], 0.0, atol=1e-10)
        np.testing.assert_allclose(p1[1], 0.0, atol=1e-10)
        for t in range(2, 6):
            np.testing.assert_allclose(p1[t], -0.9 * p0[t - 2])
        np.testing.assert_allclose(p0[4], 0.0, atol=1e-10)
        np.testing.assert_allclose(p0[5], 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Process-only tests
# ---------------------------------------------------------------------------


def test_process_delay_on_input_bus():
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    n.add("Generator", "gen0", bus="bus0", p_nom=200, marginal_cost=10)
    n.add("Generator", "gen1", bus="bus1", p_nom=200, marginal_cost=50)
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    n.add(
        "Process",
        "electrolyser",
        bus0="bus0",
        bus1="bus1",
        rate0=-1,
        rate1=0.8,
        p_nom=100,
        delay0=2,
        cyclic_delay0=True,
    )
    n.optimize()
    p = n.c.processes.dynamic["p"]["electrolyser"].values
    p0 = n.c.processes.dynamic["p0"]["electrolyser"].values
    p1 = n.c.processes.dynamic["p1"]["electrolyser"].values
    for t in range(6):
        np.testing.assert_allclose(p0[t], p[(t - 2) % 6], atol=1e-5)
    np.testing.assert_allclose(p1, -0.8 * p, atol=1e-5)


def test_process_delay_cyclic_delay0_false():
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    n.add("Generator", "gen0", bus="bus0", p_nom=200, marginal_cost=10)
    n.add("Generator", "gen1", bus="bus1", p_nom=200, marginal_cost=50)
    n.add("Load", "load", bus="bus1", p_set=[10, 20, 30, 40, 50, 60])
    n.add(
        "Process",
        "electrolyser",
        bus0="bus0",
        bus1="bus1",
        rate0=-1,
        rate1=0.8,
        p_nom=100,
        delay0=2,
        cyclic_delay0=False,
    )
    n.optimize()
    p = n.c.processes.dynamic["p"]["electrolyser"].values
    p0 = n.c.processes.dynamic["p0"]["electrolyser"].values
    np.testing.assert_allclose(p0[0], 0.0, atol=1e-5)
    np.testing.assert_allclose(p0[1], 0.0, atol=1e-5)
    for t in range(2, 6):
        np.testing.assert_allclose(p0[t], p[t - 2], atol=1e-5)


def test_consistency_delay_exceeds_period_horizon():
    n = pypsa.Network()
    snapshots = pd.MultiIndex.from_product(
        [[2020, 2030], range(4)], names=["period", "timestep"]
    )
    n.set_snapshots(snapshots)
    n.add("Bus", "bus0")
    n.add("Bus", "bus1")
    n.add("Link", "link", bus0="bus0", bus1="bus1", p_nom=100, delay=4)
    with pytest.raises(pypsa.consistency.ConsistencyError, match="equal or exceed"):
        n.consistency_check()
