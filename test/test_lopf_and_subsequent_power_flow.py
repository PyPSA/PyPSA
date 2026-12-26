# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT


from numpy.testing import assert_allclose

import pypsa


def test_optimize_with_power_flow(scipy_network):
    n = scipy_network
    demand_before = n.c.loads.dynamic.p_set.copy()

    res = n.optimize.optimize_and_run_non_linear_powerflow(snapshots=n.snapshots[:4])

    assert res["status"] == "ok"
    assert res["converged"].all().all()

    assert n.c.loads.dynamic.p_set.equals(demand_before)


def test_optimize_with_power_flow_snapshot_subset():
    """Power flow leaves dispatch setpoints at the other snapshots unchanged."""
    n = pypsa.Network(snapshots=range(2))
    n.add("Bus", "bus")
    n.add("Generator", "gen", bus="bus", p_nom=50, marginal_cost=1)
    n.add("Generator", "fixed", bus="bus", p_nom=5, p_set=3, marginal_cost=2)
    n.add("Store", "store", bus="bus", e_nom=5, p_set=[0, -5])
    n.add("Load", "load", bus="bus", p_set=[10, 20])

    res = n.optimize.optimize_and_run_non_linear_powerflow(snapshots=[0])
    assert res["status"] == "ok"
    assert res["converged"].all().all()

    status, _ = n.optimize(snapshots=[1])
    assert status == "ok"
    assert_allclose(n.c.generators.dynamic.p["gen"], [7, 22])
    assert_allclose(n.c.generators.dynamic.p["fixed"], [3, 3])
    assert_allclose(n.c.stores.dynamic.p["store"], [0, -5])


def test_fix_optimal_dispatch_reproduces_flows(ac_dc_network):
    """A linear power flow on the fixed optimal dispatch reproduces the optimal flows."""
    n = ac_dc_network
    n.optimize()
    lines = n.c.lines.dynamic.p0.copy()
    links = n.c.links.dynamic.p0.copy()

    n.optimize.fix_optimal_dispatch()
    n.lpf()

    assert_allclose(n.c.lines.dynamic.p0, lines, atol=1e-6)
    assert_allclose(n.c.links.dynamic.p0, links, atol=1e-6)
