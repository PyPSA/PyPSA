# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Tests for committable lines and transformers (topology optimisation).

Setup: a triangle of three branches with equal reactance. A cheap generator
at bus 1 supplies a load at bus 3, where a dear generator covers the rest.
Branch 1-3 has the smallest rating and congests first. Opening it removes the
only cycle, so the cheap generator can supply the whole load via bus 2.
"""

from itertools import product

import pandas as pd
import pytest

import pypsa

SOLVER = "highs"


def triangle(component: str = "Line") -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", ["1", "2", "3"], v_nom=380)
    s_nom = pd.Series([100, 100, 40])
    n.add(
        component,
        ["1-2", "2-3", "1-3"],
        bus0=["1", "2", "1"],
        bus1=["2", "3", "3"],
        x=10 if component == "Line" else (s_nom / 10).to_numpy(),
        s_nom=s_nom.to_numpy(),
    )
    n.add("Generator", "cheap", bus="1", p_nom=200, marginal_cost=10)
    n.add("Generator", "dear", bus="3", p_nom=200, marginal_cost=50)
    n.add("Load", "load", bus="3", p_set=[90, 30])
    return n


def solve(n: pypsa.Network, **kwargs) -> float:
    status, _ = n.optimize(solver_name=SOLVER, **kwargs)
    return n.objective if status == "ok" else float("inf")


@pytest.mark.parametrize("component", ["Line", "Transformer"])
def test_optimal_topology(component):
    """One solve equals the best of all topologies solved one by one."""
    n = triangle(component)
    n.c[component].static["committable"] = True
    objective = solve(n)

    best = pd.Series(0.0, index=n.snapshots)
    for sn in n.snapshots:
        costs = []
        for closed in product([True, False], repeat=3):
            m = triangle(component)
            m.set_snapshots([sn])
            m.c.loads.static["p_set"] = n.c.loads.dynamic.p_set.loc[sn, "load"]
            m.c[component].static["active"] = closed
            costs.append(solve(m))
        best[sn] = min(costs)

    assert objective == pytest.approx(best.sum())
    assert objective < solve(triangle(component))
    status = n.c[component].dynamic.status
    assert status.loc[0, "1-3"] == 0
    assert (n.c[component].dynamic.p0.where(status == 0, 0) == 0).all(axis=None)
    v_ang = n.c.buses.dynamic.v_ang
    assert v_ang.isna().all(axis=1).equals((status == 0).any(axis=1))


def test_fixed_topology():
    """A fixed status equals the network without the open line."""
    n = triangle()
    n.c.lines.static.loc[["1-2", "1-3"], "committable"] = True

    def open_line(n, sns):
        n.model.add_constraints(n.model["Line-status"].sel(name="1-2") == 0)

    objective = solve(n, extra_functionality=open_line)

    m = triangle()
    m.c.lines.static.loc["1-2", "active"] = False
    assert objective == pytest.approx(solve(m))
    assert (n.c.lines.dynamic.status["1-2"] == 0).all()
    pd.testing.assert_frame_equal(
        n.c.lines.dynamic.p0, m.c.lines.dynamic.p0, atol=1e-6, check_names=False
    )


def test_linearized_status():
    """The relaxed status is a lower bound on the cost."""
    n = triangle()
    n.c.lines.static["committable"] = True
    relaxed = solve(n, linearized_unit_commitment=True)
    assert relaxed <= solve(n) + 1e-6


def test_multi_investment_periods():
    """A committable line built in the second period only switches there."""
    n = triangle()
    n.set_snapshots(pd.MultiIndex.from_product([[2030, 2040], range(2)]))
    n.set_investment_periods([2030, 2040])
    n.c.loads.dynamic.p_set.loc[:, "load"] = 90
    n.c.lines.static.loc["1-3", "build_year"] = 2040
    n.c.lines.static["committable"] = True
    solve(n, multi_investment_periods=True)

    assert (n.c.lines.dynamic.status.loc[2040, "1-3"] == 0).all()
    assert (n.c.generators.dynamic.p["cheap"] == 90).all()


def test_stochastic():
    """The status is chosen per scenario."""
    n = triangle()
    n.c.lines.static["committable"] = True
    n.set_scenarios({"low": 0.5, "high": 0.5})
    n.c.loads.dynamic.p_set.loc[:, ("low", "load")] = 30
    n.c.loads.dynamic.p_set.loc[:, ("high", "load")] = 90
    solve(n)

    assert (n.c.lines.dynamic.status["high", "1-3"] == 0).all()
    dispatch = n.c.generators.dynamic.p.xs("cheap", axis=1, level="name")
    assert (dispatch == [30, 90]).all(axis=None)


@pytest.mark.parametrize(
    ("attrs", "kwargs"),
    [
        ({"s_nom_extendable": True}, {}),
        ({}, {"transmission_losses": 3}),
    ],
)
def test_not_implemented(attrs, kwargs):
    n = triangle()
    n.c.lines.static["committable"] = True
    for attr, value in attrs.items():
        n.c.lines.static[attr] = value
    with pytest.raises(NotImplementedError, match="Committable lines"):
        n.optimize(solver_name=SOLVER, **kwargs)
    with pytest.raises(NotImplementedError, match="Committable lines"):
        n.optimize.optimize_security_constrained(solver_name=SOLVER)
