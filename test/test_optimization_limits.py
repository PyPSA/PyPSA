# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Solution assignment when a solver stops early."""

import pytest

import pypsa


@pytest.fixture
def dispatch_network():
    n = pypsa.Network()
    n.add("Carrier", "AC")
    n.add("Bus", "bus")
    n.add("Generator", ["g0", "g1"], bus="bus", p_nom=100, marginal_cost=[10, 20])
    n.add("Load", "load", bus="bus", p_set=80)
    return n


@pytest.mark.parametrize("build_first", [False, True])
def test_time_limit_without_feasible_solution(dispatch_network, build_first):
    """Neither entry point should write dispatch that leaves the load unmet."""
    n = dispatch_network
    solve = n.optimize
    if build_first:
        n.optimize.create_model()
        solve = n.optimize.solve_model

    result = solve(
        solver_name="highs", solver_options={"presolve": "off", "time_limit": 0}
    )

    assert result == ("warning", "time_limit")
    assert not n.is_solved
    assert n.c.generators.dynamic.p.empty
    assert n.c.buses.dynamic.marginal_price.empty


def test_time_limit_with_feasible_solution(dispatch_network, tmp_path):
    """A feasible but suboptimal basis should still be assigned."""
    n = dispatch_network
    basis = tmp_path / "dispatch.bas"
    options = {"solver": "simplex", "presolve": "off"}
    result = n.optimize(solver_name="highs", solver_options=options, basis_fn=basis)
    assert result == ("ok", "optimal")
    assert n.objective == pytest.approx(800)

    # Reversing the costs leaves the old basis feasible. Stop primal simplex
    # before it can switch dispatch to the cheaper generator.
    n.c.generators.static.loc[["g0", "g1"], "marginal_cost"] = [20, 10]
    result = n.optimize(
        solver_name="highs",
        solver_options={**options, "simplex_strategy": 4, "time_limit": 0},
        warmstart_fn=basis,
    )

    assert result == ("ok", "time_limit")
    assert n.objective == pytest.approx(1600)
    assert n.c.generators.dynamic.p["g0"].iloc[0] == pytest.approx(80)
