# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pytest

import pypsa


def test_optimize_post_discretization():
    n = pypsa.Network()

    n.add("Bus", ["a", "b", "c"], v_nom=380.0)
    n.add("Generator", "generator", bus="a", p_nom=900.0, marginal_cost=10.0)
    n.add("Load", "load", bus="c", p_set=900.0)
    n.add(
        "Line",
        "ab",
        bus0="a",
        bus1="b",
        x=0.0001,
        s_nom_extendable=True,
        capital_cost=1000,
    )
    n.add(
        "Link",
        "bc",
        bus0="b",
        bus1="c",
        p_nom_extendable=True,
        capital_cost=1000,
        carrier="HVDC",
    )

    line_unit_size = 500
    link_unit_size = {"HVDC": 600}

    status, _ = n.optimize.optimize_transmission_expansion_iteratively(
        max_iterations=1,
        line_unit_size=line_unit_size,
        link_unit_size=link_unit_size,
        link_threshold={"HVDC": 0.4},
    )

    assert status == "ok"
    assert all(
        n.c.lines.static.query("s_nom_extendable").s_nom_opt % line_unit_size == 0.0
    )
    assert all(
        n.c.links.static.query("p_nom_extendable and carrier == 'HVDC'").p_nom_opt
        % link_unit_size["HVDC"]
        == 0.0
    )


def test_line_reactance_rescaled_from_initial_capacity():
    n = pypsa.Network()
    n.add("Bus", ["a", "b"], v_nom=380.0)
    n.add("Generator", "generator", bus="a", p_nom=900.0, marginal_cost=10.0)
    n.add("Load", "load", bus="b", p_set=400.0)
    n.add(
        "Line",
        "ab",
        bus0="a",
        bus1="b",
        x=10.0,
        s_nom=100.0,
        s_nom_extendable=True,
        capital_cost=1000,
    )

    n.optimize.optimize_transmission_expansion_iteratively(max_iterations=1)

    assert n.c.lines.static.at["ab", "s_nom_opt"] == pytest.approx(400.0)
    assert n.c.lines.static.at["ab", "x"] == pytest.approx(2.5)


def test_post_discretization_objective_overnight_cost():
    def build(**cost):
        n = pypsa.Network()
        n.snapshot_weightings.loc[:, :] = 8760.0
        n.add("Bus", ["a", "b", "c"], v_nom=380.0)
        n.add("Generator", "generator", bus="a", p_nom=900.0, marginal_cost=10.0)
        n.add("Load", "load", bus="c", p_set=900.0)
        n.add("Line", "ab", bus0="a", bus1="b", x=0.0001, s_nom_extendable=True, **cost)
        n.add(
            "Link",
            "bc",
            bus0="b",
            bus1="c",
            p_nom_extendable=True,
            carrier="HVDC",
            **cost,
        )
        n.optimize.optimize_transmission_expansion_iteratively(
            max_iterations=1,
            line_unit_size=500,
            link_unit_size={"HVDC": 600},
            link_threshold={"HVDC": 0.4},
        )
        return n

    direct = build(capital_cost=100)
    overnight = build(overnight_cost=1000, discount_rate=0, lifetime=10)
    assert overnight.objective == pytest.approx(direct.objective)


@pytest.mark.parametrize("multi_invest", [False, True])
@pytest.mark.parametrize("include", [False, True])
def test_objective_covers_the_optimal_branches(multi_invest, include):
    n = pypsa.Network(snapshots=range(2))
    if multi_invest:
        n.investment_periods = [2030, 2040]
        n.investment_period_weightings["objective"] = [1.0, 0.5]
    n.add("Bus", ["a", "b", "c"], v_nom=380.0)
    n.add("Generator", "g", bus="a", p_nom=900.0, marginal_cost=10.0)
    n.add("Load", "load", bus="c", p_set=400.0)
    n.add(
        "Line",
        "ab",
        bus0="a",
        bus1="b",
        x=0.1,
        s_nom=100.0,
        s_nom_min=50.0,
        s_nom_extendable=True,
        capital_cost=10.0,
    )
    n.add(
        "Link",
        "bc",
        bus0="b",
        bus1="c",
        carrier="DC",
        p_nom=30.0,
        p_nom_extendable=True,
        capital_cost=5.0,
    )
    kwargs = {
        "multi_investment_periods": multi_invest,
        "include_objective_constant": include,
    }
    n.optimize.optimize_transmission_expansion_iteratively(max_iterations=1, **kwargs)
    objective, constant = n.objective, n.objective_constant
    n.optimize(**kwargs)
    assert objective == pytest.approx(n.objective)
    assert constant == pytest.approx(n.objective_constant)


def test_iterative_expansion_stochastic_raises():
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", ["a", "b"])
    n.add(
        "Line",
        "ab",
        bus0="a",
        bus1="b",
        x=0.1,
        r=0.01,
        s_nom=10,
        s_nom_extendable=True,
        capital_cost=1,
    )
    n.add("Generator", "g", bus="a", p_nom=100, marginal_cost=1)
    n.add("Load", "l", bus="b", p_set=50)
    n.set_scenarios({"low": 0.5, "high": 0.5})

    with pytest.raises(ValueError, match="not yet implemented for stochastic"):
        n.optimize.optimize_transmission_expansion_iteratively()
