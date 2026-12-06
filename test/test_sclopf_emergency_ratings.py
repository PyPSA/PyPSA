# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import pypsa

RATING = "s_max_pu_emergency"
ATOL = 1e-6


def _transfer_network(snapshots=(0,), reverse=False):
    n = pypsa.Network()
    n.set_snapshots(snapshots)
    n.add("Bus", ["a", "b"], v_nom=1)
    source, sink = ("b", "a") if reverse else ("a", "b")
    n.add("Generator", "cheap", bus=source, p_nom=100, marginal_cost=1)
    n.add("Generator", "local", bus=sink, p_nom=100, marginal_cost=10)
    n.add("Load", "demand", bus=sink, p_set=100)
    return n


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("emergency", "transfer"),
    [(np.nan, 40), (0.6, 60), (1, 80), (0.2, 20), (0, 0)],
)
def test_fixed_parallel_lines(reverse, emergency, transfer):
    n = _transfer_network(reverse=reverse)
    kwargs = {} if np.isnan(emergency) else {RATING: emergency}
    n.add(
        "Line",
        ["first", "second"],
        bus0="a",
        bus1="b",
        x=1,
        s_nom=100,
        s_max_pu=0.4,
        **kwargs,
    )

    assert n.optimize.optimize_security_constrained() == ("ok", "optimal")
    assert_allclose(n.c.generators.dynamic.p["cheap"], transfer, atol=ATOL, rtol=0)
    direction = -1 if reverse else 1
    flows = n.c.lines.dynamic.p0.loc[0, ["first", "second"]]
    assert_allclose(flows, direction * transfer / 2, atol=ATOL, rtol=0)
    # Outage of either parallel line adds its entire flow to the surviving line.
    assert_allclose(flows.sum(), direction * transfer, atol=ATOL, rtol=0)


def test_ordinary_optimization_uses_normal_rating():
    n = _transfer_network()
    n.add(
        "Line",
        ["first", "second"],
        bus0="a",
        bus1="b",
        x=1,
        s_nom=100,
        s_max_pu=0.4,
        s_max_pu_emergency=0,
    )
    assert n.optimize() == ("ok", "optimal")
    assert_allclose(n.c.lines.dynamic.p0, 40, atol=ATOL, rtol=0)


@pytest.mark.parametrize("affected", ["Line", "Transformer"])
@pytest.mark.parametrize(
    ("normal", "emergency", "capacity", "stochastic"),
    [
        (1, np.nan, 60, False),
        (1, 1.2, 50, False),
        (np.inf, 1.2, 50, False),
        (1, 1.2, 50, True),
    ],
)
def test_single_binding_outage_sizes_affected_capacity(
    affected, normal, emergency, capacity, stochastic
):
    n = _transfer_network()
    n.c.loads.static.loc["demand", "p_set"] = 60
    n.c.generators.static.loc["local", "p_nom"] = 0
    outage = "Transformer" if affected == "Line" else "Line"
    n.add(
        outage,
        "opened",
        bus0="a",
        bus1="b",
        s_nom=100,
        x=100 if outage == "Transformer" else 1,
    )
    n.add(
        affected,
        "surviving",
        bus0="a",
        bus1="b",
        s_nom=100,
        x=100 if affected == "Transformer" else 1,
        s_nom_extendable=True,
        capital_cost=1,
        s_max_pu=normal,
        s_max_pu_emergency=emergency,
    )
    outages = pd.MultiIndex.from_tuples([(outage, "opened")])
    c = n.c[affected]
    if stochastic:
        n.set_scenarios({"higher_rating": 0.75, "lower_rating": 0.25})
        c.static.loc[("higher_rating", "surviving"), RATING] = 1.5

    status = n.optimize.optimize_security_constrained(branch_outages=outages)
    assert status == ("ok", "optimal")
    assert_allclose(c.static["s_nom_opt"], capacity, atol=ATOL, rtol=0)
    assert_allclose(c.dynamic.p0, 30, atol=ATOL, rtol=0)


@pytest.mark.parametrize(("normal", "transfer"), [(0, 0), (np.inf, 60)])
def test_emergency_rating_with_zero_or_unbounded_normal_rating(normal, transfer):
    n = _transfer_network()
    n.add("Line", "opened", bus0="a", bus1="b", x=1, s_nom=100)
    n.add(
        "Line",
        "surviving",
        bus0="a",
        bus1="b",
        x=1,
        s_nom=100,
        s_max_pu=normal,
        s_max_pu_emergency=0.6,
    )
    status = n.optimize.optimize_security_constrained(branch_outages=["opened"])
    assert status == ("ok", "optimal")
    assert_allclose(n.c.generators.dynamic.p["cheap"], transfer, atol=ATOL, rtol=0)


def test_emergency_bounds_retain_loss_terms_and_scaling():
    n = _transfer_network()
    n.c.buses.static.loc[:, "scaling"] = 0.1
    n.add(
        "Line",
        ["opened", "surviving"],
        bus0="a",
        bus1="b",
        x=1,
        r=1e-4,
        s_nom=100,
        s_max_pu=0.4,
        s_max_pu_emergency=0.6,
    )
    status = n.optimize.optimize_security_constrained(
        branch_outages=["opened"],
        model_kwargs={"transmission_losses": {"mode": "tangents", "segments": 2}},
    )
    assert status == ("ok", "optimal")

    loss_label = n.model.variables["Line-loss"].labels.sel(name="surviving", snapshot=0)
    for bound, direction in [("upper", 1), ("lower", -1)]:
        base = f"Line-fix-s-{bound}"
        security = f"{base}-security-for-Line-outage-in-sub-network-0"
        row = {"name": "surviving", "snapshot": 0, "Line-outage": "opened"}
        con = n.model.constraints[security]
        lhs = con.lhs.sel(row)
        coefficient = lhs.coeffs.where(lhs.vars == loss_label).sum()
        assert_allclose(coefficient, direction, atol=ATOL, rtol=0)
        assert_allclose(con.rhs.sel(row), direction * 60, atol=ATOL, rtol=0)
        scaling = con.scaling.broadcast_like(con.labels).sel(row)
        assert_allclose(scaling, 0.1, atol=ATOL, rtol=0)


@pytest.mark.parametrize("extendable", [False, True])
def test_emergency_bounds_derate_maintained_branch(extendable, monkeypatch):
    n = _transfer_network()
    n.c.buses.static.loc[:, "scaling"] = 0.1
    n.add("Line", "opened", bus0="a", bus1="b", x=1, s_nom=100)
    n.add(
        "Line",
        "surviving",
        bus0="a",
        bus1="b",
        x=1,
        s_nom=100,
        s_nom_extendable=extendable,
        s_nom_max=100,
        capital_cost=1,
        s_max_pu=0.4,
        s_max_pu_emergency=0.6,
    )
    create_model = n.optimize.create_model
    maintenance = "maintenance_capacity" if extendable else "maintenance"
    var_name = f"Line-{maintenance}"

    def create_model_with_maintenance(*args, **kwargs):
        model = create_model(*args, **kwargs)
        # Passive branches have no public maintenance inputs. Inject the
        # model variable and derating factor used by the security bound.
        n.c.lines.static["maintainable"] = n.c.lines.static.index == "surviving"
        n.c.lines.static["maintenance_pu"] = 0.25
        coords = [n.snapshots, pd.Index(["surviving"], name="name")]
        if extendable:
            capacity = model.variables["Line-s_nom"].sel(name=["surviving"])
            maintained_capacity = model.add_variables(
                lower=0, coords=coords, name=var_name
            )
            model.add_constraints(maintained_capacity == capacity)
        else:
            model.add_variables(lower=1, upper=1, coords=coords, name=var_name)
        return model

    monkeypatch.setattr(n.optimize, "create_model", create_model_with_maintenance)
    status = n.optimize.optimize_security_constrained(branch_outages=["opened"])
    assert status == ("ok", "optimal")
    capacity = n.c.lines.static.loc["surviving", "s_nom_opt"]
    assert_allclose(capacity, 100, atol=ATOL, rtol=0)
    assert_allclose(n.model.variables[var_name].solution, 100 if extendable else 1)
    # The surviving branch can carry 60 MW after an outage, derated by 25%.
    flows = n.c.lines.dynamic.p0.loc[0, ["opened", "surviving"]]
    assert_allclose(flows, 22.5, atol=ATOL, rtol=0)
    assert_allclose(flows.sum(), 45, atol=ATOL, rtol=0)

    kind = "ext" if extendable else "fix"
    label = n.model.variables[var_name].labels.sel(name="surviving", snapshot=0)
    for bound, direction in (("upper", 1), ("lower", -1)):
        name = f"Line-{kind}-s-{bound}-security-for-Line-outage-in-sub-network-0"
        row = {"name": "surviving", "snapshot": 0, "Line-outage": "opened"}
        con = n.model.constraints[name]
        lhs = con.lhs.sel(row)
        coefficient = lhs.coeffs.where(lhs.vars == label).sum()
        expected = 0.6 * 0.25 if extendable else 60 * 0.25
        assert_allclose(coefficient, direction * expected, atol=ATOL, rtol=0)
        rhs = 0 if extendable else direction * 60
        assert_allclose(con.rhs.sel(row), rhs, atol=ATOL, rtol=0)
        assert_allclose(con.scaling.broadcast_like(con.labels).sel(row), 0.1)
        if extendable:
            capacity_label = n.model.variables["Line-s_nom"].labels.sel(
                name="surviving"
            )
            coefficient = lhs.coeffs.where(lhs.vars == capacity_label).sum()
            assert_allclose(coefficient, -direction * 0.6, atol=ATOL, rtol=0)


@pytest.mark.parametrize("affected", ["Line", "Transformer"])
def test_emergency_series_with_scenario_and_snapshot_fallback(affected):
    n = _transfer_network([10, 20, 30])
    n.add("Line", "opened", bus0="a", bus1="b", x=1, s_nom=100)
    n.add(
        affected,
        "surviving",
        bus0="a",
        bus1="b",
        x=100 if affected == "Transformer" else 1,
        s_nom=100,
    )
    n.set_scenarios({"high": 0.25, "low": 0.75})
    c = n.c[affected]
    normal = pd.MultiIndex.from_tuples(
        [("low", "surviving"), ("high", "surviving")], names=["scenario", "name"]
    )
    c.dynamic.s_max_pu = pd.DataFrame(
        [[0.1, 0.1], [0.4, 0.3], [0.45, 0.35]], index=n.snapshots, columns=normal
    )
    # Only the second scenario has an emergency series, with a gap at snapshot 30.
    c.dynamic[RATING] = pd.DataFrame(
        [0.1, 0.65, pd.NA], index=n.snapshots, columns=normal[:1], dtype=object
    )

    status = n.optimize.optimize_security_constrained(
        snapshots=[20, 30], branch_outages=["opened"]
    )
    assert status == ("ok", "optimal")
    cheap = n.c.generators.dynamic.p
    assert_allclose(cheap.loc[[20, 30], ("high", "cheap")], [30, 35], atol=ATOL, rtol=0)
    assert_allclose(cheap.loc[[20, 30], ("low", "cheap")], [65, 45], atol=ATOL, rtol=0)


@pytest.mark.parametrize("snapshot_index", ["auto", "flat"])
def test_emergency_ratings_follow_investment_period_activity(snapshot_index):
    n = _transfer_network(pd.MultiIndex.from_product([[2020, 2030], [0]]))
    n.investment_periods = [2020, 2030]
    n.add("Line", "opened", bus0="a", bus1="b", x=1, s_nom=100)
    n.add(
        "Line",
        ["old", "new"],
        bus0="a",
        bus1="b",
        x=1,
        s_nom=100,
        s_max_pu=0.4,
        build_year=[2020, 2030],
        lifetime=5,
        s_max_pu_emergency=pd.DataFrame(
            {"old": [0.6, 0], "new": [0, 0.7]}, index=n.snapshots
        ),
    )

    with pypsa.option_context("optimization.model_snapshot_index", snapshot_index):
        status = n.optimize.optimize_security_constrained(
            branch_outages=["opened"], multi_investment_periods=True
        )
    assert status == ("ok", "optimal")

    assert_allclose(n.c.generators.dynamic.p["cheap"], [60, 70], atol=ATOL, rtol=0)
    assert_allclose(
        n.c.lines.dynamic.p0[["old", "new"]], [[30, 0], [0, 35]], atol=ATOL, rtol=0
    )


@pytest.mark.parametrize("component", ["Line", "Transformer"])
@pytest.mark.parametrize("series", [False, True])
@pytest.mark.parametrize("invalid", [-0.1, np.inf, -np.inf, "bad", "1.2", 1 + 2j])
def test_invalid_emergency_ratings(component, series, invalid):
    n = _transfer_network()
    n.add(component, ["first", "second"], bus0="a", bus1="b", x=1, s_nom=100)
    c = n.c[component]
    if series:
        c.dynamic[RATING] = pd.DataFrame({"first": [invalid]}, index=n.snapshots)
    else:
        c.static[RATING] = [invalid, np.nan]

    match = rf"{component} {RATING} must be real, finite and nonnegative"
    with pytest.raises(ValueError, match=match):
        n.optimize.optimize_security_constrained()


@pytest.mark.parametrize("invalid", [1 + 2j, ["bad"]])
def test_invalid_rating_rejected_before_import(invalid):
    n = _transfer_network()
    with pytest.raises(ValueError, match=RATING):
        n.add(
            "Line",
            "invalid",
            bus0="a",
            bus1="b",
            x=1,
            s_nom=100,
            s_max_pu_emergency=invalid,
        )
    assert n.c.lines.empty
