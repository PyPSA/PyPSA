# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest

import pypsa

GENERATORS = ["G1", "G2", "G3"]
UNIT_OUTAGES = pd.MultiIndex.from_product([["Generator"], GENERATORS])


def triangle() -> pypsa.Network:
    """Three buses with equal reactances; the cheap generator sits at the load."""
    n = pypsa.Network()
    n.add("Bus", ["1", "2", "3"], v_nom=380)
    n.add(
        "Line",
        ["1-2", "2-3", "1-3"],
        bus0=["1", "2", "1"],
        bus1=["2", "3", "3"],
        x=1.0,
        s_nom=[100.0, 70.0, 100.0],
    )
    n.add(
        "Generator",
        GENERATORS,
        bus=["1", "2", "3"],
        p_nom=300.0,
        marginal_cost=[30.0, 50.0, 10.0],
    )
    n.add("Load", "L3", bus="3", p_set=160.0)
    return n


def flows_without(n: pypsa.Network, unit: str, weights: pd.Series) -> pd.Series:
    """Line flows of a linear power flow without `unit`, replaced by the others."""
    p = n.c.generators.dynamic.p.iloc[0]
    others = weights.drop(unit)
    p_set = p.drop(unit) + others / others.sum() * p[unit]

    m = triangle()
    m.remove("Generator", unit)
    m.c.generators.dynamic.p_set = pd.DataFrame([p_set], index=m.snapshots)
    m.lpf()
    return m.c.lines.dynamic.p0.iloc[0]


@pytest.mark.parametrize(
    "weights",
    [
        pd.Series(1.0, GENERATORS),
        pd.Series([1.0, 3.0, 2.0], GENERATORS),
        pd.Series([0.0, 1.0, 1.0], GENERATORS),
    ],
)
@pytest.mark.parametrize("unit", GENERATORS)
def test_uodf_reproduces_linear_power_flow(weights, unit):
    n = triangle()
    n.c.generators.dynamic.p_set = pd.DataFrame(
        [[30.0, 50.0, 80.0]], index=n.snapshots, columns=GENERATORS
    )
    n.lpf()
    n.c.generators.dynamic.p = n.c.generators.dynamic.p_set

    sub_network = n.c.sub_networks.static.obj.iloc[0]
    UODF = sub_network.calculate_UODF(UNIT_OUTAGES[[GENERATORS.index(unit)]], weights)

    p = n.c.generators.dynamic.p.iloc[0]
    expected = flows_without(n, unit, weights)
    flows = (
        n.c.lines.dynamic.p0.iloc[0] + UODF.loc["Line", ("Generator", unit)] * p[unit]
    )

    np.testing.assert_allclose(flows[expected.index], expected, atol=1e-8)


def test_uodf_shares_exclude_lost_unit_on_same_bus():
    n = triangle()
    n.add("Generator", "G3b", bus="3", p_nom=300.0)
    n.determine_network_topology()
    sub_network = n.c.sub_networks.static.obj.iloc[0]

    weights = pd.Series({"G3": 1.0, "G3b": 1.0})
    UODF = sub_network.calculate_UODF(UNIT_OUTAGES[[2]], weights)

    # the neighbour on the same bus replaces everything: no flow changes
    np.testing.assert_allclose(UODF.to_numpy(), 0.0, atol=1e-12)


def test_uodf_requires_responding_generator():
    n = triangle()
    n.determine_network_topology()
    sub_network = n.c.sub_networks.static.obj.iloc[0]

    with pytest.raises(ValueError, match="can balance the outage of Generator 'G1'"):
        sub_network.calculate_UODF(UNIT_OUTAGES[[0]], pd.Series({"G1": 1.0}))


def test_branch_outages_alone_miss_generator_outage():
    n = triangle()
    n.optimize.optimize_security_constrained()

    p = n.c.generators.dynamic.p.iloc[0]
    assert p["G3"] == pytest.approx(160.0)

    flows = flows_without(n, "G3", n.c.generators.static.p_nom)
    assert flows.abs()["2-3"] == pytest.approx(80.0)  # above its 70 MW rating


@pytest.mark.parametrize(
    "slack_weights", ["p_nom", pd.Series(1.0, GENERATORS), dict.fromkeys(GENERATORS, 1)]
)
def test_generator_outages_give_secure_dispatch(slack_weights):
    n = triangle()
    outages = UNIT_OUTAGES.append(n.passive_branches().index)
    status, _ = n.optimize.optimize_security_constrained(
        outages=outages, slack_weights=slack_weights
    )
    assert status == "ok"

    p = n.c.generators.dynamic.p.iloc[0]
    assert p["G1"] == pytest.approx(60.0)
    assert p["G3"] == pytest.approx(100.0)
    assert n.objective == pytest.approx(2800.0)

    weights = n.c.generators.static.p_nom
    s_nom = n.c.lines.static.s_nom
    for unit in GENERATORS:
        flows = flows_without(n, unit, weights)
        assert (flows.abs() <= s_nom[flows.index] + 1e-6).all()


def test_generator_outage_constraint_names():
    n = triangle()
    outages = pd.MultiIndex.from_tuples([("Line", "1-2"), ("Generator", "G3")])
    n.optimize.optimize_security_constrained(outages=outages, slack_weights="p_nom")

    for bound in ("lower", "upper"):
        for c_outage in ("Line", "Generator"):
            name = f"Line-fix-s-{bound}-security-for-{c_outage}-outage-in-sub-network-0"
            assert name in n.model.constraints
    con = n.model.constraints[
        "Line-fix-s-upper-security-for-Generator-outage-in-sub-network-0"
    ]
    assert dict(con.labels.sizes) == {"snapshot": 1, "name": 3, "Generator-outage": 1}


def test_branch_outages_unchanged_by_outages_argument():
    n = triangle()
    n.optimize.optimize_security_constrained()
    expected = n.objective

    m = triangle()
    m.optimize.optimize_security_constrained(outages=m.passive_branches().index)
    assert m.objective == pytest.approx(expected)
    assert list(m.model.constraints) == list(n.model.constraints)


def test_generator_outages_invalid_input():
    n = triangle()
    optimize = n.optimize.optimize_security_constrained

    with pytest.raises(ValueError, match="require `slack_weights`"):
        optimize(outages=UNIT_OUTAGES)
    with pytest.raises(ValueError, match="not both"):
        optimize(branch_outages=["1-2"], outages=UNIT_OUTAGES, slack_weights="p_nom")
    with pytest.raises(ValueError, match="not supported for the components"):
        optimize(outages=pd.MultiIndex.from_tuples([("Store", "x")]))
    with pytest.raises(ValueError, match="not active in any"):
        optimize(
            outages=pd.MultiIndex.from_tuples([("Generator", "missing")]),
            slack_weights="p_nom",
        )
    with pytest.raises(ValueError, match="must be 'p_nom'"):
        optimize(outages=UNIT_OUTAGES, slack_weights="p_set")

    n.c.generators.static.loc["G1", "p_nom_extendable"] = True
    with pytest.raises(ValueError, match="extendable"):
        optimize(outages=UNIT_OUTAGES, slack_weights="p_nom")


def two_areas() -> pypsa.Network:
    """Two synchronous areas joined by a link, with a second link inside the first."""
    n = triangle()
    n.add("Bus", ["4", "5", "6"], v_nom=380)
    n.add(
        "Line",
        ["4-5", "5-6", "4-6"],
        bus0=["4", "5", "4"],
        bus1=["5", "6", "6"],
        x=1.0,
        s_nom=200.0,
    )
    n.add("Generator", ["H4", "H5"], bus=["4", "5"], p_nom=300.0)
    n.add("Load", "L6", bus="6", p_set=100.0)
    n.add("Link", "between", bus0="6", bus1="1", p_nom=80.0, efficiency=0.95)
    n.add("Link", "inside", bus0="1", bus1="3", p_nom=50.0, efficiency=0.9)
    return n


@pytest.mark.parametrize("link", ["between", "inside"])
def test_uodf_of_link_reproduces_linear_power_flow(link):
    weights = pd.Series([1.0, 2.0, 1.0, 1.0, 3.0], [*GENERATORS, "H4", "H5"])
    p = pd.Series([40.0, 30.0, 50.0, 120.0, 61.0], weights.index)
    p_link = pd.Series({"between": 40.0, "inside": 20.0})

    def solved(generation: pd.Series, links: pd.Series) -> pypsa.Network:
        n = two_areas()
        n.remove("Link", n.c.links.static.index.difference(links.index))
        n.c.generators.dynamic.p_set = pd.DataFrame([generation], index=n.snapshots)
        n.c.links.dynamic.p_set = pd.DataFrame([links], index=n.snapshots)
        n.lpf()
        return n

    n = solved(p, p_link)
    unit = pd.MultiIndex.from_tuples([("Link", link)])

    expected_p = p.copy()
    flows = n.c.lines.dynamic.p0.iloc[0].copy()
    static = n.c.links.static.loc[link]
    for sub_network in n.c.sub_networks.static.obj:
        buses = sub_network.c.buses.static.index
        generators = sub_network.c.generators.static.index
        UODF = sub_network.calculate_UODF(unit, weights)
        lines = UODF.loc["Line"].index
        flows[lines] += UODF.loc["Line"].iloc[:, 0] * p_link[link]

        lost = static.efficiency * (static.bus1 in buses) - (static.bus0 in buses)
        share = weights[generators] / weights[generators].sum()
        expected_p[generators] += share * lost * p_link[link]

    expected = solved(expected_p, p_link.drop(link)).c.lines.dynamic.p0.iloc[0]
    np.testing.assert_allclose(flows[expected.index], expected, atol=1e-8)


def test_link_outages_add_constraints_in_both_sub_networks():
    n = two_areas()
    n.c.generators.static["marginal_cost"] = [30.0, 50.0, 10.0, 20.0, 25.0]
    outages = pd.MultiIndex.from_tuples([("Link", "between"), ("Link", "inside")])
    weights = pd.Series(1.0, n.c.generators.static.index)
    status, _ = n.optimize.optimize_security_constrained(
        outages=outages, slack_weights=weights
    )
    assert status == "ok"

    for sub_network in ("0", "1"):
        name = f"Line-fix-s-upper-security-for-Link-outage-in-sub-network-{sub_network}"
        assert name in n.model.constraints
    sizes = n.model.constraints[
        "Line-fix-s-upper-security-for-Link-outage-in-sub-network-1"
    ].labels.sizes
    assert sizes["Link-outage"] == 1  # the link inside the other area is left out


def test_link_outages_invalid_input():
    n = two_areas()
    weights = pd.Series(1.0, n.c.generators.static.index)
    outages = pd.MultiIndex.from_tuples([("Link", "between")])

    n.c.links.dynamic.efficiency = pd.DataFrame(
        0.9, index=n.snapshots, columns=["between"]
    )
    with pytest.raises(ValueError, match="time-varying efficiency"):
        n.optimize.optimize_security_constrained(outages=outages, slack_weights=weights)


def test_limit_response_keeps_generators_within_capacity():
    def solve(limit_response: bool) -> pd.Series:
        n = triangle()
        n.c.generators.static["p_nom"] = 110.0
        n.optimize.optimize_security_constrained(
            outages=UNIT_OUTAGES, slack_weights="p_nom", limit_response=limit_response
        )
        return n.c.generators.dynamic.p.iloc[0]

    def worst_dispatch_after_outage(p: pd.Series) -> float:
        return max((p.drop(unit) + p[unit] / 2).max() for unit in GENERATORS)

    assert worst_dispatch_after_outage(solve(False)) == pytest.approx(130.0)
    assert worst_dispatch_after_outage(solve(True)) <= 110.0 + 1e-6


def test_lpf_contingency_with_unit_outages():
    n = two_areas()
    n.set_snapshots([0])
    weights = pd.Series(1.0, n.c.generators.static.index)
    p = pd.Series([40.0, 30.0, 50.0, 120.0, 61.0], weights.index)
    n.c.generators.dynamic.p_set = pd.DataFrame([p], index=n.snapshots)
    n.c.links.dynamic.p_set = pd.DataFrame(
        [[40.0, 20.0]], index=n.snapshots, columns=["between", "inside"]
    )
    units = pd.MultiIndex.from_tuples([("Generator", "G3"), ("Link", "between")])

    flows = n.lpf_contingency(0, unit_outages=units, slack_weights=weights)
    assert list(flows.columns[-2:]) == list(units)

    for unit in units:
        expected = flows["base"].copy()
        for sub_network in n.c.sub_networks.static.obj:
            selected = sub_network._unit_outages_i(units[units == unit])
            if selected.empty:
                continue
            UODF = sub_network.calculate_UODF(selected, weights)
            dispatch = p["G3"] if unit[0] == "Generator" else 40.0
            added = UODF[unit] * dispatch
            expected[added.index] += added.to_numpy()
        np.testing.assert_allclose(flows[unit], expected, atol=1e-8)
    # the outage of G3 does not reach the other area
    other = flows.loc[[("Line", "4-5"), ("Line", "5-6"), ("Line", "4-6")]]
    np.testing.assert_allclose(other[("Generator", "G3")], other["base"])

    with pytest.raises(ValueError, match="require `slack_weights`"):
        n.lpf_contingency(0, unit_outages=units)
