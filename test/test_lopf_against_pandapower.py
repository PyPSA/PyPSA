# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import sys

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import pypsa
from pypsa.constants import DEFAULT_TIMESTAMP

pp = pytest.importorskip("pandapower", reason="pandapower not installed")

pytestmark = [
    pytest.mark.skipif(sys.version_info < (3, 12), reason="Requires Python >= 3.12"),
    pytest.mark.xfail(
        strict=False,
        reason="pandapower does not yet support pandas >= 3 (e2nIEE/pandapower#2861)",
    ),
]

TOLERANCE = 1e-4
UNIT_TABLES = ["gen", "sgen", "ext_grid"]


def name_elements(net):
    """Give every pandapower element a unique name, used as index in PyPSA."""
    for table in ["bus", "line", "trafo", "load", "shunt", *UNIT_TABLES]:
        net[table]["name"] = [f"{table}_{i}" for i in net[table].index]


def import_with_limits_and_costs(net):
    """Import a pandapower net with the OPF data that the importer leaves out."""
    n = pypsa.Network()
    n.import_from_pandapower_net(net, extra_line_data=True)

    lines = net.line.set_index("name")
    n.c.lines.static["s_max_pu"] = lines.max_loading_percent / 100

    costs = net.poly_cost.astype({"element": int}).set_index(["et", "element"])
    units = pd.concat(
        {table: net[table] for table in UNIT_TABLES}, names=["et", "element"]
    )
    units = units.join(costs).set_index("name")

    generators = n.c.generators.static
    generators["p_set"] = np.nan
    generators["p_nom"] = units.max_p_mw
    generators["p_min_pu"] = units.min_p_mw / units.max_p_mw
    generators["marginal_cost"] = units.cp1_eur_per_mw
    generators["marginal_cost_quadratic"] = units.cp2_eur_per_mw2
    return n


def assert_same_optimum(net, congested):
    """Check that both tools find the same optimum, with equal prices if uncongested."""
    name_elements(net)
    n = import_with_limits_and_costs(net)

    pp.rundcopp(net)
    status, _ = n.optimize(solver_name="highs")
    assert status == "ok"

    prices = net.res_bus.lam_p
    assert (np.ptp(prices) > 1e-2) == congested

    def assert_close(actual, expected, names):
        expected = pd.Series(expected.to_numpy(), names)
        assert_allclose(
            actual.loc[DEFAULT_TIMESTAMP, names],
            expected,
            rtol=TOLERANCE,
            atol=TOLERANCE,
        )

    unit_names = pd.concat([net[table].name for table in UNIT_TABLES])
    dispatch = pd.concat([net[f"res_{table}"].p_mw for table in UNIT_TABLES])
    buses, lines = n.c.buses.dynamic, n.c.lines.dynamic

    total_cost = n.objective + net.poly_cost.cp0_eur.sum()
    assert_allclose(total_cost, net.res_cost, rtol=TOLERANCE)
    assert_close(n.c.generators.dynamic.p, dispatch, unit_names)
    assert_close(lines.p0, net.res_line.p_from_mw, net.line.name)
    assert_close(lines.p1, net.res_line.p_to_mw, net.line.name)
    assert_close(buses.marginal_price, prices, net.bus.name)

    n.optimize.fix_optimal_dispatch()
    n.lpf()
    v_ang = np.rad2deg(n.c.buses.dynamic.v_ang)
    assert_close(v_ang, net.res_bus.va_degree, net.bus.name)


def add_line(net, bus0, bus1, s_max=200.0, x_ohm=1.0, parallel=1, df=1.0):
    """Add a lossless 110 kV line whose total rating is `s_max` MVA."""
    pp.create_line_from_parameters(
        net,
        bus0,
        bus1,
        length_km=1.0,
        r_ohm_per_km=0.0,
        x_ohm_per_km=x_ohm,
        c_nf_per_km=0.0,
        max_i_ka=s_max / (np.sqrt(3) * 110.0 * df * parallel),
        df=df,
        parallel=parallel,
        max_loading_percent=100.0,
    )


@pytest.mark.parametrize(
    ("direct_line", "congested"),
    [
        pytest.param({}, False, id="uncongested"),
        pytest.param({"s_max": 40.0}, True, id="congested"),
        pytest.param({"s_max": 40.0, "x_ohm": 2.0}, True, id="high-reactance"),
        pytest.param(
            {"s_max": 50.0, "x_ohm": 2.0, "parallel": 2, "df": 0.8},
            True,
            id="derated-double-circuit",
        ),
    ],
)
def test_triangle_opf_matches_pandapower(direct_line, congested):
    """Cheap and expensive units serve a load over a direct line and a detour."""
    net = pp.create_empty_network(sn_mva=100.0)
    cheap_bus, load_bus, expensive_bus = (
        pp.create_bus(net, vn_kv=110.0) for _ in range(3)
    )

    limits = {"min_p_mw": 0.0, "max_p_mw": 120.0}
    grid = pp.create_ext_grid(net, cheap_bus, **limits)
    gen = pp.create_gen(net, expensive_bus, p_mw=0.0, controllable=True, **limits)
    pp.create_poly_cost(net, grid, "ext_grid", cp1_eur_per_mw=10.0)
    pp.create_poly_cost(net, gen, "gen", cp1_eur_per_mw=50.0)
    pp.create_load(net, load_bus, p_mw=100.0)

    add_line(net, cheap_bus, load_bus, **direct_line)
    add_line(net, load_bus, expensive_bus)
    add_line(net, cheap_bus, expensive_bus)

    assert_same_optimum(net, congested)


@pytest.mark.parametrize(
    ("case", "line_limit_scale", "congested"),
    [
        ("case5", 2.0, False),
        ("case5", 1.0, True),
        ("case9", 1.0, False),
        ("case9", 0.5, True),
        ("case30", 1.0, False),
        ("case30", 0.75, True),
    ],
)
def test_standard_case_opf_matches_pandapower(case, line_limit_scale, congested):
    """Standard cases with linear and quadratic costs and minimum generation."""
    from pandapower import networks

    net = getattr(networks, case)()
    net.line["max_loading_percent"] *= line_limit_scale
    assert_same_optimum(net, congested)
