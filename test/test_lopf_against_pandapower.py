# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import copy
import sys

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import pypsa
from pypsa.constants import DEFAULT_TIMESTAMP

PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3
pytestmark = [
    pytest.mark.skipif(sys.version_info < (3, 12), reason="Requires Python >= 3.12"),
    pytest.mark.skipif(PANDAS_3, reason="pandapower does not yet support pandas 3"),
]


def _import_pandapower_opf(net):
    """Import a pandapower net into PyPSA and transfer OPF bounds and poly costs."""
    net = copy.deepcopy(net)
    for tbl in ("bus", "line", "trafo", "load", "gen", "sgen", "ext_grid", "shunt"):
        if len(net[tbl]):
            net[tbl]["name"] = [f"{tbl}_{i}" for i in net[tbl].index]

    n = pypsa.Network()
    n.import_from_pandapower_net(net, extra_line_data=True)

    # Match pandapower's three-phase line rating (including df, parallel, max_loading_percent).
    ln = net.line
    vn_kv = net.bus.vn_kv.loc[ln.from_bus].to_numpy()
    s_nom = np.sqrt(3) * vn_kv * ln.max_i_ka * ln.df * ln.parallel
    n.c.lines.static.loc[ln.name.values, "s_nom"] = (
        s_nom * ln.max_loading_percent / 100.0
    ).to_numpy()

    # Clear PF setpoints (import_from_pandapower_net fixes p_set) and copy bounds/costs.
    gens = n.c.generators.static
    gens["p_set"] = np.nan
    for et in ("gen", "sgen", "ext_grid"):
        for _, row in net[et].iterrows():
            p_max, p_min = float(row["max_p_mw"]), float(row["min_p_mw"])
            gens.loc[row["name"], "p_nom"] = p_max
            gens.loc[row["name"], "p_min_pu"] = p_min / p_max if p_max > 0 else 0.0

    cp0_total = 0.0
    for _, row in net.poly_cost.iterrows():
        name = net[row["et"]].loc[int(row["element"]), "name"]
        gens.loc[name, "marginal_cost"] = float(row["cp1_eur_per_mw"])
        gens.loc[name, "marginal_cost_quadratic"] = float(row["cp2_eur_per_mw2"])
        cp0_total += float(row["cp0_eur"])
    return net, n, cp0_total


def _assert_dc_opf_matches_pandapower(net_raw, *, congested: bool, tol: float) -> None:
    pp = pytest.importorskip("pandapower", reason="pandapower not installed")
    net, n, cp0_total = _import_pandapower_opf(net_raw)

    pp.rundcopp(net)
    assert net.OPF_converged
    status, condition = n.optimize(solver_name="highs")
    assert (status, condition) == ("ok", "optimal")
    assert n.objective is not None

    binding = net.res_line.loading_percent >= net.line.max_loading_percent - 1e-2
    assert (binding.sum() >= 1) if congested else (binding.sum() == 0)
    if congested:
        assert np.ptp(net.res_bus.lam_p.to_numpy()) > 1e-2

    def close(actual, desired):
        assert_allclose(actual, desired, rtol=tol, atol=tol)

    # Objective (pandapower includes constant cp0_eur terms in res_cost).
    close(n.objective + cp0_total, net.res_cost)

    # Dispatch (gen/sgen/ext_grid), line flows (p0/p1), and nodal marginal prices.
    t = DEFAULT_TIMESTAMP
    pp_p = pd.Series(
        {
            row["name"]: float(net[f"res_{et}"].loc[idx, "p_mw"])
            for et in ("gen", "sgen", "ext_grid")
            for idx, row in net[et].iterrows()
        }
    )
    ln_i, bus_i = net.line.name.values, net.bus.name.values
    lt, bt = n.c.lines.dynamic, n.c.buses.dynamic
    close(n.c.generators.dynamic.p.loc[t].reindex(pp_p.index), pp_p)
    close(lt.p0.loc[t].reindex(ln_i), net.res_line.p_from_mw)
    close(lt.p1.loc[t].reindex(ln_i), net.res_line.p_to_mw)
    close(bt.marginal_price.loc[t].reindex(bus_i), net.res_bus.lam_p)

    # Bus voltage angles relative to slack from LPF at the optimal dispatch.
    n.optimize.fix_optimal_dispatch()
    n.lpf()
    slack = net.ext_grid.bus.iloc[0]
    va_pypsa = np.rad2deg(bt.v_ang.loc[t].reindex(bus_i).to_numpy())
    va_pypsa -= va_pypsa[net.bus.index.get_loc(slack)]
    va_pp = net.res_bus.va_degree.to_numpy() - net.res_bus.loc[slack, "va_degree"]
    close(va_pypsa, va_pp)


@pytest.mark.parametrize(
    ("x_01", "s_max_01", "congested"),
    [(1.0, 200.0, False), (1.0, 40.0, True), (2.0, 40.0, True)],
)
def test_pandapower_meshed_triangle_opf(x_01, s_max_01, congested):
    """Compare PyPSA linear OPF against pandapower rundcopp on a meshed 3-bus loop."""
    pp = pytest.importorskip("pandapower", reason="pandapower not installed")

    vn_kv = 110.0
    net = pp.create_empty_network(sn_mva=100.0)
    b0, b1, b2 = (pp.create_bus(net, vn_kv=vn_kv) for _ in range(3))
    g0 = pp.create_ext_grid(net, b0, vm_pu=1.0, min_p_mw=0.0, max_p_mw=120.0)
    g2 = pp.create_gen(
        net, b2, p_mw=0.0, vm_pu=1.0, min_p_mw=0.0, max_p_mw=120.0, controllable=True
    )
    pp.create_load(net, b1, p_mw=100.0, q_mvar=0.0, controllable=False)
    lines = [(b0, b1, x_01, s_max_01), (b1, b2, 1.0, 200.0), (b0, b2, 1.0, 200.0)]
    for fb, tb, x_ohm, s_max in lines:
        i_ka = s_max / (np.sqrt(3) * vn_kv)
        pp.create_line_from_parameters(net, fb, tb, 1.0, 0.0, x_ohm, 0.0, i_ka)
    net.line["max_loading_percent"] = 100.0
    pp.create_poly_cost(net, g0, "ext_grid", cp1_eur_per_mw=10.0)
    pp.create_poly_cost(net, g2, "gen", cp1_eur_per_mw=50.0)
    _assert_dc_opf_matches_pandapower(net, congested=congested, tol=1e-5)


@pytest.mark.parametrize(
    ("case_name", "scale", "congested", "tol"),
    [
        ("case5", 2.0, False, 1e-5),
        ("case5", 1.0, True, 1e-5),
        ("case9", 1.0, False, 1e-3),
        ("case9", 0.5, True, 1e-3),
        ("case30", 1.0, False, 1e-3),
        ("case30", 0.75, True, 1e-3),
    ],
)
def test_pandapower_ieee_case_opf(case_name, scale, congested, tol):
    """Compare PyPSA linear OPF against pandapower rundcopp on IEEE/MATPOWER cases."""
    pn = pytest.importorskip("pandapower.networks", reason="pandapower not installed")
    net = getattr(pn, case_name)()
    net.line["max_loading_percent"] *= scale
    _assert_dc_opf_matches_pandapower(net, congested=congested, tol=tol)
