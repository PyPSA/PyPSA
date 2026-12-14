# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import copy
import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

import pypsa
from pypsa.constants import DEFAULT_TIMESTAMP

PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3
PANDAPOWER_PANDAS3_XFAIL = pytest.mark.xfail(
    PANDAS_3,
    strict=False,
    reason="pandapower does not yet support pandas >= 3 (e2nIEE/pandapower#2861)",
)
pytestmark = [
    pytest.mark.skipif(sys.version_info < (3, 12), reason="Requires Python >= 3.12"),
]


def _import_pandapower_opf(net):
    """Import a pandapower net into PyPSA and transfer OPF bounds and poly costs."""
    net = copy.deepcopy(net)
    for tbl in ("bus", "line", "trafo", "load", "gen", "sgen", "ext_grid", "shunt"):
        if len(net[tbl]):
            net[tbl]["name"] = [f"{tbl}_{i}" for i in net[tbl].index]

    n = pypsa.Network()
    n.import_from_pandapower_net(net, extra_line_data=True)

    ln = net.line
    if "max_loading_percent" in ln:
        n.c.lines.static.loc[ln.name.values, "s_max_pu"] = (
            ln.max_loading_percent / 100.0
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


@PANDAPOWER_PANDAS3_XFAIL
@pytest.mark.parametrize(
    ("x_01", "s_max_01", "parallel_01", "df_01", "congested"),
    [
        (1.0, 200.0, 1, 1.0, False),
        (1.0, 40.0, 1, 1.0, True),
        (2.0, 40.0, 1, 1.0, True),
        # Double parallel circuit with derating factor verifies both 2x thermal
        # rating scaling and 1/2 series reactance scaling against pandapower.
        (2.0, 50.0, 2, 0.8, True),
    ],
)
def test_pandapower_meshed_triangle_opf(x_01, s_max_01, parallel_01, df_01, congested):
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
    lines = [
        (b0, b1, x_01, s_max_01, parallel_01, df_01),
        (b1, b2, 1.0, 200.0, 1, 1.0),
        (b0, b2, 1.0, 200.0, 1, 1.0),
    ]
    for fb, tb, x_ohm, s_max, parallel, df in lines:
        i_ka = s_max / (np.sqrt(3) * vn_kv * df * parallel)
        pp.create_line_from_parameters(
            net,
            fb,
            tb,
            1.0,
            0.0,
            x_ohm,
            0.0,
            i_ka,
            df=df,
            parallel=parallel,
        )
    net.line["max_loading_percent"] = 100.0
    pp.create_poly_cost(net, g0, "ext_grid", cp1_eur_per_mw=10.0)
    pp.create_poly_cost(net, g2, "gen", cp1_eur_per_mw=50.0)
    _assert_dc_opf_matches_pandapower(net, congested=congested, tol=1e-5)


@PANDAPOWER_PANDAS3_XFAIL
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


def test_import_pandapower_extra_line_data_parallel_and_rating():
    """Verify extra_line_data=True scales r, x, b, and three-phase s_nom with df/parallel."""

    def empty(*columns):
        return pd.DataFrame(columns=list(columns))

    net = SimpleNamespace(
        sn_mva=100.0,
        f_hz=50.0,
        bus=pd.DataFrame({"name": ["B0", "B1"], "vn_kv": [110.0, 110.0]}),
        ext_grid=pd.DataFrame({"name": ["G0"], "bus": [0], "vm_pu": [1.0]}),
        gen=empty("name", "bus", "vm_pu", "scaling", "p_mw"),
        sgen=empty("name", "bus", "scaling", "p_mw", "q_mvar"),
        load=empty("name", "bus", "scaling", "p_mw", "q_mvar"),
        line=pd.DataFrame(
            {
                "name": ["L0"],
                "from_bus": [0],
                "to_bus": [1],
                "length_km": [10.0],
                "r_ohm_per_km": [0.12],
                "x_ohm_per_km": [0.40],
                "c_nf_per_km": [10.0],
                "max_i_ka": [0.5],
                "df": [0.8],
                "parallel": [2],
            }
        ),
        trafo=empty(
            "name",
            "std_type",
            "hv_bus",
            "lv_bus",
            "sn_mva",
            "vk_percent",
            "vkr_percent",
            "pfe_kw",
            "i0_percent",
            "shift_degree",
            "tap_pos",
        ),
        shunt=empty("name", "bus", "p_mw", "q_mvar", "vn_kv"),
        switch=empty("et", "closed", "bus", "element"),
    )

    n = pypsa.Network()
    n.import_from_pandapower_net(net, extra_line_data=True)
    line = n.c.lines.static.loc["L0"]
    assert line.r == pytest.approx(0.12 * 10.0 / 2)
    assert line.x == pytest.approx(0.40 * 10.0 / 2)
    assert line.b == pytest.approx(10.0 * 10.0 * 1e-9 * 2 * math.pi * 50.0 * 2)
    assert line.s_nom == pytest.approx(math.sqrt(3) * 110.0 * 0.5 * 0.8 * 2)
    assert line.num_parallel == 2
