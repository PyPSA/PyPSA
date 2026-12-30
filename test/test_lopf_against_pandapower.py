# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pypsa
from pypsa.constants import DEFAULT_TIMESTAMP


@pytest.mark.xfail(
    strict=False,
    reason="pandapower does not yet support pandas >= 3 (e2nIEE/pandapower#2861)",
)
def test_lopf_against_pandapower():
    """Compare PyPSA linear OPF against pandapower DC OPF on a congested 3-bus mesh."""
    pp = pytest.importorskip("pandapower", reason="pandapower not installed")

    net = pp.create_empty_network(f_hz=50.0)
    b0 = pp.create_bus(net, vn_kv=110.0, name="Bus 0")
    b1 = pp.create_bus(net, vn_kv=110.0, name="Bus 1")
    b2 = pp.create_bus(net, vn_kv=110.0, name="Bus 2")

    # Generators: cheap slack at Bus 0, more expensive peaking unit at Bus 1.
    ext = pp.create_ext_grid(
        net, bus=b0, vm_pu=1.0, min_p_mw=0.0, max_p_mw=200.0, name="ExtGrid"
    )
    gen = pp.create_gen(net, bus=b1, p_mw=0.0, min_p_mw=0.0, max_p_mw=200.0, name="Gen")
    pp.create_poly_cost(net, element=ext, et="ext_grid", cp1_eur_per_mw=10.0)
    pp.create_poly_cost(net, element=gen, et="gen", cp1_eur_per_mw=50.0)

    pp.create_load(net, bus=b2, p_mw=120.0, q_mvar=0.0, controllable=False, name="Load")

    # Meshed triangle to exercise KVL / loop flows; Line 0-2 binds and splits LMPs.
    # Line 0-1 uses parallel=2 and df=0.8 to verify extra_line_data=True scaling.
    pp.create_line_from_parameters(
        net,
        from_bus=b0,
        to_bus=b1,
        length_km=10.0,
        r_ohm_per_km=0.0,
        x_ohm_per_km=0.4,
        c_nf_per_km=0.0,
        max_i_ka=1.0,
        df=0.8,
        parallel=2,
        max_loading_percent=100.0,
        name="L01",
    )
    pp.create_line_from_parameters(
        net,
        from_bus=b1,
        to_bus=b2,
        length_km=10.0,
        r_ohm_per_km=0.0,
        x_ohm_per_km=0.2,
        c_nf_per_km=0.0,
        max_i_ka=1.0,
        max_loading_percent=100.0,
        name="L12",
    )
    # Effective rating: sqrt(3) * 110 kV * 0.3 kA ≈ 57.16 MW, below the
    # unconstrained flow of 60 MW (equal reactance on paths 0-2 and 0-1-2).
    pp.create_line_from_parameters(
        net,
        from_bus=b0,
        to_bus=b2,
        length_km=10.0,
        r_ohm_per_km=0.0,
        x_ohm_per_km=0.4,
        c_nf_per_km=0.0,
        max_i_ka=0.3,
        max_loading_percent=100.0,
        name="L02",
    )

    pp.rundcopp(net)
    assert net.OPF_converged

    n = pypsa.Network()
    n.import_from_pandapower_net(net, extra_line_data=True)

    # Clear imported fixed p_set and transfer OPF dispatch bounds and linear costs
    # (not imported automatically).
    n.c.generators.static["p_set"] = np.nan
    n.c.generators.static.loc[
        "ExtGrid", ["p_nom", "p_min_pu", "p_max_pu", "marginal_cost"]
    ] = [
        200.0,
        0.0,
        1.0,
        10.0,
    ]
    n.c.generators.static.loc[
        "Gen", ["p_nom", "p_min_pu", "p_max_pu", "marginal_cost"]
    ] = [
        200.0,
        0.0,
        1.0,
        50.0,
    ]

    status, condition = n.optimize()
    assert status == "ok"
    assert condition == "optimal"

    # Confirm the test case is non-trivial: congestion binds on L02 and splits LMPs.
    l02_flow = net.res_line.loc[net.line.name == "L02", "p_from_mw"].iloc[0]
    l02_s_nom = n.c.lines.static.loc["L02", "s_nom"]
    assert_allclose(l02_flow, l02_s_nom, rtol=1e-5)

    # 1. Objective
    assert_allclose(n.objective, net.res_cost, rtol=1e-5)

    # 2. Generator dispatch
    pp_gen_p = np.array(
        [net.res_ext_grid.loc[ext, "p_mw"], net.res_gen.loc[gen, "p_mw"]]
    )
    pypsa_gen_p = n.c.generators.dynamic.p.loc[
        DEFAULT_TIMESTAMP, ["ExtGrid", "Gen"]
    ].values
    assert_allclose(pypsa_gen_p, pp_gen_p, atol=1e-5)

    # 3. Line flows
    net.res_line.index = net.line.name.values
    assert_allclose(
        n.c.lines.dynamic.p0.loc[DEFAULT_TIMESTAMP].values,
        net.res_line.loc[n.c.lines.static.index, "p_from_mw"].values,
        atol=1e-5,
    )

    # 4. Nodal marginal prices (LMPs)
    net.res_bus.index = net.bus.name.values
    pypsa_lmp = n.c.buses.dynamic.marginal_price.loc[DEFAULT_TIMESTAMP].values
    assert_allclose(
        pypsa_lmp,
        net.res_bus.loc[n.c.buses.static.index, "lam_p"].values,
        atol=1e-5,
    )
    assert np.unique(np.round(pypsa_lmp, 4)).size == 3

    # 5. Bus voltage angles (degrees)
    assert_allclose(
        np.rad2deg(n.c.buses.dynamic.v_ang.loc[DEFAULT_TIMESTAMP].values),
        net.res_bus.loc[n.c.buses.static.index, "va_degree"].values,
        atol=1e-5,
    )
