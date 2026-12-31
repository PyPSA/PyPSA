# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest

import pypsa
from pypsa.constants import DEFAULT_TIMESTAMP

pp = pytest.importorskip("pandapower", reason="pandapower not installed")

PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3

# Meshed three-bus triangle: cheap generation at A, expensive at B, load at C.
# All lines have the same reactance, so the loop flows are set by Kirchhoff's
# voltage law and cannot be reproduced by a transport model.
VN_KV = 110.0
X_OHM = 12.1
LOAD_MW = 90.0
P_NOM_MW = 200.0
CHEAP_COST = 10.0
EXPENSIVE_COST = 40.0
LINES = [("AB", "A", "B"), ("BC", "B", "C"), ("AC", "A", "C")]


def pandapower_network(direct_rating_mw):
    net = pp.create_empty_network(sn_mva=100.0)
    buses = {name: pp.create_bus(net, vn_kv=VN_KV, name=name) for name in "ABC"}

    # rundcopp needs an ext_grid as slack; give it the cheap unit's cost and
    # limits so that it dispatches like the PyPSA generator at A.
    ext_grid = pp.create_ext_grid(
        net, bus=buses["A"], vm_pu=1.0, min_p_mw=0.0, max_p_mw=P_NOM_MW
    )
    pp.create_poly_cost(net, element=ext_grid, et="ext_grid", cp1_eur_per_mw=CHEAP_COST)
    gen = pp.create_gen(
        net,
        bus=buses["B"],
        p_mw=0.0,
        vm_pu=1.0,
        min_p_mw=0.0,
        max_p_mw=P_NOM_MW,
    )
    pp.create_poly_cost(net, element=gen, et="gen", cp1_eur_per_mw=EXPENSIVE_COST)
    pp.create_load(net, bus=buses["C"], p_mw=LOAD_MW, controllable=False)

    for name, bus0, bus1 in LINES:
        rating_mw = direct_rating_mw if name == "AC" else P_NOM_MW
        pp.create_line_from_parameters(
            net,
            from_bus=buses[bus0],
            to_bus=buses[bus1],
            length_km=1.0,
            r_ohm_per_km=0.0,
            x_ohm_per_km=X_OHM,
            c_nf_per_km=0.0,
            max_i_ka=rating_mw / (np.sqrt(3) * VN_KV),
            max_loading_percent=100.0,
            name=name,
        )
    return net


def pypsa_network(direct_rating_mw):
    n = pypsa.Network()
    n.add("Bus", ["A", "B", "C"], v_nom=VN_KV)
    n.add(
        "Generator",
        ["cheap", "expensive"],
        bus=["A", "B"],
        p_nom=P_NOM_MW,
        marginal_cost=[CHEAP_COST, EXPENSIVE_COST],
    )
    n.add("Load", "load", bus="C", p_set=LOAD_MW)
    for name, bus0, bus1 in LINES:
        rating_mw = direct_rating_mw if name == "AC" else P_NOM_MW
        n.add("Line", name, bus0=bus0, bus1=bus1, x=X_OHM, s_nom=rating_mw)
    return n


@pytest.mark.xfail(
    PANDAS_3,
    strict=False,
    reason="pandapower does not yet support pandas >= 3 (e2nIEE/pandapower#2861)",
)
@pytest.mark.parametrize(
    "direct_rating_mw", [200.0, 40.0], ids=["uncongested", "congested"]
)
def test_lopf_against_pandapower(direct_rating_mw):
    net = pandapower_network(direct_rating_mw)
    pp.rundcopp(net)
    assert net.OPF_converged

    n = pypsa_network(direct_rating_mw)
    status, _ = n.optimize(solver_name="highs")
    assert status == "ok"

    dispatch = n.c.generators.dynamic.p.loc[DEFAULT_TIMESTAMP]
    if direct_rating_mw < P_NOM_MW:
        # The tight direct line must force redispatch to the expensive unit,
        # otherwise the comparison below would also pass for a transport model.
        assert dispatch["expensive"] > 0

    assert n.objective == pytest.approx(net.res_cost, rel=1e-4)
    assert dispatch.to_numpy() == pytest.approx(
        [net.res_ext_grid.p_mw.iloc[0], net.res_gen.p_mw.iloc[0]],
        rel=1e-4,
        abs=1e-3,
    )
    flows = n.c.lines.dynamic.p0.loc[DEFAULT_TIMESTAMP]
    assert flows.to_numpy() == pytest.approx(
        net.res_line.p_from_mw.to_numpy(), rel=1e-4, abs=1e-3
    )
