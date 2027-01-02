# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal as equal

import pypsa
from pypsa.constants import DEFAULT_TIMESTAMP


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Test requires Python 3.12 or higher"
)
@pytest.mark.xfail(
    strict=False,
    reason="pandapower does not yet support pandas >= 3 (e2nIEE/pandapower#2861)",
)
@pytest.mark.parametrize("use_pandapower_index", [True, False])
@pytest.mark.parametrize("extra_line_data", [True, False])
def test_pandapower_custom_case(
    pandapower_custom_network, use_pandapower_index, extra_line_data
):
    import pandapower as pp

    net = pandapower_custom_network
    # because of phase angles, need to init with DC
    pp.runpp(net, calculate_voltage_angles=True, init="dc")
    n = pypsa.Network()
    n.import_from_pandapower_net(
        net, use_pandapower_index=use_pandapower_index, extra_line_data=extra_line_data
    )

    # seed PF with LPF solution because of phase angle jumps
    n.lpf()
    n.pf(use_seed=True)

    # use same index for everything
    net.res_bus.index = net.bus.name.values
    net.res_line.index = net.line.name.values

    # compare bus angles
    equal(
        n.c.buses.dynamic.v_ang.loc[DEFAULT_TIMESTAMP] * 180 / np.pi,
        net.res_bus.va_degree,
    )

    # compare bus voltage magnitudes
    equal(n.c.buses.dynamic.v_mag_pu.loc[DEFAULT_TIMESTAMP], net.res_bus.vm_pu)

    # pandapower folds shunt impedance power into the bus totals, while PyPSA
    # reports it on the shunt component (p positive if load, q positive if
    # generation), so add it back in the bus injection convention before comparing
    buses_i = n.c.buses.static.index
    shunt = n.c.shunt_impedances
    by_bus = shunt.static.bus
    p_per_shunt = shunt.dynamic.p.loc[DEFAULT_TIMESTAMP]
    q_per_shunt = shunt.dynamic.q.loc[DEFAULT_TIMESTAMP]
    shunt_p = p_per_shunt.groupby(by_bus).sum().reindex(buses_i, fill_value=0.0)
    shunt_q = q_per_shunt.groupby(by_bus).sum().reindex(buses_i, fill_value=0.0)
    bus_p = n.c.buses.dynamic.p.loc[DEFAULT_TIMESTAMP] - shunt_p
    bus_q = n.c.buses.dynamic.q.loc[DEFAULT_TIMESTAMP] + shunt_q

    # compare bus active power (NB: pandapower uses load signs)
    equal(bus_p, -net.res_bus.p_mw)

    # compare bus reactive power (NB: pandapower uses load signs)
    equal(bus_q, -net.res_bus.q_mvar)

    # compare branch flows
    equal(n.c.lines.dynamic.p0.loc[DEFAULT_TIMESTAMP], net.res_line.p_from_mw)
    equal(n.c.lines.dynamic.p1.loc[DEFAULT_TIMESTAMP], net.res_line.p_to_mw)
    equal(n.c.lines.dynamic.q0.loc[DEFAULT_TIMESTAMP], net.res_line.q_from_mvar)
    equal(n.c.lines.dynamic.q1.loc[DEFAULT_TIMESTAMP], net.res_line.q_to_mvar)

    equal(n.c.transformers.dynamic.p0.loc[DEFAULT_TIMESTAMP], net.res_trafo.p_hv_mw)
    equal(n.c.transformers.dynamic.p1.loc[DEFAULT_TIMESTAMP], net.res_trafo.p_lv_mw)
    equal(n.c.transformers.dynamic.q0.loc[DEFAULT_TIMESTAMP], net.res_trafo.q_hv_mvar)
    equal(n.c.transformers.dynamic.q1.loc[DEFAULT_TIMESTAMP], net.res_trafo.q_lv_mvar)


def parameter_defined_net(**tables):
    """Stand-in for a pandapower net without standard types, independent of pandapower."""
    columns = {
        "gen": ["name", "bus", "vm_pu", "scaling", "p_mw"],
        "sgen": ["name", "bus", "scaling", "p_mw", "q_mvar"],
        "load": ["name", "bus", "scaling", "p_mw", "q_mvar"],
        "line": ["name", "std_type", "from_bus", "to_bus", "length_km", "parallel"],
        "trafo": [
            "name",
            "std_type",
            "hv_bus",
            "lv_bus",
            "sn_mva",
            "vn_hv_kv",
            "vn_lv_kv",
            "vk_percent",
            "vkr_percent",
            "pfe_kw",
            "i0_percent",
            "shift_degree",
            "tap_pos",
        ],
        "shunt": ["name", "bus", "p_mw", "q_mvar", "vn_kv"],
        "switch": ["et", "closed", "bus", "element"],
    }
    empty = {table: pd.DataFrame(columns=names) for table, names in columns.items()}
    ext_grid = pd.DataFrame({"name": ["grid"], "bus": [0], "vm_pu": [1.0]})
    return SimpleNamespace(f_hz=50.0, **(empty | {"ext_grid": ext_grid} | tables))


def net_with_transformer(s_nom, vn_hv_kv, vn_lv_kv):
    """Build tables of a 20/10 kV net with one parameter-defined transformer."""
    return parameter_defined_net(
        bus=pd.DataFrame({"name": ["HV", "LV"], "vn_kv": [20.0, 10.0]}),
        trafo=pd.DataFrame(
            {
                "name": ["T"],
                "std_type": [None],
                "hv_bus": [0],
                "lv_bus": [1],
                "sn_mva": [s_nom],
                "vn_hv_kv": [vn_hv_kv],
                "vn_lv_kv": [vn_lv_kv],
                "vk_percent": [6.0],
                "vkr_percent": [1.0],
                "pfe_kw": [s_nom],
                "i0_percent": [0.5],
                "shift_degree": [0.0],
                "tap_pos": [0.0],
            }
        ),
    )


@pytest.mark.parametrize("s_nom", [0.4, 10.0])
def test_import_transformer_from_parameters(s_nom):
    """Parameter-defined transformers are converted per unit of their rating."""
    n = pypsa.Network()
    n.import_from_pandapower_net(net_with_transformer(s_nom, 20.0, 10.0))
    trafo = n.c.transformers.static.loc["T"]
    # x = sqrt(0.06² - 0.01²), g = pfe / s_nom, b = -sqrt(0.005² - g²)
    expected = (0.01, 0.0591608, 0.001, -0.0048990)
    assert (trafo.r, trafo.x, trafo.g, trafo.b) == pytest.approx(expected, abs=1e-7)
    assert trafo.s_nom == s_nom


def test_import_transformer_with_off_nominal_voltages():
    """Rated voltages may differ from the nominal voltages of the buses."""
    n = pypsa.Network()
    n.import_from_pandapower_net(net_with_transformer(10.0, 19.0, 10.5))
    n.add("Load", "load", bus="LV", p_set=8.0, q_set=2.0)
    n.pf()

    # results of pandapower 3.5.6
    v_mag_pu = n.c.buses.dynamic.v_mag_pu["LV"].item()
    v_ang = np.degrees(n.c.buses.dynamic.v_ang["LV"].item())
    p0 = n.c.transformers.dynamic.p0["T"].item()
    q0 = n.c.transformers.dynamic.q0["T"].item()
    expected = (1.0839656, -2.3911329, 8.0748557, 2.4318048)
    assert (v_mag_pu, v_ang, p0, q0) == pytest.approx(expected, abs=1e-6)


def test_import_parallel_line_from_parameters():
    """Impedance and thermal rating of a line account for all parallel circuits."""
    net = parameter_defined_net(
        bus=pd.DataFrame({"name": ["B0", "B1"], "vn_kv": [110.0, 110.0]}),
        line=pd.DataFrame(
            {
                "name": ["L"],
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
    )

    n = pypsa.Network()
    n.import_from_pandapower_net(net, extra_line_data=True)
    line = n.c.lines.static.loc["L"]
    assert line.r == pytest.approx(0.12 * 10 / 2)
    assert line.x == pytest.approx(0.40 * 10 / 2)
    assert line.b == pytest.approx(2 * np.pi * 50 * 10e-9 * 10 * 2)
    assert line.s_nom == pytest.approx(np.sqrt(3) * 110 * 0.5 * 0.8 * 2)
    assert line.num_parallel == 2
