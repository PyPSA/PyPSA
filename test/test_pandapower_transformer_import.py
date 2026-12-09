# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Regression tests for parameter-defined pandapower transformer imports."""

from types import SimpleNamespace

import pandas as pd
import pytest

import pypsa


@pytest.mark.parametrize("rating", [0.4, 1.0, 10.0, 40.0])
@pytest.mark.parametrize("network_base", [1.0, 100.0])
def test_parameter_transformer_import(rating, network_base):
    def table(**columns):
        return pd.DataFrame(columns)

    def empty(**dtypes):
        return pd.DataFrame({k: pd.Series(dtype=v) for k, v in dtypes.items()})

    net = SimpleNamespace(
        sn_mva=network_base,
        f_hz=50.0,
        bus=table(name=["HV", "LV"], vn_kv=[20.0, 10.0]).set_axis([17, 43]),
        ext_grid=table(name=["grid"], bus=[17], vm_pu=[1.0]),
        gen=empty(
            name="object",
            bus="int64",
            vm_pu="float64",
            scaling="float64",
            p_mw="float64",
        ),
        sgen=empty(
            name="object",
            bus="int64",
            scaling="float64",
            p_mw="float64",
            q_mvar="float64",
        ),
        load=empty(
            name="object",
            bus="int64",
            scaling="float64",
            p_mw="float64",
            q_mvar="float64",
        ),
        line=empty(
            name="object",
            std_type="object",
            from_bus="int64",
            to_bus="int64",
            length_km="float64",
            parallel="int64",
        ),
        trafo=table(
            name=["T"],
            std_type=pd.Series([None], dtype=object),
            hv_bus=[17],
            lv_bus=[43],
            sn_mva=[rating],
            vn_hv_kv=[20.0],
            vn_lv_kv=[10.0],
            vk_percent=[6.0],
            vkr_percent=[1.0],
            pfe_kw=[rating],
            i0_percent=[0.5],
            shift_degree=[0.0],
            tap_pos=[0.0],
        ),
        shunt=empty(
            name="object",
            bus="int64",
            p_mw="float64",
            q_mvar="float64",
            vn_kv="float64",
        ),
        switch=empty(et="object", closed="bool", bus="int64", element="int64"),
    )

    n = pypsa.Network()
    n.import_from_pandapower_net(net)
    row = n.c.transformers.static.loc["T"]
    # Independent constants on the transformer base for the fixed nameplate.
    assert (row.r, row.x, row.g, row.b) == pytest.approx(
        (0.01, 0.05916079783099616, 0.001, -0.004898979485566356),
        abs=1e-10,
    )
    assert row.s_nom == rating
    assert n.pf(x_tol=1e-10)["converged"].to_numpy().all()
    assert n.c.transformers.dynamic.p0["T"].iloc[0] > 0
    assert n.c.transformers.dynamic.q0["T"].iloc[0] > 0
