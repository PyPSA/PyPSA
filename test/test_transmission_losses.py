# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT


import numpy as np
import pytest

import pypsa


def test_transmission_losses_independent_of_s_nom_max():
    # This should fail for mode="tangents" as the tangents depend on s_nom_max
    n = pypsa.examples.ac_dc_meshed()
    n.c.lines.static["s_nom_max"] = 2000
    n.optimize(transmission_losses={"mode": "secants"})
    res = n.c.lines.static[["s_nom_opt"]]
    n.c.lines.static["s_nom_max"] = 3000
    n.optimize(transmission_losses={"mode": "secants"})
    res2 = n.c.lines.static[["s_nom_opt"]]
    assert res.equals(res2)


def test_secant_losses_larger():
    n = pypsa.examples.ac_dc_meshed()
    n.c.lines.static["s_nom_max"] = 2000
    n.optimize(transmission_losses={"mode": "secants"})
    true_losses = (n.lines_t.p0**2 * n.c.lines.static.r_pu_eff).values
    model_losses = n.model.solution["Line-loss"].sel(name=n.c.lines.static.index).values

    # Assert with tolerance
    np.testing.assert_array_less(true_losses - 1e-2, model_losses)


def test_tangent_losses_smaller():
    n = pypsa.examples.ac_dc_meshed()
    n.c.lines.static["s_nom_max"] = 2000
    n.optimize(transmission_losses={"mode": "tangents", "segments": 3})
    true_losses = (n.lines_t.p0**2 * n.c.lines.static.r_pu_eff).values
    model_losses = n.model.solution["Line-loss"].sel(name=n.c.lines.static.index).values

    # Assert with tolerance
    np.testing.assert_array_less(model_losses - 1e-2, true_losses)


def test_secant_losses_ge_tangent_losses():
    n = pypsa.examples.ac_dc_meshed()
    n.c.lines.static["s_nom_max"] = 2000

    n.optimize(transmission_losses={"mode": "tangents", "segments": 3})
    tangent_losses = (
        n.model.solution["Line-loss"].sel(name=n.c.lines.static.index).values.sum()
    )

    n.optimize(transmission_losses={"mode": "secants"})
    secant_losses = (
        n.model.solution["Line-loss"].sel(name=n.c.lines.static.index).values.sum()
    )

    assert secant_losses >= tangent_losses - 1e-2


@pytest.mark.parametrize(
    "kwargs",
    [True, {"mode": "secants", "atol": 0.5, "rtol": 0.05}],
)
def test_secant_input_variants(kwargs):
    n = pypsa.examples.ac_dc_meshed()
    n.c.lines.static["s_nom_max"] = 2000
    status, _ = n.optimize(transmission_losses=kwargs)
    assert status == "ok"


def test_transmission_losses_with_scenarios(ac_dc_stochastic):
    n = ac_dc_stochastic
    n.c.lines.static["s_nom_max"] = 2000

    status, _ = n.optimize(transmission_losses=True)

    assert status == "ok"
    assert not n.lines_t.p0.isna().any().any()
    assert not n.lines_t.p1.isna().any().any()
    assert n.lines_t.p0.columns.equals(n.lines_t.p1.columns)


@pytest.mark.parametrize("mode", ["secants", "tangents"])
def test_line_flows_with_losses_cover_all_snapshots_and_lines(mode):
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", ["a", "b"], v_nom=380)
    n.add("Line", "ab", bus0="a", bus1="b", x=1, r=0.5, s_nom=500)
    n.add("Line", "inactive", bus0="a", bus1="b", x=1, r=0.5, s_nom=500, active=False)
    n.add("Generator", "gen", bus="a", p_nom=900, marginal_cost=1)
    n.add("Load", "load", bus="b", p_set=[50, 100, 150, 200])
    losses = {"mode": mode}
    if mode == "tangents":
        losses["segments"] = 3

    n.optimize.optimize_with_rolling_horizon(horizon=2, transmission_losses=losses)

    lines = n.c.lines.dynamic
    np.testing.assert_allclose(lines.p0["ab"], n.c.generators.dynamic.p["gen"])
    np.testing.assert_allclose(lines.p1["ab"], -n.c.loads.dynamic.p["load"])
    assert (lines.p0["inactive"] == 0).all()
    assert (lines.p1["inactive"] == 0).all()


def test_invalid_params_raise():
    n = pypsa.examples.ac_dc_meshed()
    n.c.lines.static["s_nom_max"] = 2000
    with pytest.raises(ValueError, match="segments"):
        n.optimize(transmission_losses={"mode": "tangents"})
    with pytest.raises(ValueError, match="Unknown"):
        n.optimize(transmission_losses={"mode": "foo"})
    with pytest.raises(ValueError, match="atol"):
        n.optimize(transmission_losses={"mode": "secants", "atol": -1})
    with pytest.raises(ValueError, match="rtol"):
        n.optimize(transmission_losses={"mode": "secants", "rtol": -1})
    with pytest.raises((ValueError, RuntimeError), match="max_segments"):
        n.optimize(transmission_losses={"mode": "secants", "max_segments": 0})
    with pytest.raises(ValueError, match="segments"):
        n.optimize(transmission_losses={"mode": "tangents", "segments": -1})
    n.c.lines.static["s_nom_max"] = np.inf
    with pytest.raises(ValueError, match="s_nom_max"):
        n.optimize(transmission_losses={"mode": "secants"})


@pytest.mark.parametrize("length_factor", [1, 100])
def test_secant_losses_do_not_limit_line_capacity(length_factor):
    # The first secant of a short line ends far beyond its rating
    n = pypsa.Network()
    n.add("Bus", ["a", "b"], v_nom=380)
    n.add(
        "Line",
        "ab",
        bus0="a",
        bus1="b",
        x=0.3 * length_factor,
        r=0.03 * length_factor,
        s_nom=1000,
    )
    n.add("Generator", "cheap", bus="a", p_nom=2000, marginal_cost=10)
    n.add("Generator", "expensive", bus="b", p_nom=2000, marginal_cost=1000)
    n.add("Load", "load", bus="b", p_set=1500)

    n.optimize(transmission_losses={"mode": "secants"})

    sol = n.model.solution
    assert (sol["Line-s"] + sol["Line-loss"]).sum() == pytest.approx(1000, rel=1e-4)
