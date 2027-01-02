# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""History across partial optimizations (#1995)."""

import pytest

import pypsa


def dispatch_network(load=100):
    n = pypsa.Network(snapshots=range(6))
    n.add("Bus", "b")
    n.add("Load", "load", bus="b", p_set=load)
    n.add(
        "Generator",
        "base",
        bus="b",
        p_nom=100,
        marginal_cost=1,
        p_init=100,
        ramp_limit_up=0.1,
    )
    n.add("Generator", "peak", bus="b", p_nom=100, marginal_cost=100)
    return n


@pytest.mark.parametrize("committable", [False, True])
def test_unsolved_gap(committable):
    n = dispatch_network()
    if committable:
        g = n.c.generators.static
        g.loc["base", "committable"] = True
        g.loc["base", "start_up_cost"] = 500
        g.loc["base", "up_time_before"] = 2
    n.optimize(n.snapshots[4:])
    n.optimize(n.snapshots[2:4])
    assert n.c.generators.dynamic.p["base"].iloc[2:4].tolist() == [100, 100]
    assert n.objective == pytest.approx(200)  # no additional start-up


@pytest.mark.parametrize(("first", "expected"), [(0, [10, 20]), (4, [100, 100])])
@pytest.mark.parametrize("fmt", ["memory", "netcdf", "csv"])
def test_solved_zero_or_gap(first, expected, fmt, tmp_path):
    # Both runs leave identical all-zero dispatch tables. Only a solved
    # snapshot 1 should make snapshot 2 ramp from zero.
    n = dispatch_network([0, 0, 100, 100, 0, 0])
    n.optimize(n.snapshots[first : first + 2])
    if fmt == "netcdf":
        path = tmp_path / "history.nc"
        n.export_to_netcdf(path)
        n = pypsa.Network(path)
    elif fmt == "csv":
        n.export_to_csv_folder(tmp_path)
        n = pypsa.Network(tmp_path)
    assert n.optimize(n.snapshots[2:4])[1] == "optimal"
    assert n.c.generators.dynamic.p["base"].iloc[2:4].tolist() == expected


def test_minimum_time_stops_at_gap():
    n = dispatch_network([0, 0, 100, 0, 0, 0])
    g = n.c.generators.static
    g.loc["base", "committable"] = True
    g.loc["base", ["up_time_before", "min_up_time", "p_min_pu"]] = [4, 3, 1]
    assert n.optimize(n.snapshots[2:3])[1] == "optimal"
    # The unit was already on before snapshot 2. The gap at 1 must not
    # create a fictitious start-up and force it to stay on at snapshot 3.
    assert n.optimize(n.snapshots[3:4])[1] == "optimal"
    assert n.c.generators.dynamic.status.at[3, "base"] == 0
