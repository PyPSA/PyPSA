# SPDX-License-Identifier: MIT
"""Order-sensitive LPF controls that apply to both baseline and proposed versions."""

import numpy as np
import pandas as pd
import pytest

import pypsa


@pytest.mark.parametrize("selection", ["full", "reversed", "subset", "single"])
@pytest.mark.parametrize("reverse_storage", [False, True])
def test_lpf_investment_period_schedule(selection: str, reverse_storage: bool) -> None:
    """Update the intended rows even when output storage is in another order."""
    n = pypsa.Network()
    n.set_snapshots(pd.MultiIndex.from_product([[2030, 2040], [1, 2, 3]]))
    n.add("Bus", ["load", "feed"])
    n.add("Line", "wire", bus0="feed", bus1="load", x=0.125)
    n.add("Generator", "ref", bus="feed", control="Slack")
    n.add("Load", "demand", bus="load", p_set=0.5)
    n.lpf()
    if reverse_storage:
        for component, key in [
            (n.c.buses, "p"),
            (n.c.buses, "v_ang"),
            (n.c.buses, "v_mag_pu"),
            (n.c.lines, "p0"),
            (n.c.lines, "p1"),
            (n.c.loads, "p"),
            (n.c.generators, "p"),
        ]:
            component.dynamic[key] = component.dynamic[key].iloc[::-1].copy()
    sel = {
        "full": n.snapshots,
        "reversed": n.snapshots[::-1],
        "subset": n.snapshots[[4, 0, 5]],
        "single": n.snapshots[[2]],
    }[selection]
    demand = pd.Series([4.0, 2.0, 6.0, 1.0, 3.0, 5.0], index=n.snapshots)
    n.c.loads.dynamic.p_set = demand.to_frame("demand")
    n.lpf(sel, skip_pre=True)
    target = demand.where(n.snapshots.isin(sel), 0.5)
    for actual, expected in [
        (n.c.lines.dynamic.p0["wire"], target),
        (n.c.lines.dynamic.p1["wire"], -target),
        (n.c.buses.dynamic.p["load"], -target),
        (n.c.buses.dynamic.p["feed"], target),
        (n.c.buses.dynamic.v_ang["load"], -target / 8),
        (n.c.loads.dynamic.p["demand"], target),
        (n.c.generators.dynamic.p["ref"], target),
    ]:
        np.testing.assert_allclose(
            actual.reindex(target.index), expected, rtol=0, atol=1e-12
        )
