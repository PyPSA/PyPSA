# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import pytest


@pytest.mark.parametrize("segments", [1, 2])
def test_optimize_losses(scipy_network, segments):
    n = scipy_network
    n.c.lines.static.s_max_pu = 0.7
    n.c.lines.static.loc[["316", "527", "602"], "s_nom"] = 1715

    n.optimize(
        snapshots=n.snapshots[0],
        transmission_losses={"mode": "tangents", "segments": segments},
    )

    gen = (
        n.c.generators.dynamic.p.iloc[0].sum()
        + n.c.storage_units.dynamic.p.iloc[0].sum()
    )
    dem = n.c.loads.dynamic.p_set.iloc[0].sum()

    assert gen > 1.01 * dem, "For this example, losses should be greater than 1%"
    assert gen < 1.05 * dem, "For this example, losses should be lower than 5%"


def test_transmission_losses_rejects_int(scipy_network):
    with pytest.raises(TypeError, match="tangents"):
        scipy_network.optimize.create_model(transmission_losses=2)
