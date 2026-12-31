# SPDX-License-Identifier: MIT
"""A two-snapshot ramp counterexample for PyPSA/PyPSA#2285 at e46ee0d."""

import pypsa


def network():
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Carrier", "AC")
    n.add("Bus", "bus", carrier="AC")
    site = dict(bus="bus", carrier="AC")
    n.add("Load", "load", **site, p_set=1)
    n.add("Generator", "quota", **site, p_nom=1, e_sum_max=1, marginal_cost=1)
    n.add(
        "Generator",
        "slow",
        **site,
        p_nom=1,
        p_max_pu=[1, 0],
        ramp_limit_down=0.25,
        marginal_cost=2,
    )
    n.add("Generator", "flex", **site, p_nom=1, marginal_cost=[3, 10])
    return n


if __name__ == "__main__":
    n = network()
    assert n.optimize(solver_name="highs") == ("ok", "optimal")
    print("Full horizon", n.objective, n.c.generators.dynamic.p, sep="\n")
    for mode in ["bound", "plan"]:
        n = network()
        try:
            n.optimize.optimize_with_rolling_horizon(
                horizon=1, overlap=0, volume_limits=mode, solver_name="highs"
            )
        except RuntimeError as exc:
            if (
                mode != "plan"
                or "[1:1]" not in str(exc)
                or "infeasible" not in str(exc)
            ):
                raise
            print("Plan", exc, "First hour", n.c.generators.dynamic.p.loc[0], sep="\n")
        else:
            print(mode, n.c.generators.dynamic.p, sep="\n")
            if mode == "plan":
                raise AssertionError("Expected the second window to be infeasible")
