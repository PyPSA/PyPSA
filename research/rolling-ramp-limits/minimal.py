# SPDX-License-Identifier: MIT
"""A two-snapshot ramp counterexample for PyPSA/PyPSA#2285 at e46ee0d."""

import sys

import pypsa


def network() -> pypsa.Network:
    """Build the two-hour case with a quota and a downward ramp limit."""
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Carrier", "AC")
    n.add("Bus", "bus", carrier="AC")
    n.add("Load", "load", bus="bus", carrier="AC", p_set=1)
    n.add(
        "Generator",
        "quota",
        bus="bus",
        carrier="AC",
        p_nom=1,
        e_sum_max=1,
        marginal_cost=1,
    )
    n.add(
        "Generator",
        "slow",
        bus="bus",
        carrier="AC",
        p_nom=1,
        p_max_pu=[1, 0],
        ramp_limit_down=0.25,
        marginal_cost=2,
    )
    n.add("Generator", "flex", bus="bus", carrier="AC", p_nom=1, marginal_cost=[3, 10])
    return n


if __name__ == "__main__":
    n = network()
    if n.optimize(solver_name="highs") != ("ok", "optimal"):
        msg = "Expected the full-horizon solve to be optimal"
        raise RuntimeError(msg)
    sys.stdout.write(f"Full horizon\n{n.objective}\n{n.c.generators.dynamic.p}\n")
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
            sys.stdout.write(
                f"Plan\n{exc}\nFirst hour\n{n.c.generators.dynamic.p.loc[0]}\n"
            )
        else:
            sys.stdout.write(f"{mode}\n{n.c.generators.dynamic.p}\n")
            if mode == "plan":
                msg = "Expected the second window to be infeasible"
                raise AssertionError(msg)
