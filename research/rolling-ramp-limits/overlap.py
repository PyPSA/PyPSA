# SPDX-License-Identifier: MIT
"""Check whether the planned dispatch stays reachable at rolling window ends."""

import argparse
import gc
import json
import logging
from pathlib import Path

import pypsa

import family
import longer
from solve import environment, solve


def build(case):
    load, costs, rate, weights = longer.inputs(case)
    down = case[0] == "down"
    n = pypsa.Network()
    n.set_snapshots(range(len(load)))
    for col in ("objective", "generators", "stores"):
        n.snapshot_weightings[col] = weights
    n.add("Carrier", "AC")
    n.add("Bus", "bus", carrier="AC")
    n.add("Load", "load", bus="bus", carrier="AC", p_set=load)
    properties = [
        {"e_sum_max": weights[-1]} if down else {"e_sum_min": sum(weights[:-1])},
        {"ramp_limit_down": rate, "p_max_pu": [1] * (len(load) - 1) + [0]}
        if down
        else {"ramp_limit_up": rate, "p_min_pu": [0] * (len(load) - 1) + [1]},
        {},
    ]
    for i, name in enumerate(family.NAMES):
        n.add(
            "Generator",
            name,
            bus="bus",
            carrier="AC",
            p_nom=1.0,
            marginal_cost=[row[i] for row in costs],
            **properties[i],
        )
    return n


def run(path, selected):
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    logging.getLogger("linopy").setLevel(logging.ERROR)
    meta = environment()
    with path.open("x") as out:
        print(json.dumps(meta), file=out, flush=True)
        for case in selected:
            _, h, overlap, _ = case
            record = {"case": list(case)}
            for mode in ("full", "plan", "bridge"):
                result, edges = solve(build(case), mode, h, overlap)
                print(case, mode, result["status"], result["cost"], flush=True)
                longer.verify(case, mode, result, edges)
                record[mode] = result
                if mode == "bridge":
                    record["edges"] = edges
                gc.collect()
            print(json.dumps(record, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cases = list(longer.cases())
    if args.pilot:
        cases = [cases[2], cases[30]]
    run(args.out, cases)
