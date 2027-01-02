# SPDX-License-Identifier: MIT
"""Check whether the planned dispatch stays reachable at rolling window ends."""

from __future__ import annotations

import argparse
import gc
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import family
import longer
from solve import environment, solve, write_record

import pypsa

if TYPE_CHECKING:
    from collections.abc import Iterable


def build(case: longer.Case) -> pypsa.Network:
    """Create a weighted network for one rolling-window experiment."""
    load, costs, rate, weights = longer.inputs(case)
    down = case[0] == "down"
    n = pypsa.Network()
    n.set_snapshots(range(len(load)))
    for col in ("objective", "generators", "stores"):
        n.snapshot_weightings[col] = weights
    n.add("Carrier", "AC")
    n.add("Bus", "bus", carrier="AC")
    n.add("Load", "load", bus="bus", carrier="AC", p_set=load)
    properties: list[dict[str, Any]] = [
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


def run(path: Path, selected: Iterable[longer.Case]) -> None:
    """Verify weighted cases and record the window boundaries in JSONL."""
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    logging.getLogger("linopy").setLevel(logging.ERROR)
    meta = environment()
    with path.open("x") as out:
        write_record(out, meta)
        for case in selected:
            _, h, overlap, _ = case
            record: dict[str, object] = {"case": list(case)}
            for mode in ("full", "plan", "bridge"):
                result, edges = solve(build(case), mode, h, overlap)
                sys.stdout.write(f"{case} {mode} {result['status']} {result['cost']}\n")
                sys.stdout.flush()
                longer.verify(case, mode, result, edges)
                record[mode] = result
                if mode == "bridge":
                    record["edges"] = edges
                gc.collect()
            write_record(out, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cases = list(longer.cases())
    if args.pilot:
        cases = [cases[2], cases[30]]
    run(args.out, cases)
