# SPDX-License-Identifier: MIT
"""Run the analytic two-snapshot family against the exact source of PR #2285."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import re
from pathlib import Path

import highspy
import linopy
import numpy as np
import pandas as pd
import pypsa
from pypsa.optimization import abstract

import family
from bridge import Observer

COMMIT = "e46ee0d1db4a5c6d7e9f51f64fb30641b21b92aa"
DIGEST = "01aef50a26f92a4a923f835337a0049a5a2ffdd7a4a81233037d0a8405631575"
SOLVER = dict(solver_name="highs", solver_options={"threads": 1}, log_to_console=False)


def environment():
    digest = hashlib.sha256(Path(abstract.__file__).read_bytes()).hexdigest()
    if digest != DIGEST or not __debug__:
        raise RuntimeError("Check out the documented revision and run without -O")
    return {
        "target": COMMIT,
        "abstract_sha256": digest,
        "linopy": linopy.__version__,
        "highs": highspy.Highs().version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def build(side, a, d):
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Carrier", "AC")
    n.add("Bus", "bus", carrier="AC")
    n.add("Load", "load", bus="bus", carrier="AC", p_set=1 if side == "down" else 2)
    prices = family.costs(side)
    properties = [
        {"e_sum_max": 1} if side == "down" else {"e_sum_min": 1},
        {"p_max_pu": [1, a], "ramp_limit_down": d}
        if side == "down"
        else {"p_min_pu": [0, 1 - a], "ramp_limit_up": d},
        {},
    ]
    for j, name in enumerate(family.NAMES):
        n.add(
            "Generator",
            name,
            bus="bus",
            carrier="AC",
            p_nom=1,
            marginal_cost=[row[j] for row in prices],
            **properties[j],
        )
    return n


def dispatch(n, count=None):
    return (
        n.c.generators.dynamic.p.loc[:, family.NAMES].iloc[:count].to_numpy().tolist()
    )


def solve(n, mode, horizon=1, overlap=0):
    observer = Observer(n, enable=mode == "bridge")
    params = dict(SOLVER, extra_functionality=observer)
    failed = None
    original = n.c.generators.static[["e_sum_min", "e_sum_max"]].copy()
    if mode == "full":
        status = n.optimize(**params)
        assert status == ("ok", "optimal"), status
    else:
        try:
            n.optimize.optimize_with_rolling_horizon(
                horizon=horizon,
                overlap=overlap,
                volume_limits="bound" if mode == "bound" else "plan",
                **params,
            )
        except RuntimeError as exc:
            match = re.search(
                r"window \[(\d+):(\d+)\] failed with status warning and condition infeasible\b",
                str(exc),
            )
            if not match:
                raise
            failed = list(map(int, match.groups()))
    pd.testing.assert_frame_equal(
        n.c.generators.static[["e_sum_min", "e_sum_max"]], original
    )
    plan = observer.planning_copy
    result = {
        "status": "infeasible" if failed else "optimal",
        "failed_window": failed,
        "windows": observer.windows,
        "pre_solves": observer.pre_solves,
        "bridges": len(observer.edges),
        "plan": None if plan is None else dispatch(plan),
        "p": dispatch(n, failed[0] if failed else None),
        "cost": None,
    }
    if not failed:
        prices = n.c.generators._as_dynamic("marginal_cost", n.snapshots)
        weights = n.snapshot_weightings.objective
        p = n.c.generators.dynamic.p
        result["cost"] = float((p * prices).sum(axis=1).dot(weights))
        if mode == "full":
            assert family.near(result["cost"], n.objective)
    return result, observer.edges


def run(path, selected):
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    logging.getLogger("linopy").setLevel(logging.ERROR)
    meta = environment()
    with path.open("x") as out:
        print(json.dumps(meta), file=out, flush=True)
        for case in selected:
            record = {"case": list(case)}
            for mode in family.MODES:
                result, _ = solve(build(*case), mode)
                print(case, mode, result["status"], result["cost"], flush=True)
                family.verify_result(case, mode, result)
                record[mode] = result
                gc.collect()
            print(json.dumps(record, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cases = list(family.cases())
    if args.pilot:
        cases = [cases[i] for i in [0, 23]]
    run(args.out, cases)
