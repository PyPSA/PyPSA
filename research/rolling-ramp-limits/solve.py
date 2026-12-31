# SPDX-License-Identifier: MIT
"""Run the analytic two-snapshot family against the exact source of PR #2285."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import family
import highspy
import linopy
import numpy as np
import pandas as pd
from bridge import Observer

import pypsa
from pypsa.optimization import abstract

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

COMMIT = "e46ee0d1db4a5c6d7e9f51f64fb30641b21b92aa"
DIGEST = "01aef50a26f92a4a923f835337a0049a5a2ffdd7a4a81233037d0a8405631575"
SOLVER = {
    "solver_name": "highs",
    "solver_options": {"threads": 1},
    "log_to_console": False,
}


def environment() -> dict[str, str]:
    """Check the planning code revision and record solver package versions."""
    digest = hashlib.sha256(Path(abstract.__file__).read_bytes()).hexdigest()
    if digest != DIGEST or not __debug__:
        msg = "Check out the documented revision and run without -O"
        raise RuntimeError(msg)
    return {
        "target": COMMIT,
        "abstract_sha256": digest,
        "linopy": linopy.__version__,
        "highs": highspy.Highs().version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def build(side: str, a: float, d: float) -> pypsa.Network:
    """Construct a two-hour network with the requested availability and ramp."""
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Carrier", "AC")
    n.add("Bus", "bus", carrier="AC")
    n.add("Load", "load", bus="bus", carrier="AC", p_set=1 if side == "down" else 2)
    prices = family.costs(side)
    properties: list[dict[str, Any]] = [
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


def dispatch(n: pypsa.Network, count: int | None = None) -> list[list[float]]:
    """Extract solved dispatch in the fixed generator order."""
    return (
        n.c.generators.dynamic.p.loc[:, family.NAMES].iloc[:count].to_numpy().tolist()
    )


def solve(
    n: pypsa.Network, mode: str, horizon: int = 1, overlap: int = 0
) -> tuple[family.Result, list[dict[str, float]]]:
    """Run a fresh network, retaining the solved prefix if a window fails."""
    observer = Observer(n, enable=mode == "bridge")
    params: dict[str, Any] = {**SOLVER, "extra_functionality": observer}
    failed = None
    original = n.c.generators.static[["e_sum_min", "e_sum_max"]].copy()
    if mode == "full":
        status = n.optimize(**params)
        if status != ("ok", "optimal"):
            msg = f"Unexpected full-horizon status: {status}"
            raise RuntimeError(msg)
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
    result: family.Result = {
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
            family.require(
                n.objective is not None and family.near(result["cost"], n.objective),
                "Recomputed cost differs from solver objective",
            )
    return result, observer.edges


def write_record(out: TextIO, record: Mapping[str, object]) -> None:
    """Flush each JSON record so interrupted runs retain complete cases."""
    out.write(json.dumps(record, allow_nan=False) + "\n")
    out.flush()


def run(path: Path, selected: Iterable[family.Case]) -> None:
    """Collect and verify the selected two-hour cases in a new JSONL file."""
    logging.getLogger("pypsa").setLevel(logging.ERROR)
    logging.getLogger("linopy").setLevel(logging.ERROR)
    meta = environment()
    with path.open("x") as out:
        write_record(out, meta)
        for case in selected:
            record: dict[str, object] = {"case": list(case)}
            for mode in family.MODES:
                result, _ = solve(build(*case), mode)
                sys.stdout.write(f"{case} {mode} {result['status']} {result['cost']}\n")
                sys.stdout.flush()
                family.verify_result(case, mode, result)
                record[mode] = result
                gc.collect()
            write_record(out, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cases = list(family.cases())
    if args.pilot:
        cases = [cases[i] for i in [0, 23]]
    run(args.out, cases)
