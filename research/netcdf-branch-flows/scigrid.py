# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT
"""Reproduce the four-week SciGRID example from PyPSA issue 2322."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pypsa

if TYPE_CHECKING:
    from pypsa.optimization.optimize import OptimizationAccessor

SOURCE = "https://data.pypsa.org/networks/examples/v1.4.0/scigrid_de.nc"
INPUT_SHA256 = "284850c8e922414f9da69ffda0623431148e0c28a3380ba370e4135ac5236500"


def schedule(source: Path, days: int) -> pypsa.Network:
    """Use the issue's capacity changes and two seeded daily multipliers."""
    if hashlib.sha256(source.read_bytes()).hexdigest() != INPUT_SHA256:
        msg = f"Expected the SciGRID file at {SOURCE}"
        raise ValueError(msg)
    if days not in range(1, 29):
        msg = "Choose 1 to 28 days"
        raise ValueError(msg)
    n = pypsa.Network(source)
    if len(n.snapshots) != 24:
        msg = "Expected a 24-hour reference day"
        raise ValueError(msg)
    n.c.lines.static["s_max_pu"] = 0.7
    n.c.lines.static.loc[["316", "527", "602"], "s_nom"] = 1715
    units = n.c.storage_units.static
    units["state_of_charge_initial"] = units.p_nom * units.max_hours / 2
    hours = pd.date_range("2011-01-01", periods=days * 24, freq="h")
    rng = np.random.default_rng(0)
    load_scale = rng.uniform(0.85, 1, size=28)[:days]
    availability_scale = rng.uniform(0.3, 1.1, size=28)[:days]
    demand = pd.concat([n.c.loads.dynamic.p_set * v for v in load_scale])
    availability = pd.concat(
        [
            (n.c.generators.dynamic.p_max_pu * v).clip(upper=1)
            for v in availability_scale
        ]
    )
    n.set_snapshots(hours)
    n.c.loads.dynamic.p_set = demand.set_axis(hours)
    n.c.generators.dynamic.p_max_pu = availability.set_axis(hours)
    return n


def optimize(n: pypsa.Network, output: Path) -> None:
    """Check the status of every window before retaining a benchmark file."""
    if output.exists():
        raise FileExistsError(output)
    completed: list[pd.Timestamp] = []
    accessor = type(n.optimize)
    solve = accessor.__call__

    def checked(
        self: OptimizationAccessor, snapshots: pd.Index, **kwargs: Any
    ) -> tuple[str, str]:
        status, condition = solve(self, snapshots, **kwargs)
        if (status, condition) != ("ok", "optimal"):
            msg = f"{snapshots[0]} ended with {status} / {condition}"
            raise RuntimeError(msg)
        completed.extend(snapshots)
        print(f"{snapshots[0]} to {snapshots[-1]} optimal", flush=True)  # noqa: T201
        return status, condition

    with patch.object(accessor, "__call__", checked):
        n.optimize.optimize_with_rolling_horizon(
            horizon=24,
            solver_name="highs",
            solver_options={"threads": 1},
            log_to_console=False,
        )
    if list(n.snapshots) != completed:
        msg = "Rolling windows did not account for every hour"
        raise RuntimeError(msg)
    for key in ("lines", "transformers"):
        series = n.c[key].dynamic
        for attr in ("p0", "p1"):
            frame = series[attr]
            if frame.empty or not np.isfinite(frame).all(axis=None):
                msg = f"Missing or invalid flow in {key}.{attr}"
                raise RuntimeError(msg)
    n.export_to_netcdf(output)
    print(  # noqa: T201
        json.dumps(
            {
                "input_sha256": INPUT_SHA256,
                "pypsa": pypsa.__version__,
                "hours": len(completed),
                "windows": len(completed) // 24,
                "lines": len(n.c.lines.static),
                "transformers": len(n.c.transformers.static),
                "bytes": output.stat().st_size,
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            },
            sort_keys=True,
        )
    )


def main() -> None:
    """Prepare and solve the reference problem. Print each window status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help=SOURCE)
    parser.add_argument("output", type=Path)
    parser.add_argument("--days", type=int, default=28)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR, force=True)
    optimize(schedule(args.input, args.days), args.output)


if __name__ == "__main__":
    main()
