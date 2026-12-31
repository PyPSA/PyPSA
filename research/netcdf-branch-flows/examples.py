# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT
"""Demonstrate what a position-only mirror check can change on import."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import netCDF4
import numpy as np
import pandas as pd
import pypsa
import xarray as xr

from mirror import compare, keys, omit, restore

if TYPE_CHECKING:
    from collections.abc import Iterator


def artificial(case: str) -> pypsa.Network:
    """Set up adversarial results for serialization, without solving a grid."""
    n = pypsa.Network()
    n.set_snapshots(pd.Index([0, 1], name="snapshot"))
    n.add("Bus", ["a", "b"], v_nom=110)
    n.add("Line", ["A", "B"], bus0="a", bus1="b", x=8, r=1, s_nom=100)
    p0 = pd.DataFrame(
        [[15.0, 20.0], [25.0, 30.0]], columns=n.c.lines.static.index, index=n.snapshots
    )
    p1 = -p0
    if case == "different_membership":
        p0["B"] = 0.0
        p1["A"] = 0.0
        p1["B"] = -p0["A"]
    elif case == "different_order":
        p1.columns = p1.columns[::-1]
    elif case == "signed_zero":
        p0.iloc[0, 0] = p1.iloc[0, 0] = 0.0
    elif case == "one_step":
        p1.iloc[0, 0] = np.nextafter(p1.iloc[0, 0], 0.0)
    elif case != "identical":
        raise ValueError(case)
    n.c.lines.dynamic.p0 = p0
    n.c.lines.dynamic.p1 = p1
    return n


def power_flow(*, ac: bool) -> pypsa.Network:
    """Compare a solved linear flow and an AC flow with resistance."""
    n = pypsa.Network()
    n.set_snapshots(pd.Index([0, 1], name="snapshot"))
    n.add("Carrier", "AC")
    n.add("Bus", ["a", "b"], v_nom=110)
    n.add("Line", "A", bus0="a", bus1="b", x=8, r=1, s_nom=100)
    n.add("Generator", "supply", bus="a", p_nom=100, control="Slack")
    n.add("Load", "demand", bus="b", p_set=[15.0, 25.0])
    if ac:
        if not n.pf()["converged"].all(axis=None):
            msg = "AC example did not converge"
            raise RuntimeError(msg)
    else:
        n.lpf()
    return n


def cases() -> Iterator[tuple[str, pypsa.Network]]:
    """Keep edited examples separate from physically solved flows."""
    for case in (
        "different_membership",
        "different_order",
        "identical",
        "signed_zero",
        "one_step",
    ):
        yield case, artificial(case)
    yield "linear_power_flow", power_flow(ac=False)
    yield "ac_power_flow", power_flow(ac=True)


def labelled(path: Path) -> dict:
    """Read branch values back with PyPSA and retain their column names."""
    return pypsa.Network(path).c.lines.dynamic.p1.to_dict("list")


def check_network(n: pypsa.Network, directory: Path) -> dict:
    """Compare the unmodified file and both possible reconstructions."""
    left, right = keys("lines")
    raw = directory / "full.nc"
    n.export_to_netcdf(raw)
    data = xr.load_dataset(raw, decode_times=False)
    result = compare(data, "lines")
    recorded = labelled(raw)
    reduced = omit(data)
    temp = directory / "experimental.nc"
    reduced.to_netcdf(temp)
    rebuilt = restore(xr.load_dataset(temp, decode_times=False))
    xr.testing.assert_identical(data, rebuilt)
    if data[right].values.tobytes() != rebuilt[right].values.tobytes():
        msg = "The conservative reconstruction changed the stored bytes"
        raise RuntimeError(msg)
    candidate = directory / "restored.nc"
    rebuilt.to_netcdf(candidate)
    recovered = labelled(candidate)
    if recovered != recorded:
        msg = "The conservative reconstruction changed labelled values"
        raise RuntimeError(msg)
    naive = None
    if result.positional:
        substituted = data.drop_vars([right, right + "_i"])
        substituted[right] = -data[left].rename({left + "_i": right + "_i"})
        path = directory / "position.nc"
        substituted.to_netcdf(path)
        naive = labelled(path)
    return {
        "exported_p0_columns": data[left + "_i"].values.tolist(),
        "exported_p1_columns": data[right + "_i"].values.tolist(),
        "positional": result.positional,
        "reason": result.reason,
        "zero_sign_changes": result.signed_zero_changes,
        "omitted_in_strict_trial": right not in reduced,
        "baseline_p1": recorded,
        "position_only_p1": naive,
        "position_would_change_values": naive is not None and naive != recorded,
        "checked_p1": recovered,
    }


def filters(n: pypsa.Network, directory: Path) -> dict:
    """Read the actual HDF5 filters of a numeric data variable."""
    options = {
        "default": {},
        "explicit_none": {"compression": None},
        "empty_mapping": {"compression": {}},
        "level_one": {"compression": {"zlib": True, "complevel": 1}},
    }
    results = {}
    for name, kwargs in options.items():
        path = directory / (name + ".nc")
        n.export_to_netcdf(path, **kwargs)
        with netCDF4.Dataset(path) as file:
            var = file.variables["lines_t_p0"]
            settings = var.filters()
            results[name] = {
                "zlib": bool(settings["zlib"]),
                "level": int(settings["complevel"]),
                "shuffle": bool(settings["shuffle"]),
            }
    return results


def examples() -> dict:
    """Return the small file checks without keeping any NetCDF files."""
    observations = {}
    for name, n in cases():
        with TemporaryDirectory() as folder:
            observations[name] = check_network(n, Path(folder))
    with TemporaryDirectory() as folder:
        settings = filters(artificial("identical"), Path(folder))
    return {"examples": observations, "compression": settings}


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR, force=True)
    print(json.dumps(examples(), indent=2, sort_keys=True, allow_nan=False))  # noqa: T201
