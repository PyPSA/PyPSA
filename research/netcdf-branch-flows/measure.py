# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT
"""Measure complete files with a matched rewrite and verify reconstructed values."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4
import xarray as xr

from mirror import COMPONENTS, MARKER, compare, keys, omit, restore


def pairs(ds: xr.Dataset) -> dict:
    """Describe precisely which values the issue's array check compares."""
    result = {}
    for component in COMPONENTS:
        a, b = keys(component)
        item = compare(ds, component)
        details: dict[str, object] = {
            "positional": item.positional,
            "numeric": item.numeric,
            "byte_exact": item.exact,
            "zero_sign_changes": item.signed_zero_changes,
            "reason": item.reason,
        }
        if a in ds and b in ds:
            details.update(
                p0_shape=list(ds[a].shape),
                p1_shape=list(ds[b].shape),
                p1_dtype=str(ds[b].dtype),
                p1_uncompressed_bytes=ds[b].nbytes,
                p1_sha256=hashlib.sha256(ds[b].values.tobytes()).hexdigest(),
            )
        result[component] = details
    return result


def filters(path: Path) -> dict:
    """Record the filters that reached each stored flow variable."""
    answer = {}
    with netCDF4.Dataset(path) as ds:
        for group in COMPONENTS:
            for key in keys(group):
                if key not in ds.variables:
                    continue
                flags = ds.variables[key].filters()
                answer[key] = {
                    "level": int(flags["complevel"]),
                    "zlib": bool(flags["zlib"]),
                    "shuffle": bool(flags["shuffle"]),
                }
    return answer


def write_and_check(
    original: xr.Dataset, compact: xr.Dataset, path: Path, *, byte_exact: bool
) -> dict:
    """Measure a marked copy, reopen it and compare every labelled array."""
    compact.to_netcdf(path, engine="netcdf4")
    loaded = xr.load_dataset(path, decode_times=False, engine="netcdf4")
    rebuilt = restore(loaded)
    xr.testing.assert_identical(original, rebuilt)
    if byte_exact:
        for component in COMPONENTS:
            _, target = keys(component)
            if target in original and (
                original[target].values.tobytes() != rebuilt[target].values.tobytes()
            ):
                msg = f"Stored bytes changed in {target}"
                raise RuntimeError(msg)
    return {
        "bytes": path.stat().st_size,
        "omitted": loaded.attrs[MARKER].split(",") if MARKER in loaded.attrs else [],
        "labelled_dataset_equal": True,
        "p1_bytes_checked": byte_exact,
        "filters": filters(path),
    }


def benchmark(path: Path) -> dict:
    """Isolate rewriting effects from the savings due to omitting a series."""
    ds = xr.load_dataset(path, decode_times=False, engine="netcdf4")
    if MARKER in ds.attrs:
        msg = "Use a standard, unmodified PyPSA export"
        raise ValueError(msg)
    checks = pairs(ds)
    drop = [keys(k)[1] for k, status in checks.items() if status["positional"]]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        control = write_and_check(ds, ds, root / "control.nc", byte_exact=True)
        issue = root / "position.nc"
        ds.drop_vars(drop).to_netcdf(issue, engine="netcdf4")
        measured = {
            "source": {"bytes": path.stat().st_size, "filters": filters(path)},
            "rewrite": control,
            "position_only": {
                "bytes": issue.stat().st_size,
                "dropped_variables": drop,
                "filters": filters(issue),
            },
        }
        for key, numeric in (("strict", False), ("numeric", True)):
            trial = omit(ds, numeric=numeric)
            measured[key] = write_and_check(
                ds, trial, root / (key + ".nc"), byte_exact=not numeric
            )
        size = control["bytes"]
        for record in measured.values():
            for key, flags in record["filters"].items():
                if flags != measured["source"]["filters"][key]:
                    msg = f"Flow compression changed for {key}"
                    raise RuntimeError(msg)
            record["bytes_saved_vs_rewrite"] = size - record["bytes"]
    return {
        "hours": int(ds.sizes["snapshots"]),
        "components": checks,
        "files": measured,
        "note": (
            "The position-only measurement repeats the issue's size comparison. "
            "It has no reconstruction marker. Only strict and numeric are "
            "candidate round trips. Numeric disregards the sign of zero."
        ),
    }


def main() -> None:
    """Print the comparison as JSON without retaining reduced copies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.file), indent=2, sort_keys=True, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
