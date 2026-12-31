# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT
"""Test the matched rewrite and the size-only control."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from measure import benchmark
from mirror import MARKER

if TYPE_CHECKING:
    from pathlib import Path


def dataset() -> xr.Dataset:
    flow = np.arange(32.0).reshape(16, 2)
    labels = ["a", "b"]
    return xr.Dataset(
        {
            "lines_t_p0": (("snapshots", "lines_t_p0_i"), flow),
            "lines_t_p1": (("snapshots", "lines_t_p1_i"), -flow),
        },
        coords={
            "lines_t_p0_i": labels,
            "lines_t_p1_i": labels,
            "snapshots": np.arange(16),
        },
    )


@pytest.mark.parametrize("zlib", [True, False])
def test_preserve_filters_and_input(tmp_path: Path, zlib: bool) -> None:
    original = dataset()
    path = tmp_path / "full.nc"
    original.to_netcdf(
        path, engine="netcdf4", encoding={v: {"zlib": zlib} for v in original.data_vars}
    )
    initial = path.read_bytes()
    result = benchmark(path)
    assert initial == path.read_bytes()
    assert result["hours"] == 16
    assert not result["components"]["transformers"]["byte_exact"]
    for run in result["files"].values():
        assert run["filters"]["lines_t_p0"]["zlib"] is zlib
        assert run["bytes_saved_vs_rewrite"] == (
            result["files"]["rewrite"]["bytes"] - run["bytes"]
        )
    assert result["files"]["strict"]["omitted"] == ["lines"]
    assert result["files"]["position_only"]["dropped_variables"] == ["lines_t_p1"]
    assert list(tmp_path.iterdir()) == [path]


def test_size_estimate_is_not_a_restore_test(tmp_path: Path) -> None:
    ds = dataset().assign_coords(lines_t_p1_i=["b", "a"])
    path = tmp_path / "swapped.nc"
    ds.to_netcdf(path)
    result = benchmark(path)
    assert result["files"]["strict"]["omitted"] == []
    assert result["files"]["numeric"]["omitted"] == []
    assert result["files"]["position_only"]["dropped_variables"] == ["lines_t_p1"]


def test_signed_zero_policy(tmp_path: Path) -> None:
    ds = dataset()
    ds.lines_t_p1.values[0, 0] = 0.0
    path = tmp_path / "zero.nc"
    ds.to_netcdf(path)
    result = benchmark(path)
    assert result["components"]["lines"]["zero_sign_changes"] == 1
    assert result["files"]["strict"]["omitted"] == []
    assert result["files"]["numeric"]["omitted"] == ["lines"]


def test_preexisting_marker_refused(tmp_path: Path) -> None:
    path = tmp_path / "untrusted.nc"
    dataset().assign_attrs({MARKER: "lines"}).to_netcdf(path)
    with pytest.raises(ValueError, match="unmodified"):
        benchmark(path)
