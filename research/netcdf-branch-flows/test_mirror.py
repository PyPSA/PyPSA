# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT
"""Check both the experiment and PyPSA's actual serialized branch labels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from mirror import MARKER, compare, keys, omit, restore

if TYPE_CHECKING:
    from pathlib import Path


def pair(component: str = "lines", *, scenarios: bool = False) -> xr.Dataset:
    """Make named flows with unequal values and a signed zero."""
    a, b = keys(component)
    dims = ("snapshots", "scenario") if scenarios else ("snapshots",)
    coords = {"snapshots": [0, 1], a + "_i": ["A", "B"], b + "_i": ["A", "B"]}
    values = np.array([[16.0, 0.0], [-8.0, 14.0]])
    if scenarios:
        coords["scenario"] = ["low", "high"]
        values = np.stack([values, 2 * values], axis=1)
    return xr.Dataset(
        {
            a: ((*dims, a + "_i"), values),
            b: ((*dims, b + "_i"), -values),
        },
        coords=coords,
        attrs={"source": "local test"},
    )


@pytest.mark.parametrize("kind", ["lines", "transformers"])
@pytest.mark.parametrize("scenarios", [True, False])
def test_file_round_trip(tmp_path: Path, kind: str, scenarios: bool) -> None:
    initial = pair(kind, scenarios=scenarios)
    _, target = keys(kind)
    slim = omit(initial)
    assert slim.attrs[MARKER] == kind
    assert target not in slim
    assert target + "_i" not in slim.dims
    assert target in initial
    assert MARKER not in initial.attrs
    path = tmp_path / "slim.nc"
    slim.to_netcdf(path)
    loaded = xr.load_dataset(path)
    actual = restore(loaded)
    xr.testing.assert_identical(actual, initial)
    assert actual[target].values.tobytes() == initial[target].values.tobytes()
    assert MARKER in loaded.attrs
    assert target not in loaded


def test_both_components() -> None:
    ds = xr.merge([pair(), pair("transformers")])
    reduced = omit(ds)
    assert reduced.attrs[MARKER] == "lines,transformers"
    xr.testing.assert_identical(restore(reduced), ds)


@pytest.mark.parametrize("labels", [["B", "A"], ["A", "C"], ["A", "A"]])
def test_different_order_membership_and_duplicates(labels: list[str]) -> None:
    ds = pair().assign_coords(lines_t_p1_i=labels)
    result = compare(ds, "lines")
    assert result.positional
    assert not result.numeric
    xr.testing.assert_identical(omit(ds, numeric=True), ds)


def test_labels_missing() -> None:
    ds = pair().drop_vars("lines_t_p1_i")
    assert compare(ds, "lines").reason == "missing labels"


def test_axes_differ() -> None:
    ds = pair()
    ds["lines_t_p1"] = ds["lines_t_p1"].transpose()
    assert compare(ds, "lines").reason == "unexpected dimensions"


def test_different_dtype() -> None:
    ds = pair()
    ds["lines_t_p1"] = ds["lines_t_p1"].astype("float32")
    result = compare(ds, "lines")
    assert result.positional
    assert result.reason == "different dtypes"


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite(value: float) -> None:
    ds = pair()
    ds.lines_t_p0.values[0, 0] = value
    ds.lines_t_p1.values[0, 0] = -value
    assert compare(ds, "lines").reason == "non-finite values"
    xr.testing.assert_identical(omit(ds, numeric=True), ds)


def test_one_representable_step() -> None:
    ds = pair()
    ds.lines_t_p1.values[0, 0] = np.nextafter(-16.0, 0.0)
    assert np.allclose(ds.lines_t_p1, -ds.lines_t_p0)
    assert compare(ds, "lines").reason == "different values"
    xr.testing.assert_identical(omit(ds, numeric=True), ds)


def test_signed_zero() -> None:
    ds = pair()
    ds.lines_t_p1.values[0, 1] = 0.0
    status = compare(ds, "lines")
    assert status.numeric
    assert not status.exact
    assert status.signed_zero_changes == 1
    assert "lines_t_p1" in omit(ds)
    rebuilt = restore(omit(ds, numeric=True))
    xr.testing.assert_identical(rebuilt, ds)
    assert np.signbit(rebuilt.lines_t_p1.values[0, 1])
    assert not np.signbit(ds.lines_t_p1.values[0, 1])


def test_shared_dimension() -> None:
    ds = pair()
    ds["another_value"] = ds.lines_t_p1 * 2
    assert compare(ds, "lines").reason == "metadata or shared dimension"
    xr.testing.assert_identical(omit(ds), ds)


def test_extra_attribute() -> None:
    ds = pair()
    ds.lines_t_p1.attrs["units"] = "MW"
    xr.testing.assert_identical(omit(ds), ds)


@pytest.mark.parametrize("target", ["lines_t_p0", "lines_t_p1"])
def test_no_inference_on_older_input(target: str) -> None:
    ds = pair().drop_vars(target)
    assert compare(ds, "lines").reason == "missing series"
    xr.testing.assert_identical(restore(ds), ds)
    xr.testing.assert_identical(omit(ds), ds)


@pytest.mark.parametrize("marker", ["", "links", "lines,lines", "transformers", 1])
def test_invalid_marker(marker: str | int) -> None:
    ds = omit(pair()).assign_attrs({MARKER: marker})
    with pytest.raises(ValueError):
        restore(ds)


def test_no_overwrite() -> None:
    ds = pair().assign_attrs({MARKER: "lines"})
    with pytest.raises(ValueError, match="Inconsistent marker"):
        restore(ds)
    with pytest.raises(ValueError, match="already has"):
        omit(ds)


def test_link_never_selected() -> None:
    sample = pair()
    links = sample.rename(
        {
            k: k.replace("lines", "links")
            for k in sample.variables
            if isinstance(k, str) and k.startswith("lines_")
        }
    )
    with pytest.raises(ValueError, match="Unsupported component"):
        compare(links, "links")
    xr.testing.assert_identical(omit(links), links)
