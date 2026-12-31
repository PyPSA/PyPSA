# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT
"""Check PyPSA branch-flow pairs and test reconstruction on temporary datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

COMPONENTS = ("lines", "transformers")
MARKER = "research_p1_from_p0"


@dataclass(frozen=True)
class Comparison:
    """Keep the positional test distinct from labelled and byte equality."""

    reason: str
    positional: bool | None = None
    signed_zero_changes: int = 0

    @property
    def numeric(self) -> bool:
        """Report eligibility if the sign of a zero is immaterial."""
        return self.reason in {"identical", "zero signs differ"}

    @property
    def exact(self) -> bool:
        """Require identical floating-point bytes after negation."""
        return self.reason == "identical"


def keys(component: str) -> tuple[str, str]:
    """Limit the experiment to two-terminal passive branches."""
    if component not in COMPONENTS:
        msg = f"Unsupported component {component}"
        raise ValueError(msg)
    return component + "_t_p0", component + "_t_p1"


def compare(ds: xr.Dataset, component: str) -> Comparison:
    """Check the arrays *after* PyPSA has filtered default-valued columns."""
    source, target = keys(component)
    if source not in ds.data_vars or target not in ds.data_vars:
        return Comparison("missing series")
    a, b = ds[source], ds[target]
    if a.dtype.kind != "f" or b.dtype.kind != "f":
        return Comparison("non-floating values")
    expected = -a.values
    positional = bool(np.array_equal(b.values, expected))
    if a.dtype != b.dtype:
        return Comparison("different dtypes", positional)
    if a.size == 0 or not a.dims or not b.dims:
        return Comparison("empty or scalar series", positional)
    i, j = source + "_i", target + "_i"
    if (
        a.dims[-1] != i
        or b.dims[-1] != j
        or a.dims[:-1] not in {("snapshots",), ("snapshots", "scenario")}
        or a.dims[:-1] != b.dims[:-1]
    ):
        return Comparison("unexpected dimensions", positional)
    if i not in a.indexes or j not in b.indexes:
        return Comparison("missing labels", positional)
    if not a.indexes[i].is_unique or not b.indexes[j].is_unique:
        return Comparison("duplicate labels", positional)
    if not a[i].rename({i: j}).rename(j).identical(b[j]):
        return Comparison("different labels or order", positional)
    if (set(a.coords) - set(a.dims)) or (set(b.coords) - set(b.dims)):
        return Comparison("auxiliary coordinates", positional)
    if (
        a.attrs
        or b.attrs
        or any(j in ds[k].dims for k in ds.variables if k not in {j, target})
    ):
        return Comparison("metadata or shared dimension", positional)
    if not np.isfinite(expected).all() or not np.isfinite(b.values).all():
        return Comparison("non-finite values", positional)
    if not positional:
        return Comparison("different values", positional)
    differences = int(np.count_nonzero(np.signbit(b.values) != np.signbit(expected)))
    if differences:
        return Comparison("zero signs differ", True, differences)
    if b.values.tobytes() != expected.tobytes():
        return Comparison("different bytes", True)
    return Comparison("identical", True)


def omit(ds: xr.Dataset, *, numeric: bool = False) -> xr.Dataset:
    """Emulate a marked omission in a temporary copy for measurement."""
    if MARKER in ds.attrs:
        msg = "The input already has a marker"
        raise ValueError(msg)
    selected = []
    remove = []
    for component in COMPONENTS:
        result = compare(ds, component)
        if result.exact or (numeric and result.numeric):
            selected.append(component)
            _, right = keys(component)
            remove.extend([right, right + "_i"])
    if not selected:
        return ds.copy(deep=False)
    return ds.drop_vars(remove).assign_attrs({MARKER: ",".join(selected)})


def restore(ds: xr.Dataset) -> xr.Dataset:
    """Read the experiment marker without guessing anything about old files."""
    out = ds.copy(deep=False)
    if MARKER not in ds.attrs:
        return out
    marker = ds.attrs[MARKER]
    if not isinstance(marker, str) or len(marker) > len(",".join(COMPONENTS)):
        msg = "Invalid component marker"
        raise ValueError(msg)
    targets = marker.split(",")
    if len(set(targets)) != len(targets):
        msg = "Repeated component marker"
        raise ValueError(msg)
    for name in targets:
        left, right = keys(name)
        if left not in out.data_vars or right in out or right + "_i" in out.dims:
            msg = f"Inconsistent marker for {name}"
            raise ValueError(msg)
        out[right] = -out[left].rename({left + "_i": right + "_i"})
        if not compare(out, name).exact:
            msg = f"Unexpected source for {name}"
            raise ValueError(msg)
    del out.attrs[MARKER]
    return out
