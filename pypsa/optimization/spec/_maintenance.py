# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: maintenance."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pypsa.optimization.spec._system import reach
from pypsa.optimization.spec.sources import SpecSources, once, source

if TYPE_CHECKING:
    import xarray as xr

    from pypsa.components import Components


@source("COMPONENT_maintainable")
def _maintainable(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """Whether a unit is maintainable in any scenario."""
    return s.da(c, "maintainable").astype(bool).any("scenario")


@source("COMPONENT_maintenance_snapshots")
def _maintenance_snapshots(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    duration = s.da(c, "maintenance_duration").astype(float)
    return reach(s, duration, "window").clip(max=s.step + 1)


@once
def _events(s: SpecSources, c: Components) -> tuple[xr.DataArray, xr.DataArray]:
    """Return the last snapshot of an event that starts in each one, and whether it may start there.

    It may not run past the horizon, its period or the activity of the unit.
    """
    duration = s.da(c, "maintenance_duration").astype(float)
    last = reach(s, duration, "until") - int(s.positions[0])
    active = s.active(c).broadcast_like(last).transpose(*last.dims)
    inactive = (~active).cumsum("snapshot")
    by_the_end = np.take_along_axis(inactive.to_numpy(), last.to_numpy(), axis=-1)
    whole = active & (by_the_end == inactive) & reach(s, duration, "fits")
    return last, whole & s[f"{c.list_name}_maintainable"]


@source("COMPONENT_maintenance_start_blocked")
def _maintenance_start_blocked(
    s: SpecSources, name: str, c: Components
) -> xr.DataArray:
    _, may_start = _events(s, c)
    return s.active(c) & ~may_start & s[f"{c.list_name}_maintainable"]


@source("COMPONENT_maintenance_events_max")
def _maintenance_events_max(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """Count the events that fit if each starts as soon as the one before it ends."""
    last, may_start = _events(s, c)
    count = free = last.isel(snapshot=0, drop=True) * 0
    while (left := may_start & (s.step >= free)).any():
        some = left.any("snapshot")
        end = last.isel(snapshot=left.argmax("snapshot"), drop=True)
        count = count + some
        free = (end + 1).where(some, last.sizes["snapshot"])
    return count


@source("COMPONENT_maintenance_duration")
def _maintenance_duration(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    duration = s.da(c, "maintenance_duration").astype(float)
    return duration.where(s[f"{c.list_name}_maintainable"])
