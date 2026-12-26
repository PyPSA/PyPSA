# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: maintenance."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pypsa.optimization.spec._commitment import reach
from pypsa.optimization.spec.sources import SpecSources, source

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


@source("COMPONENT_maintenance_start_blocked")
def _maintenance_start_blocked(
    s: SpecSources, name: str, c: Components
) -> xr.DataArray:
    """Whether an event runs past the horizon, its period or the activity of the unit."""
    duration = s.da(c, "maintenance_duration").astype(float)
    last = reach(s, duration, "until") - int(s.positions[0])
    inactive = (~s.active(c)).cumsum("snapshot").broadcast_like(last)
    inactive = inactive.transpose(*last.dims)
    by_the_end = np.take_along_axis(inactive.to_numpy(), last.to_numpy(), axis=-1)
    cut = by_the_end > inactive
    blocked = cut | ~reach(s, duration, "fits")
    return s.active(c) & blocked & s[f"{c.list_name}_maintainable"]


@source("COMPONENT_maintenance_duration")
def _maintenance_duration(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    duration = s.da(c, "maintenance_duration").astype(float)
    return duration.where(s[f"{c.list_name}_maintainable"])
