# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: unit commitment, ramping and the state carried into a build."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from pypsa.optimization.spec._system import elapsed
from pypsa.optimization.spec.render import snake
from pypsa.optimization.spec.sources import SpecSources, once, source

if TYPE_CHECKING:
    from pypsa.components import Components


def _solved_before(s: SpecSources, c: Components, attr: str) -> xr.DataArray | None:
    """`attr` as solved over the snapshots before the build, or None in the first window."""
    start = int(s.positions[0])
    if not start or c.dynamic[attr].empty:
        return None
    raw = c.da[attr].isel(snapshot=slice(0, start))
    return s.unit_array(c, raw, snapshots=np.arange(start))


@once
def _status_before(s: SpecSources, c: Components) -> xr.DataArray:
    """Return the status each unit brings into the build. A unit that is not committable is on."""
    solved = _solved_before(s, c, "status")
    if solved is None:
        came_in_on = (s.da(c, "down_time_before") <= 0) & (
            s.da(c, "up_time_before") > 0
        )
        status = came_in_on * _modules_installed(s, "", c)
    else:
        status = solved.isel(snapshot=-1, drop=True)
    return status.where(s.da(c, "committable").astype(bool), 1.0)


@source("COMPONENT_committable_linearized")
def _committable_linearized(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """Return whether the commitment of each unit is relaxed, all of them under `linearized_unit_commitment`."""
    if s.linearized_unit_commitment:
        return s[f"{c.list_name}_committable"]
    return s.attribute(c, name)


@source("COMPONENT_p_min_pu_nonneg")
def _p_min_pu_nonneg(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    pu = s.da(c, "p_min_pu")
    return (pu >= 0).all([d for d in pu.dims if d != snake(c.name)])


@source("COMPONENT_modules_installed")
def _modules_installed(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    nom = c._operational_attrs["nom"]
    mod = s.da(c, f"{nom}_mod")
    modular = (mod > 0) & ~s.da(c, f"{nom}_extendable").astype(bool)
    return xr.where(modular, s.da(c, nom) / mod.where(mod > 0, 1), 1.0)


def _reach(s: SpecSources, durations: xr.DataArray, attr: str) -> xr.DataArray:
    """Return `Elapsed.<attr>` of each duration at each build snapshot."""
    clock, first = elapsed(s), int(s.positions[0])
    values, inverse = np.unique(durations.to_numpy(), return_inverse=True)
    found = np.stack([getattr(clock, attr)(v)[first:] for v in values])
    data = found[inverse.reshape(durations.shape)]
    return xr.DataArray(
        data,
        dims=(*durations.dims, "snapshot"),
        coords={**durations.coords, "snapshot": s.coords("snapshot")},
    )


@source("COMPONENT_min_up_window", "COMPONENT_min_down_window")
def _min_window(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """Return how many snapshots of the build the minimum time reaches back over."""
    kind = name.removeprefix(f"{c.list_name}_").split("_")[1]
    window = _reach(s, s.da(c, f"min_{kind}_time").astype(float), "window")
    return window.clip(max=s.step + 1)


@source("COMPONENT_up_time_brought_in", "COMPONENT_down_time_brought_in")
def _brought_in(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """How much of the start-ups (`up`) or shut-downs (`down`) before the build still bind."""
    kind = name.removeprefix(f"{c.list_name}_").partition("_")[0]
    clock, opening = elapsed(s), int(s.positions[0])
    minimum = s.da(c, f"min_{kind}_time").astype(float)
    modules = _modules_installed(s, "", c)
    up, down = (s.da(c, f"{k}_time_before").astype(float) for k in ("up", "down"))
    came_in_on = (down <= 0) & (up > 0)
    held, before = (came_in_on, up) if kind == "up" else (down > 0, down)
    solved = _solved_before(s, c, "status")
    origin = 0 if solved is not None else opening
    passed = s.array(clock.start[opening:] - clock.start[origin], "snapshot")
    same = s.array(clock.first[opening:] == clock.first[origin], "snapshot")
    bound = modules * (
        held & same & (passed + before < minimum - clock.tolerance(minimum.to_numpy()))
    )
    if solved is None:
        return bound
    since = _reach(s, minimum, "since")
    count = solved.sizes["snapshot"]
    solved = solved.rename(snapshot="lag").assign_coords(lag=np.arange(count))
    previous = solved.shift(lag=1).fillna(modules * came_in_on)
    switches = solved - previous if kind == "up" else previous - solved
    recent = switches.clip(min=0).isel(lag=slice(int(since.min()), None))
    if not recent.sizes["lag"]:
        return bound
    return bound + (recent * (recent.lag >= since)).sum("lag")


@source("COMPONENT_status_initial")
def _status_initial(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    return _status_before(s, c)


@source("COMPONENT_big_m")
def _big_m(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    names = c.committables.intersection(c.extendables)
    if names.empty:
        return s.filled(name, np.nan)
    values = c.get_committable_big_m_values(
        names, committable_big_m=s.committable_big_m
    )
    return s.unit_array(c, values).reindex({snake(c.name): s.names(c).to_numpy()})


@source("COMPONENT_modules_max")
def _modules_max(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    nom_max = s.da(c, f"{c._operational_attrs['nom']}_max")
    nom_max = nom_max.where(
        np.isfinite(nom_max), c._resolve_big_m_default(s.committable_big_m)
    )
    nom_mod = s.da(c, c._operational_attrs["nom_mod"])
    modular = s[f"{c.list_name}_build_mode"] == "modular"
    return xr.ufuncs.ceil(nom_max / nom_mod).where(modular, 1.0)


@source("COMPONENT_p_init")
def _p_init(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """Return the output carried into the build.

    It is the solved output of an earlier window, else `p_init` where the
    unit came in running and zero where it came in off.
    """
    solved = _solved_before(s, c, "p0" if c.name == "Link" else "p")
    if solved is None:
        status = _status_before(s, c)
        return s.da(c, "p_init").where(status > 0, 0.0)
    last = solved.isel(snapshot=-1, drop=True)
    return last.reindex({snake(c.name): s.names(c).to_numpy()})
