# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: unit commitment, ramping and the state carried into a build."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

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
def _history(s: SpecSources, c: Components) -> xr.DataArray:
    """Return the status of each unit at the `lag` snapshots before the build, newest first.

    Solved snapshots of earlier windows are read as solved, fractions included;
    the time before the network's first snapshot is rebuilt from
    `up_time_before` and `down_time_before`, the latter winning: a fixed
    modular unit that was on had all its installed modules on. A unit that is
    not committable is on.
    """
    minimum = [s.da(c, f"min_{k}_time") for k in ("up", "down")]
    length = int(max([1, *(m.max().item() for m in minimum if m.size)])) + 1
    solved = _solved_before(s, c, "status")
    count = 0 if solved is None else min(solved.sizes["snapshot"], length)
    lag = xr.DataArray(np.arange(1, length - count + 1), dims="lag")
    up = s.da(c, "up_time_before")
    down = s.da(c, "down_time_before")
    before = xr.where(down > 0, lag > down, lag <= up) * _modules_installed(s, "", c)
    parts = [before.assign_coords(lag=lag + count)]
    if solved is not None and count:
        recent = solved.isel(snapshot=slice(-count, None))
        recent = recent.isel(snapshot=slice(None, None, -1)).rename(snapshot="lag")
        parts.insert(0, recent.assign_coords(lag=np.arange(1, count + 1)))
    stacked = xr.concat(parts, dim="lag")
    return stacked.where(s.da(c, "committable").astype(bool), 1.0)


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


@source("COMPONENT_min_up_time", "COMPONENT_min_down_time")
def _min_time(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """Return the minimum time, at most the horizon: a longer window reads nothing more."""
    return s.attribute(c, name).clip(max=len(s.snapshots))


@source("COMPONENT_up_time_brought_in", "COMPONENT_down_time_brought_in")
def _brought_in(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """How much of the start-ups (`up`) or shut-downs (`down`) before the build still bind.

    A switch at lag `l` binds a snapshot at position `p` while `l + p` is
    below the minimum up or down time.
    """
    kind = name.removeprefix(f"{c.list_name}_").partition("_")[0]
    status = _history(s, c)
    switches = status - status.shift(lag=-1)
    switches = switches.isel(lag=slice(None, -1))
    past = (switches if kind == "up" else -switches).clip(min=0)
    minimum = s.da(c, f"min_{kind}_time")
    return (past * (past.lag + s.step < minimum)).sum("lag")


@source("COMPONENT_status_initial")
def _status_initial(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    return _history(s, c).sel(lag=1, drop=True)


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
        status = _history(s, c).sel(lag=1, drop=True)
        return s.da(c, "p_init").where(status > 0, 0.0)
    last = solved.isel(snapshot=-1, drop=True)
    return last.reindex({snake(c.name): s.names(c).to_numpy()})
