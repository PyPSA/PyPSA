# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: the labels, weightings and globals of system.yaml."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from pypsa.elapsed import Elapsed
from pypsa.optimization.spec.render import snake
from pypsa.optimization.spec.sources import (
    SpecSources,
    network_labels,
    of_scenario,
    once,
    source,
)

if TYPE_CHECKING:
    from pypsa.components import Components


@once
def elapsed(s: SpecSources) -> Elapsed:
    """Return the clock over the snapshots before the build and those of the build."""
    segment = np.zeros(len(s.n.snapshots), dtype=int)
    if s.multi_invest:
        segment = s.n.snapshots.codes[0]
    hours = s.n.snapshot_weightings["stores"].to_numpy(dtype=float)
    if (np.diff(s.positions) <= 0).any():
        msg = "Ramp limits, minimum up and down times and maintenance need snapshots in the order of `n.snapshots`."
        raise ValueError(msg)
    before = np.arange(s.positions[0])
    return Elapsed.over(hours, segment).at(np.r_[before, s.positions])


def reach(s: SpecSources, durations: xr.DataArray, attr: str) -> xr.DataArray:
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


@source("scenario", "snapshot", "period")
def _labels(s: SpecSources, name: str) -> pd.Index:
    return getattr(s, f"{name}s")


@source("bus")
def _buses(s: SpecSources, name: str) -> pd.Index:
    return network_labels(s.n.components.buses.names)


@source("carrier")
def _carriers(s: SpecSources, name: str) -> pd.Index:
    """Every carrier a unit names, defined or not."""
    named = [
        c.static["carrier"].unique() for c in s.units.values() if "carrier" in c.static
    ]
    labels = pd.Index([], dtype=object)
    for carriers in [s.n.components.carriers.names, *named]:
        labels = labels.append(pd.Index(carriers).difference(labels))
    return pd.Index(labels.unique(), dtype=object)


@source("UNIT")
def _units(s: SpecSources, name: str, c: Components) -> pd.Index:
    """Return a component's active assets, as PyPSA builds them.

    A one-port unit at a bus the network lacks is left out, as PyPSA's
    nodal balance never reaches it.
    """
    names = network_labels(c.active_assets)
    if "bus" not in c.static:
        return names
    bus = of_scenario(c.static, s.n)["bus"].reindex(names)
    return names[bus.isin(s.n.c.buses.names).to_numpy()]


@source(
    "snapshot_weighting_objective",
    "snapshot_weighting_generators",
    "snapshot_weighting_stores",
)
def _snapshot_weighting(s: SpecSources, name: str) -> xr.DataArray:
    weighting = s.n.snapshot_weightings[name.removeprefix("snapshot_weighting_")]
    return s.array(weighting.iloc[s.positions].to_numpy(dtype=float), "snapshot")


@source("scenario_weight")
def _scenario_weight(s: SpecSources, name: str) -> xr.DataArray:
    values = np.ones(1)
    if s.n.has_scenarios:
        values = s.n.scenario_weightings["weight"].reindex(s.scenarios).to_numpy(float)
    return s.array(values, "scenario")


@source("period_weighting_objective", "period_weighting_years")
def _period_weighting(s: SpecSources, name: str) -> xr.DataArray:
    """Return a column of `investment_period_weightings`, one under a single period."""
    values = np.ones(len(s.periods))
    if s.multi_invest:
        weights = s.n.investment_period_weightings[
            name.removeprefix("period_weighting_")
        ]
        values = weights.reindex(s.periods).to_numpy(dtype=float)
    return s.array(values, "period")


@source("snapshot.period")
def _snapshot_period(s: SpecSources, name: str) -> pd.DataFrame:
    return pd.DataFrame({"snapshot": s.snapshots, "period": s.period_of})


@source("transmission_losses")
def _transmission_losses(s: SpecSources, name: str) -> bool:
    return s.transmission_losses is not None


@source("cvar_alpha", "cvar_omega")
def _cvar(s: SpecSources, name: str) -> float | xr.DataArray:
    preference = getattr(s.n, "risk_preference", None) if s.n.has_scenarios else None
    if not preference:
        return xr.DataArray(np.nan)
    return float(preference[name.removeprefix("cvar_")])


@source("buses_attached")
def _bus_attached(s: SpecSources, name: str) -> xr.DataArray:
    """Whether any active unit has a port at each bus, (bus, snapshot)."""
    buses = s.coords("bus")
    attached = np.zeros((len(buses), len(s.snapshots)), dtype=bool)
    for c in s.units.values():
        active = s.active(c).transpose(snake(c.name), "snapshot").to_numpy()
        static = s.static(c)
        for port in c.ports:
            at = buses.get_indexer(static[f"bus{port}"].to_numpy(dtype=object))
            found = at != -1
            np.logical_or.at(attached, at[found], active[found])
    return s.array(attached, ("bus", "snapshot"))


@source("snapshot_step")
def _snapshot_step(s: SpecSources, name: str) -> xr.DataArray:
    """Return the hours between the centres of the previous snapshot and each one."""
    return s.array(elapsed(s).step[int(s.positions[0]) :], "snapshot")
