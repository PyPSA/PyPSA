# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: the labels, weightings and globals of system.yaml."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from pypsa.optimization.spec.sources import (
    NetworkSources,
    network_labels,
    of_scenario,
    source,
)

if TYPE_CHECKING:
    from pypsa.components import Components


@source("scenario", "snapshot", "period")
def _labels(s: NetworkSources, name: str) -> pd.Index:
    return getattr(s, f"{name}s")


@source("bus")
def _buses(s: NetworkSources, name: str) -> pd.Index:
    return network_labels(s.n.components.buses.names)


@source("carrier")
def _carriers(s: NetworkSources, name: str) -> pd.Index:
    """Every carrier a unit names, defined or not."""
    named = [
        c.static["carrier"].unique() for c in s.units.values() if "carrier" in c.static
    ]
    labels = pd.Index([], dtype=object)
    for carriers in [s.n.components.carriers.names, *named]:
        labels = labels.append(pd.Index(carriers).difference(labels))
    return pd.Index(labels.unique(), dtype=object)


@source("UNIT")
def _units(s: NetworkSources, name: str, c: Components) -> pd.Index:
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
def _snapshot_weighting(s: NetworkSources, name: str) -> xr.DataArray:
    weighting = s.n.snapshot_weightings[name.removeprefix("snapshot_weighting_")]
    return s.over_snapshots(weighting.iloc[s.positions].to_numpy(dtype=float))


@source("scenario_weight")
def _scenario_weight(s: NetworkSources, name: str) -> xr.DataArray:
    values = np.ones(1)
    if s.n.has_scenarios:
        values = s.n.scenario_weightings["weight"].reindex(s.scenarios).to_numpy(float)
    return xr.DataArray(values, coords={"scenario": s.scenarios}, dims="scenario")


@source("period_weighting_objective", "period_weighting_years")
def _period_weighting(s: NetworkSources, name: str) -> xr.DataArray:
    """Return a column of `investment_period_weightings`, one under a single period."""
    values = np.ones(len(s.periods))
    if s.multi_invest:
        weights = s.n.investment_period_weightings[
            name.removeprefix("period_weighting_")
        ]
        values = weights.reindex(s.periods).to_numpy(dtype=float)
    return xr.DataArray(values, coords={"period": s.periods}, dims="period")


@source("snapshot_period")
def _snapshot_period(s: NetworkSources, name: str) -> pd.DataFrame:
    return pd.DataFrame({"snapshot": s.snapshots, "period": s.period_of})


@source("transmission_losses")
def _transmission_losses(s: NetworkSources, name: str) -> bool:
    return s.transmission_losses is not None


@source("CVaR_alpha", "CVaR_omega")
def _cvar(s: NetworkSources, name: str) -> float | xr.DataArray:
    preference = getattr(s.n, "risk_preference", None) if s.n.has_scenarios else None
    if not preference:
        return xr.DataArray(np.nan)
    return float(preference[name.removeprefix("CVaR_")])


@source("Bus_attached")
def _bus_attached(s: NetworkSources, name: str) -> xr.DataArray:
    """Whether any active unit has a port at each bus, (bus, snapshot)."""
    buses = s.coords("bus")
    attached = np.zeros((len(buses), len(s.snapshots)), dtype=bool)
    for c in s.units.values():
        active = s.active(c).transpose(c._unit_dim, "snapshot").to_numpy()
        static = s.static(c)
        for port in c.ports:
            at = buses.get_indexer(static[f"bus{port}"].to_numpy(dtype=object))
            found = at != -1
            np.logical_or.at(attached, at[found], active[found])
    coords = {"bus": buses, "snapshot": s.coords("snapshot")}
    return xr.DataArray(attached, coords, ("bus", "snapshot"))
