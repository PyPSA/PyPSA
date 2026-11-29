# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: the domains, zones and rows of flow-based market coupling."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from pypsa.optimization.flow_based import _build_domain
from pypsa.optimization.spec.sources import NetworkSources, source

if TYPE_CHECKING:
    import xarray as xr

    from pypsa.optimization.flow_based import _FlowBasedDomain

NO_DOMAIN = "flow_based"


def _domain(s: NetworkSources) -> _FlowBasedDomain | None:
    return s.memo("flow_based", lambda: _build_domain(s.n, s.network_index))


def _zone_domain(s: NetworkSources) -> pd.Series:
    """Map each zone bus to its flow-based domain."""
    domain = _domain(s)
    if domain is None:
        return pd.Series([], dtype=object)
    if domain.zone_domain is None:
        return pd.Series(NO_DOMAIN, index=pd.Index(domain.zones, dtype=object))
    return domain.zone_domain.astype(object)


@source("flow_based_domain")
def _flow_based_domains(s: NetworkSources, name: str) -> pd.Index:
    return pd.Index(_zone_domain(s).unique(), dtype=object)


@source("Bus_flow_based_domain")
def _bus_flow_based_domain(s: NetworkSources, name: str) -> pd.DataFrame:
    zones = _zone_domain(s)
    return pd.DataFrame(
        {
            "bus": zones.index.to_numpy(dtype=object),
            "flow_based_domain": zones.to_numpy(),
        },
        dtype=object,
    )


@source("Bus_flow_based_zone")
def _bus_flow_based_zone(s: NetworkSources, name: str) -> xr.DataArray:
    return s.array(s.coords("bus").isin(_zone_domain(s).index), "bus")


def _flow_based_array(s: NetworkSources, attr: str) -> xr.DataArray:
    """Read a GlobalConstraint array in the spec's dims, NaN off flow-based rows."""
    c = s.n.components.global_constraints
    da = c.da[attr]
    if "snapshot" in da.dims:
        da = da.isel(snapshot=s.positions)
    da = da.drop_vars([v for v in da.coords if v not in da.dims or v == "snapshot"])
    if "snapshot" in da.dims:
        da = da.assign_coords(snapshot=s.snapshots)
    rows = c._flow_based_names()
    da = da.where(da["name"].isin(rows))
    da = da.rename(name="global_constraint")
    da = s.over_scenarios(da)
    labels = s.coords("global_constraint").to_numpy(dtype=object)
    return da.reindex(global_constraint=labels)


@source("GlobalConstraint_ram")
def _ram(s: NetworkSources, name: str) -> xr.DataArray:
    if _domain(s) is None:
        return s.filled(name, np.nan)
    return _flow_based_array(s, "ram").astype(float)


@source("GlobalConstraint_zonal_ptdf", "GlobalConstraint_link_ptdf")
def _ptdf(s: NetworkSources, name: str) -> xr.DataArray:
    domain = _domain(s)
    if domain is None:
        return s.filled(name, np.nan)
    dim = "bus" if name.endswith("zonal_ptdf") else "Link"
    columns = domain.zones if dim == "bus" else domain.links
    ptdf = _flow_based_array(s, "zonal_ptdf").sel(bus=list(columns))
    ptdf = ptdf.rename(bus=dim).reindex({dim: s.coords(dim).to_numpy(dtype=object)})
    return ptdf.astype(float)
