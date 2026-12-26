# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: the ports of multiport units, their coefficients and delays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from pypsa.optimization.spec.render import snake
from pypsa.optimization.spec.sources import (
    SpecSources,
    blank,
    has_attribute,
    once,
    source,
)

if TYPE_CHECKING:
    from pypsa.components import Components
    from pypsa.components._types.mixin.multiports import _Multiport


@once
def port_table(s: SpecSources, c: Components) -> pd.DataFrame:
    """Return the ports of a multiport read long: one row per unit and set `bus<k>`, with its number `k`."""
    dim = snake(c.name)
    static = s.static(c)
    frames = []
    for k in sorted(map(int, c.ports)):
        col = f"bus{k}"
        present = ~blank(static[col])
        frames.append(
            pd.DataFrame(
                {
                    dim: static.index[present].to_numpy(dtype=object),
                    "port": k,
                    "bus": static.loc[present, col].to_numpy(),
                }
            )
        )
    columns = [dim, "port", "bus"]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


@source("port")
def _port_numbers(s: SpecSources, name: str) -> pd.Index:
    """Every port number a multiport unit of the build uses."""
    numbers = [
        port_table(s, c)["port"]
        for c in s.units.values()
        if hasattr(c, "_output_ports")
    ]
    return pd.Index(sorted(set().union(*numbers)), dtype=int)


@source("COMPONENT_port", "COMPONENT_port.bus")
def _ports(s: SpecSources, name: str, c: Components) -> pd.DataFrame:
    """Return each port, (unit, number), and for the mapping its bus."""
    ports = port_table(s, c).astype(object)
    return ports if name.endswith(".bus") else ports.drop(columns="bus")


def _port_attribute(
    s: SpecSources, c: _Multiport, name: str, prefix: str, unset: float = np.nan
) -> xr.DataArray:
    """Return the attribute `<prefix><port suffix>` over (unit, port), NaN where a unit has no such port.

    A port that has no such attribute, a Link's port 0, takes `unset`.
    """
    unit = snake(c.name)
    parts = []
    for k, group in port_table(s, c).groupby("port", sort=True):
        attr = f"{prefix}{c._port_suffix(k)}"
        if has_attribute(c, attr):
            da = s.da(c, attr)
        else:
            da = s.array(np.full(len(s.names(c)), unset), unit)
        parts.append(da.where(da[unit].isin(group[unit])).expand_dims(port=[k]))
    if not parts:
        return s.filled(name, np.nan)
    da = xr.concat(parts, dim="port").reindex(port=s.coords("port"))
    return s.frame(name, da)


@source("COMPONENT_COEF")
def _coefficient(s: SpecSources, name: str, c: _Multiport) -> xr.DataArray:
    return _port_attribute(s, c, name, c._coefficient_attr, unset=-1).astype(float)


@source("COMPONENT_port_delay")
def _port_delay(s: SpecSources, name: str, c: _Multiport) -> xr.DataArray:
    delay = _port_attribute(s, c, name, "delay", unset=0)
    return delay.astype(float).fillna(0)


@source("COMPONENT_delivery")
def _delivery(s: SpecSources, name: str, c: _Multiport) -> pd.DataFrame:
    return _deliveries(s, c).drop(columns="share")


@source("COMPONENT_delivery_share")
def _delivery_share(s: SpecSources, name: str, c: _Multiport) -> pd.DataFrame:
    return _deliveries(s, c).rename(columns={"share": name})


@once
def _deliveries(s: SpecSources, c: _Multiport) -> pd.DataFrame:
    """Each pair of snapshots a delayed port sends energy between, with the share of `get_delay_shares`."""
    unit = snake(c.name)
    static = s.static(c)
    ports = port_table(s, c)[[unit, "port"]]
    delay = s[f"{c.list_name}_port_delay"]
    at = (
        delay.indexes[unit].get_indexer(ports[unit]),
        delay.indexes["port"].get_indexer(ports["port"]),
    )
    ports = ports.assign(delay=delay.transpose(unit, "port").values[at], cyclic=True)
    for k, group in ports.groupby("port"):
        attr = f"cyclic_delay{c._port_suffix(k)}"
        if attr in static:
            cyclic = static[attr].reindex(group[unit]).to_numpy()
            ports.loc[group.index, "cyclic"] = cyclic
    delayed = ports[ports["delay"] > 0]
    frames = []
    for (d, cyc), group in delayed.groupby(["delay", "cyclic"]):
        pairs = c.get_delay_shares(s.network_index, d, bool(cyc))
        frames.append(
            pd.DataFrame(
                {
                    unit: np.repeat(group[unit].to_numpy(dtype=object), len(pairs)),
                    "port": np.repeat(group["port"].to_numpy(), len(pairs)),
                    "sent": np.tile(s.snapshots[pairs["source"]], len(group)),
                    "snapshot": np.tile(s.snapshots[pairs["target"]], len(group)),
                    "share": np.tile(pairs["share"], len(group)),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=[unit, "port", "sent", "snapshot", "share"])
    return pd.concat(frames, ignore_index=True)
