# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Use common methods for optimization problem definition with Linopy.

Snapshot naming convention
---------------------------
- `sns`: snapshots the current model build is constructed over, in the model's
  labelling (see `pypsa.optimization.window`).
- `window`: the build's `SnapshotWindow`, which maps those labels back to the
  network's.

`snapshots` is reserved for the public API (`n.optimize(snapshots=...)`,
`n.snapshots`); `"snapshot"` is the model dimension name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from deprecation import deprecated

from pypsa.constants import RE_PORTS

if TYPE_CHECKING:
    import xarray as xr

    from pypsa import Network
    from pypsa.components.table import Table

_DISPATCH: dict[str, list[str]] = {
    **dict.fromkeys(["Generator", "Link", "Process", "Store"], ["p"]),
    "StorageUnit": ["p_dispatch"],
}
COST_VARIABLES: dict[str, dict[str, list[str]]] = {
    "marginal_cost": _DISPATCH,
    "marginal_cost_quadratic": _DISPATCH,
    "marginal_cost_dispatch": {"Store": ["p", "p_store"]},
    "marginal_cost_store": {"Store": ["p_store"]},
    "marginal_cost_storage": {"Store": ["e"], "StorageUnit": ["state_of_charge"]},
    "spill_cost": {"Store": ["spill"], "StorageUnit": ["spill"]},
}
linear_cost_types = [
    "marginal_cost",
    "marginal_cost_dispatch",
    "marginal_cost_store",
    "marginal_cost_storage",
    "spill_cost",
]


def cost_variables(component: str, cost_type: str) -> pd.Index:
    """Get the operational variables of a component a cost type applies to."""
    return pd.Index(COST_VARIABLES[cost_type].get(component, []), name="variable")


@deprecated(
    deprecated_in="1.0.0",
    removed_in="2.0.0",
    details="Use xarray functionality instead (e.g. `ds.sel({dim: index}).rename({dim: index.name})`).",
)
def reindex(ds: xr.DataArray, dim: str, index: pd.Index) -> xr.DataArray:
    """Index a xarray.DataArray by a pandas.Index while renaming according to the new index name.

    Parameters
    ----------
    ds : xr.DataArray
        The input DataArray to reindex.
    dim : str
        The dimension name to reindex.
    index : pd.Index
        The new index to use for reindexing.

    Returns
    -------
    ds
        Reindexed dataarray with renamed dimension.

    """
    return ds.sel({dim: index}).rename({dim: index.name})


def _set_dynamic_data(
    n: Network, component: str | Table, attr: str, df: pd.DataFrame
) -> None:
    """Update values in time-dependent attribute of a component, by its name, or of a table from new dataframe."""
    c = n.components[component] if isinstance(component, str) else component
    if (attr not in c.dynamic) or (c.dynamic[attr].empty):
        c.dynamic[attr] = df.reindex(n.snapshots)

    else:
        current = c.dynamic[attr]
        index = df.index.union(current.index)
        columns = df.columns.union(current.columns)
        values = current.reindex(index=index, columns=columns).to_numpy(
            dtype=float, copy=True
        )
        block = np.ix_(index.get_indexer(df.index), columns.get_indexer(df.columns))
        update = df.to_numpy(dtype=float)
        values[block] = np.where(np.isnan(update), values[block], update)
        c.dynamic[attr] = pd.DataFrame(values, index=index, columns=columns)

    # Reindex to match network snapshots and component names
    result = c.dynamic[attr].reindex(n.snapshots, level="snapshot", axis=0)
    if n.has_scenarios:
        expected_columns = pd.MultiIndex.from_product(
            [n.scenarios, c.names], names=["scenario", "name"]
        )
        result = result.reindex(columns=expected_columns)
    else:
        # Preserve auxiliary dimensions (e.g. contingencies), using level="name"
        # Note that we don't have a case to preserve auxiliary dimensions
        # with stochastic dimension currently
        result = result.reindex(c.names, level="name", axis=1)

    c.dynamic[attr] = result.fillna(0.0)


def get_bus_counts(n: Network) -> pd.Series:
    """Count how often each bus appears in component bus columns.

    Parameters
    ----------
    n : Network
        The network to analyze.

    Returns
    -------
    pandas.Series
        Bus usage counts indexed by bus name.

    """
    all_buses = pd.Series(
        np.hstack(
            [np.ravel(c.static.filter(regex=RE_PORTS.pattern)) for c in n.components]
        )
    )
    all_buses = all_buses[all_buses != ""]
    return all_buses.value_counts()


@deprecated(
    deprecated_in="1.1.3",
    removed_in="2.0.0",
    details="Use `get_bus_counts(n).loc[lambda s: s > threshold].index` instead.",
)
def get_strongly_meshed_buses(n: Network, threshold: int = 45) -> pd.Series:
    """Get the buses which are strongly meshed in the network.

    Parameters
    ----------
    n : Network
        The network to analyze.
    threshold : int
        Number of attached components to be counted as strongly meshed.

    Returns
    -------
    pandas series of all meshed buses.

    """
    counts = get_bus_counts(n)
    results = counts.index[counts > threshold].rename("Bus")
    results = results.sort_values()
    return results
