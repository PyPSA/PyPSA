# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Numerical scaling of the built model.

It owns the factor of each column and row, which PyPSA derives from
`Bus.scaling`, `GlobalConstraint.scaling` and the `objective_scaling`
argument by the scaling rule of each variable and constraint. linopy
transforms solutions, duals and the objective back to original units.

This module states the contract of the `scaling:` field of a spec entry.
A variable names the rule of its columns, a constraint that of its rows,
a piecewise curve that of the rows that hold its cost (`COST_ROWS`).
`render.SCALINGS` lists the rules each section allows:

- `bus`: `Bus.scaling` of the bus of each unit;
- `objective`: the objective factor;
- `global`: `GlobalConstraint.scaling`;
- `cycle`: per row of Kirchhoff's voltage law, the largest factor of the
  branches in its cycle;
- `carrier`: per carrier, the geometric mean of the smallest and largest
  factor of its expandable assets;
- `none`: `1`.

Without `scaling:`, a variable takes `bus` if it is continuous, spans the
units of a one-port or branch and is no variable of a piecewise curve. A
constraint takes `bus` if it spans the units of a one-port, a branch or
`Bus` and is no row of `WEIGHT_ROWS`. Any other entry takes `none`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import xarray as xr

from pypsa.components.common import invariant
from pypsa.optimization.spec._passive_branch import cycle_scaling
from pypsa.optimization.spec.render import renamer, select_formulated

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd
    from linopy import Model
    from linopy.constraints import Constraint
    from linopy.variables import Variable

    from pypsa import Network
    from pypsa.optimization.spec.render import Scalings
    from pypsa.optimization.spec.sources import NetworkSources

KVL = "Kirchhoff-Voltage-Law"


def _global_factors(n: Network, names: pd.Index) -> xr.DataArray | float:
    """Return the row factors of the global constraints `names`.

    Parameters
    ----------
    n : pypsa.Network
        Network with `GlobalConstraint.scaling` defined.
    names : pd.Index
        Names of the global constraints.

    Returns
    -------
    xarray.DataArray | float
        `GlobalConstraint.scaling` over `name`, or `1.0` if all factors are `1`
        so that unscaled models stay unchanged.

    Raises
    ------
    ValueError
        If a factor is not finite and positive, or differs across scenarios.

    """
    factors = invariant(n.c.global_constraints.static.scaling).reindex(names)
    invalid = ~np.isfinite(factors) | (factors <= 0)
    if invalid.any():
        msg = f"GlobalConstraint.scaling must be finite and positive, got:\n{factors[invalid]}"
        raise ValueError(msg)
    if (factors == 1).all():
        return 1.0
    return xr.DataArray(factors.rename("scaling").rename_axis("name"))


def _check_sub_networks(n: Network) -> None:
    """Raise if buses of one sub-network carry different `Bus.scaling` factors.

    Parameters
    ----------
    n : pypsa.Network
        Network with determined topology.

    Raises
    ------
    ValueError
        If buses of one sub-network carry different factors.

    """
    scaling = invariant(n.c.buses.static.scaling)
    sub_network = invariant(n.c.buses.static.sub_network)
    mixed = scaling.groupby(sub_network).nunique().loc[lambda s: s > 1]
    if not mixed.empty:
        msg = (
            "Buses of one sub-network must share the same `Bus.scaling`, since "
            f"Kirchhoff voltage law rows mix their flows. Mixed: {list(mixed.index)}"
        )
        raise ValueError(msg)


#: The rows of a piecewise curve that hold only its weights and binaries.
WEIGHT_ROWS = {"active_bound", "binary_order", "delta_bound", "fill_order"}
#: The rows of a cost curve that hold the cost: its chords and its `cost` link, gated or not.
COST_ROWS = ("chord", "cost", "cost_ungated")


class Rules(NamedTuple):
    """The scaling rule of each variable and constraint that states one, by PyPSA name."""

    columns: dict[str, str]
    rows: dict[str, str]


def rules(scalings: Scalings, rename: Callable[[str], str]) -> Rules:
    """Return the scaling rules the spec states by the PyPSA name of what they scale.

    The rule of a piecewise curve goes to the rows of `COST_ROWS` it expands into.
    """
    found = Rules({}, {})
    for (section, key), rule in scalings.items():
        if section == "variables":
            found.columns[rename(key)] = rule
        elif section == "constraints":
            found.rows[rename(key)] = rule
        else:
            found.rows.update({rename(f"{key}_{kind}"): rule for kind in COST_ROWS})
    return found


def _column_rule(name: str, var: Variable, n: Network, rules: Rules) -> str:
    """Return the scaling rule of the variable `name`: its `scaling:`, else the default."""
    if name in rules.columns:
        return rules.columns[name]
    component, _, attr = name.partition("-")
    attached = n.one_port_components | n.branch_components
    discrete = var.attrs.get("binary") or var.attrs.get("integer")
    on_bus = component in attached and "name" in var.labels.dims
    return "bus" if on_bus and "_piecewise_" not in attr and not discrete else "none"


def _row_rule(name: str, con: Constraint, n: Network, rules: Rules) -> str:
    """Return the scaling rule of the constraint `name`: its `scaling:` or its curve's, else the default."""
    if name in rules.rows:
        return rules.rows[name]
    _, piecewise, kind = name.rpartition("_piecewise_")
    if piecewise and kind in WEIGHT_ROWS:
        return "none"
    component = name.partition("-")[0]
    attached = n.one_port_components | n.branch_components | {"Bus"}
    return "bus" if component in attached and "name" in con.labels.dims else "none"


def _carrier_factors(
    n: Network, sources: NetworkSources, carriers: pd.Index
) -> xr.DataArray:
    """Return per carrier the geometric mean of the smallest and largest factor of its expandable assets."""
    low = np.full(len(carriers), np.nan)
    high = np.full(len(carriers), np.nan)
    for c in select_formulated(n, "capacity"):
        name = renamer(c)
        built = (
            sources[name("COMPONENT_NOM_extendable")]
            & sources[name("COMPONENT_active")]
            & (sources[name("COMPONENT_first_active")] != 0).any("period")
        )
        others = [d for d in built.dims if d != c._unit_dim]
        assets = built.indexes[c._unit_dim][built.any(others).values]
        carrier = sources[name("COMPONENT_carrier")].set_index(c._unit_dim)["carrier"]
        factors = np.broadcast_to(np.asarray(c._scaling(assets)), len(assets))
        at = carriers.get_indexer(carrier.reindex(assets).to_numpy())
        found = at != -1
        np.fmin.at(low, at[found], factors[found])
        np.fmax.at(high, at[found], factors[found])
    return xr.DataArray(np.sqrt(low * high), coords={"Carrier": carriers}).fillna(1.0)


def _cycle_factors(sources: NetworkSources, labels: xr.DataArray) -> xr.DataArray:
    """Return per row of Kirchhoff's voltage law the largest factor of the branches in its cycle."""
    grid = cycle_scaling(sources).reindex(cycle=labels.indexes["cycle"])
    period = sources.periods.get_indexer(sources.period_of)
    rows = xr.DataArray(grid.values[period], dims=("snapshot", "cycle"))
    rows = rows.broadcast_like(labels).transpose(*labels.dims)
    return labels.copy(data=rows.values).fillna(1.0)


def _factor(
    rule: str,
    name: str,
    labels: xr.DataArray,
    n: Network,
    sources: NetworkSources,
    objective: float,
) -> xr.DataArray | float | None:
    """Return the factor the scaling `rule` takes from the network data, or `None` for `none`."""
    match rule:
        case "bus":
            return n.c[name.partition("-")[0]]._scaling(labels.indexes["name"])
        case "objective":
            return objective
        case "global":
            return _global_factors(n, labels.indexes["name"])
        case "cycle":
            return _cycle_factors(sources, labels)
        case "carrier":
            return _carrier_factors(n, sources, labels.indexes["Carrier"])
    return None


def _unscaled(n: Network, objective: float) -> bool:
    """Return whether the objective factor, `Bus.scaling` and `GlobalConstraint.scaling` are all `1`."""
    buses = invariant(n.c.buses.static.scaling)
    limits = invariant(n.c.global_constraints.static.scaling)
    return objective == 1 and bool((buses == 1).all() and (limits == 1).all())


def scale(
    m: Model,
    n: Network,
    sources: NetworkSources,
    rules: Rules,
    objective: float,
) -> None:
    """Apply PyPSA's numerical scaling to the built model.

    A network whose factors are all `1` keeps linopy's default factors.
    """
    if _unscaled(n, objective):
        return
    m.objective.scaling = objective
    if KVL in m.constraints:
        _check_sub_networks(n)
    for name, var in m.variables.items():
        rule = _column_rule(name, var, n, rules)
        factor = _factor(rule, name, var.labels, n, sources, objective)
        if factor is not None:
            var.scaling = factor
    for name, con in m.constraints.items():
        rule = _row_rule(name, con, n, rules)
        factor = _factor(rule, name, con.labels, n, sources, objective)
        if factor is not None:
            con.scaling = factor
