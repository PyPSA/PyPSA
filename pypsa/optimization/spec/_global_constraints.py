# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: global constraints and carrier growth limits."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pypsa.optimization.spec.render import snake
from pypsa.optimization.spec.sources import (
    BASE_SCENARIO,
    SpecSources,
    network_labels,
    of_scenario,
    source,
)

if TYPE_CHECKING:
    import xarray as xr

    from pypsa.components import Components

Cell = Callable[[SpecSources, "Components", Any, pd.Series, pd.DataFrame], pd.Series]


def _rows(s: SpecSources, attr: str, labels: pd.Index | None = None) -> pd.DataFrame:
    """Return a GlobalConstraint attribute, one row per constraint and one column per scenario."""
    column = s.n.components.global_constraints.static[attr]
    if s.n.has_scenarios:
        table = column.unstack("scenario")
    else:
        table = column.to_frame(BASE_SCENARIO)
    if labels is None:
        labels = s.coords("global_constraint")
    return table.reindex(index=labels, columns=s.scenarios)


def _periods(s: SpecSources, labels: pd.Index | None = None) -> pd.DataFrame:
    """Return the investment period each row states, NaN where it states none."""
    period = _rows(s, "investment_period", labels).astype(float)
    stated = period.notna().any(axis=1)
    if not s.multi_invest and stated.any():
        msg = (
            f"GlobalConstraint {stated.index[stated].tolist()} set "
            "`investment_period`, but the network has no investment periods."
        )
        raise ValueError(msg)
    return period


def _grid(s: SpecSources, table: pd.DataFrame) -> xr.DataArray:
    """Lay a table of `_rows` out over (global_constraint, scenario)."""
    return s.array(table.to_numpy(), ("global_constraint", "scenario"))


def _cells(
    s: SpecSources, kind: str, labels: pd.Index | None = None
) -> Iterator[tuple[int, int, Any, pd.Series]]:
    """Each (row, scenario) of a constraint type with its static data."""
    types = _rows(s, "type", labels)
    period = _periods(s, labels)
    static = s.n.components.global_constraints.static
    for i, gc in enumerate(types.index):
        for j, scenario in enumerate(types.columns):
            if types.iat[i, j] != kind:
                continue
            glc = static.loc[(scenario, gc) if s.n.has_scenarios else gc].copy()
            glc["investment_period"] = period.iat[i, j]
            yield i, j, scenario, glc


def _stated(glc: pd.Series) -> int | None:
    period = glc["investment_period"]
    return None if np.isnan(period) else int(period)


def _counted_periods(s: SpecSources, glc: pd.Series) -> pd.Index:
    """Return the periods of the run a row counts."""
    period = _stated(glc)
    return s.periods if period is None else s.periods.intersection([period])


def _unit_grid(s: SpecSources, c: Components, kind: str, cell: Cell) -> xr.DataArray:
    """Return a (unit, row, scenario) grid, each cell a series over the units in its set."""
    dim = snake(c.name)
    units = s.coords(dim)
    rows = s.coords("global_constraint")
    values = np.full((len(units), len(rows), len(s.scenarios)), np.nan)
    for i, j, scenario, glc in _cells(s, kind):
        values[:, i, j] = _summed(s, c, cell, scenario, glc).reindex(units)
    return s.array(values, (dim, "global_constraint", "scenario"))


def _summed(
    s: SpecSources, c: Components, cell: Cell, scenario: Any, glc: pd.Series
) -> pd.Series:
    """Return the weight of each unit in a row's set, of the row's scenario."""
    return cell(s, c, scenario, glc, of_scenario(c.static, s.n, scenario))


def _extendable(
    c: Components, static: pd.DataFrame, carrier: pd.Series, period: Any
) -> pd.Series:
    """Whether each unit is extendable, of the row's carrier and active in its period."""
    extendable = static[c._operational_attrs["nom_extendable"]].astype(bool)
    return carrier & extendable & static.index.isin(c._active_names(period))


def _ones(static: pd.DataFrame, mask: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=static.index[mask.to_numpy(dtype=bool)])


def _operational(
    s: SpecSources,
    c: Components,
    scenario: Any,
    glc: pd.Series,
    static: pd.DataFrame,
) -> pd.Series:
    """One for each active unit of the row's carrier."""
    if _counted_periods(s, glc).empty:
        return pd.Series(dtype=float)
    mask = (static["carrier"] == glc["carrier_attribute"]) & static["active"]
    return _ones(static, mask)


def _emissions(s: SpecSources, scenario: Any, glc: pd.Series) -> pd.Series:
    carriers = of_scenario(s.n.components.carriers.static, s.n, scenario)
    emissions = carriers[glc["carrier_attribute"]]
    return emissions[emissions != 0]


def _primary(
    s: SpecSources,
    c: Components,
    scenario: Any,
    glc: pd.Series,
    static: pd.DataFrame,
) -> pd.Series:
    """Return the carrier's attribute for each unit active in the row's period."""
    if _counted_periods(s, glc).empty:
        return pd.Series(dtype=float)
    emissions = _emissions(s, scenario, glc)
    active = c._active_names(_stated(glc))
    mask = static["carrier"].isin(emissions.index) & static.index.isin(active)
    return static["carrier"][mask].map(emissions).astype(float)


def _tech_capacity(
    s: SpecSources,
    c: Components,
    scenario: Any,
    glc: pd.Series,
    static: pd.DataFrame,
) -> pd.Series:
    """One for each extendable unit of the row's carrier at its bus, active in its period."""
    if "carrier" not in static:
        return pd.Series(dtype=float)
    carrier = static["carrier"] == glc["carrier_attribute"]
    mask = _extendable(c, static, carrier, _stated(glc))
    bus = glc.get("bus")
    if pd.notna(bus) and bus != "":
        column = "bus0" if c.name in s.n.branch_components else "bus"
        mask &= static[column] == str(bus)
    return _ones(static, mask)


def _transmission_set(
    s: SpecSources, c: Components, glc: pd.Series, static: pd.DataFrame
) -> tuple[pd.Index, int | list[int] | None]:
    """Return the extendable branches of the row's carriers and the periods they must be active in."""
    listed = re.sub(r"[\[\]\(\)]", "", glc["carrier_attribute"]).split(",")
    carriers = [carrier.strip() for carrier in listed]
    period: int | list[int] | None = _stated(glc)
    if period is None and s.multi_invest:
        period = list(s.periods)
    mask = _extendable(c, static, static["carrier"].isin(carriers), period)
    return static.index[mask.to_numpy(dtype=bool)], period


def _volume(
    s: SpecSources,
    c: Components,
    scenario: Any,
    glc: pd.Series,
    static: pd.DataFrame,
) -> pd.Series:
    """Return the length of each branch in the row's set."""
    names, _ = _transmission_set(s, c, glc, static)
    return static["length"].loc[names].astype(float)


def _expansion_cost(attr: str) -> Cell:
    """Return the cell of the periodized cost `attr` of each branch in the row's set, period-weighted where the row spans all periods."""

    def cost_of(
        s: SpecSources,
        c: Components,
        scenario: Any,
        glc: pd.Series,
        static: pd.DataFrame,
    ) -> pd.Series:
        names, period = _transmission_set(s, c, glc, static)
        if names.empty:
            return pd.Series(dtype=float)
        cost = getattr(c, attr)
        if s.n.has_scenarios:
            cost = cost.xs(scenario, level="scenario")
        cost = cost.loc[names].astype(float)
        if not isinstance(period, list):
            return cost
        weights = s.n.investment_period_weightings["objective"]
        active = pd.DataFrame(
            {p: names.isin(c._active_names(p)) for p in period}, index=names
        )
        return cost * (active @ weights.loc[period])

    return cost_of


#: The units each type of row sums, by the weight the spec names it with.
_WEIGHTS: dict[str, tuple[str, Cell]] = {
    "operational_limit_weight": ("operational_limit", _operational),
    "primary_energy_weight": ("primary_energy", _primary),
    "tech_capacity_weight": ("tech_capacity_expansion_limit", _tech_capacity),
    "volume_weight": ("transmission_volume_expansion_limit", _volume),
    "expansion_cost_weight": (
        "transmission_expansion_cost_limit",
        _expansion_cost("capital_cost"),
    ),
    "module_expansion_cost_weight": (
        "transmission_expansion_cost_limit",
        _expansion_cost("build_cost"),
    ),
}


@source(*(f"COMPONENT_{suffix}" for suffix in _WEIGHTS))
def _weight(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """Return a row's weight of each unit; a curved unit's primary energy is read off its curve."""
    suffix = name.removeprefix(f"{c.list_name}_")
    da = _unit_grid(s, c, *_WEIGHTS[suffix])
    curve = f"{c.list_name}_efficiency_curve_p"
    if suffix == "primary_energy_weight" and curve in s:
        curved = s[curve].notnull().any("breakpoint")
        da = da / s.da(c, "efficiency").where(~curved, 1)
    return da


@source("global_constraints_type")
def _type(s: SpecSources, name: str) -> xr.DataArray:
    types = _rows(s, "type")
    varies = types.nunique(axis=1) > 1
    if varies.any():
        msg = f"GlobalConstraint {varies.index[varies].tolist()} change type across scenarios."
        raise ValueError(msg)
    return _grid(s, types).isel(scenario=0, drop=True).astype(object)


@source("global_constraints_sense")
def _sense(s: SpecSources, name: str) -> xr.DataArray:
    """Return each row's sense, linopy's short forms `<`, `>` and `=` written out."""
    senses = _rows(s, "sense").replace({"<": "<=", ">": ">=", "=": "=="})
    return _grid(s, senses.astype(object))


@source("global_constraints_counts_snapshot")
def _counts_snapshot(s: SpecSources, name: str) -> xr.DataArray:
    stated = _grid(s, _periods(s))
    return stated.isnull() | (s.array(s.period_of, "snapshot") == stated)


@source("global_constraints_constant")
def _constant(s: SpecSources, name: str) -> xr.DataArray:
    return _grid(s, _rows(s, "constant").astype(float))


def _carrier_limit(s: SpecSources, attr: str) -> xr.DataArray:
    """Return a carrier attribute, the least over the scenarios."""
    column = s.n.components.carriers.static[attr]
    if s.n.has_scenarios:
        column = column.groupby(level="name").min()
    return s.array(column.reindex(s.coords("carrier")).to_numpy(dtype=float), "carrier")


@source("carriers_max_growth")
def _max_growth(s: SpecSources, name: str) -> xr.DataArray:
    if not s.multi_invest:
        return s.filled(name, np.nan)
    growth = _carrier_limit(s, "max_growth")
    return growth.where(growth != np.inf)


@source("carriers_max_relative_growth")
def _max_relative_growth(s: SpecSources, name: str) -> xr.DataArray:
    return _carrier_limit(s, "max_relative_growth").fillna(0.0)


@source("global_constraint")
def _global_constraint(s: SpecSources, name: str) -> pd.Index:
    """Return the rows PyPSA builds: every `flow_based` row and every other row whose set holds a unit."""
    labels = network_labels(s.n.components.global_constraints.names)
    types = _rows(s, "type", labels)
    built = set(labels[(types == "flow_based").any(axis=1)])
    for suffix, (kind, cell) in _WEIGHTS.items():
        summed = [c for c in s.units.values() if f"{c.list_name}_{suffix}" in s]
        for i, _, scenario, glc in _cells(s, kind, labels):
            if labels[i] in built:
                continue
            for c in summed:
                if _summed(s, c, cell, scenario, glc).index.isin(s.names(c)).any():
                    built.add(labels[i])
                    break
    return labels[labels.isin(built)]
