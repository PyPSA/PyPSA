# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Data prep of the spec: piecewise curves."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from pypsa.optimization.spec._multiport import port_table
from pypsa.optimization.spec.render import snake
from pypsa.optimization.spec.sources import SpecSources, source

if TYPE_CHECKING:
    import xarray as xr

    from pypsa.components import Components
    from pypsa.components._types.mixin.multiports import _Multiport


def _nominal(s: SpecSources, c: Components, names: pd.Index) -> pd.Series:
    """Read the nominal value that scales a per-unit curve; where it is not finite the curve stays per unit, for an assumption to refuse."""
    nominal = s.static(c).reindex(names)[c._operational_attrs["nom"]]
    return nominal.where(np.isfinite(nominal), 1.0)


def _table(
    s: SpecSources, c: Components, attr: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the x and y breakpoints of `c.piecewise[attr]`, (breakpoint, unit), x in absolute units."""
    curves = c.piecewise.get(attr)
    if curves is None or curves.empty:
        empty = pd.DataFrame(index=pd.RangeIndex(0, name="breakpoint"))
        return empty, empty
    curves = curves.dropna(how="all", axis=1)
    names = curves.columns.unique("name").intersection(s.names(c))
    schema = c._piecewise_schema(attr)
    x = curves.xs(schema.x, level="attribute", axis=1)[names]
    y = curves.xs(attr, level="attribute", axis=1)[names]
    if not schema.allow_extendable:
        x = x * _nominal(s, c, names)
    valid = x.notna() & y.notna()
    return x.where(valid), y.where(valid)


def _cumulative(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """Sum each segment's width times the value at its upper breakpoint, from zero."""
    return (x.diff() * y).fillna(0).cumsum().where(x.notna())


def _on_curve(x: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """Return `values` at the breakpoints of `x`, zero where undefined there, absent off them."""
    return values.fillna(0).where(x.notna())


def _grid(
    s: SpecSources, name: str, frame: pd.DataFrame, labels: tuple[str, ...]
) -> xr.DataArray:
    """Lay a (breakpoint, label) table out over the declared dims of `name`; a label over the several dims `labels` is a tuple in their order."""
    coords = {d: s.coords(d) for d in [*labels, "breakpoint"]}
    keys = frame.columns if len(labels) > 1 else [(k,) for k in frame.columns]
    at = np.array(
        [coords[d].get_indexer([k[i] for k in keys]) for i, d in enumerate(labels)]
    ).reshape(len(labels), -1)
    found = (at != -1).all(axis=0)
    values = frame.reindex(index=coords["breakpoint"]).to_numpy(dtype=float).T
    data = np.full([len(c) for c in coords.values()], np.nan)
    data[tuple(at[:, found])] = values[found]
    return s.array(data, tuple(coords)).transpose(*s.declared(name))


@source("breakpoint")
def _breakpoint(s: SpecSources, name: str) -> pd.Index:
    """Read the breakpoint positions of every curve of the network."""
    index = pd.Index([], dtype=int)
    for c in s.units.values():
        for curves in c.piecewise.values():
            index = index.union(curves.index)
    return pd.Index(index, dtype=int)


@source(
    "COMPONENT_marginal_cost_curve_p",
    "COMPONENT_marginal_cost_curve_cost",
    "COMPONENT_capital_cost_curve_nom",
    "COMPONENT_capital_cost_curve_cost",
)
def _cost_curve(s: SpecSources, name: str, c: Components) -> xr.DataArray:
    """Read a `marginal_cost` or `capital_cost` curve: its x axis, or its cost summed over segments."""
    attr, _, column = name.removeprefix(f"{c.list_name}_").rpartition("_curve_")
    x, y = _table(s, c, attr)
    return _grid(
        s, name, _cumulative(x, y) if column == "cost" else x, (snake(c.name),)
    )


@source("generators_efficiency_curve_p", "generators_efficiency_curve_primary")
def _primary_curve(s: SpecSources, name: str) -> xr.DataArray:
    """Read a generator's `efficiency` curve: its output, or the output over the efficiency there."""
    x, y = _table(s, s.n.components.generators, "efficiency")
    frame = x if name.endswith("_p") else _on_curve(x, x / y)
    return _grid(s, name, frame, ("generator",))


@source("COMPONENT_COEF_curve_p", "COMPONENT_COEF_curve_delivery")
def _port_curve(s: SpecSources, name: str, c: _Multiport) -> xr.DataArray:
    """Read the `efficiency<k>` or `rate<k>` curves long by port: the flow, or the flow times the value there."""
    frames = [pd.DataFrame(index=pd.RangeIndex(0, name="breakpoint"))]
    for k in port_table(s, c)["port"].unique():
        x, y = _table(s, c, c._port_coefficient_attr(str(k)))
        frame = x if name.endswith("_p") else _on_curve(x, x * y)
        frames.append(frame.set_axis([(u, k) for u in frame.columns], axis=1))
    return _grid(s, name, pd.concat(frames, axis=1), (snake(c.name), "port"))
