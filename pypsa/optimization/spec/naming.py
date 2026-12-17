# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The naming of the built model: the names and dims of its entries.

An entry of the built model keeps its spec key as name, as `generators_p`:
the list name of the table its rows belong to, then the rest, all in snake
case. The spec's dims are renamed to PyPSA's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import xarray as xr
from linopy.constants import BREAKPOINT_DIM
from linopy.constraints import Constraint
from linopy.expressions import LinearExpression
from linopy.variables import Variable

from pypsa.components.types import all_components
from pypsa.optimization.spec.render import snake, unit_dims

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np
    from linopy import Model


def owner(name: str, owners: Iterable[str] = all_components) -> str | None:
    """Return the longest of *owners*, by default the list names of the component types, that opens the name *name*, followed by `_`, or `None` where none does."""
    return max((o for o in owners if name.startswith(f"{o}_")), key=len, default=None)


def split_name(name: str) -> tuple[str, str] | None:
    """Return the list name of the component that owns the name *name* and the rest of it, as `("generators", "p_upper")`, or `None` where no component owns it."""
    found = owner(name)
    return None if found is None else (found, name.removeprefix(f"{found}_"))


def table_of(dim: str) -> str:
    """Return the name of the table whose rows the dim *dim* spans: the component type it names in snake case, as `Generator` for `generator` or `Bus` for `bus`, else *dim*, a user group."""
    return next((t.name for t in all_components.values() if snake(t.name) == dim), dim)


def parameter_attribute(owner: str, name: str) -> str:
    """Return the attribute the parameter *name* of *owner* reads: the rest of the name without a final `_given`, as `p_nom` for `generators_p_nom_given`."""
    return name.removeprefix(f"{owner}_").removesuffix("_given")


#: Dims PyPSA names otherwise on one entry.
DIMS = {"carriers_growth_limit": {"carrier": "Carrier", "period": "periods"}}


def _pypsa_dims(dims: tuple[str, ...], constraint: bool) -> dict[str, str]:
    """Return the renaming of spec dims to PyPSA's: the one unit dim becomes `name`.

    A constraint over buses or GlobalConstraint labels names them `name` too.
    The breakpoints of a curve take linopy's name, which marks an auxiliary entry.
    """
    named = {*unit_dims(), *(("bus", "global_constraint") if constraint else ())}
    found = [d for d in dims if d in named]
    renamed = {found[0]: "name"} if len(found) == 1 else {}
    return renamed | ({"breakpoint": BREAKPOINT_DIM} if "breakpoint" in dims else {})


#: The fields of a constraint besides its terms, as the build sets them.
FIELDS = ("sign", "rhs", "labels", "scaling")


#: The attribute of a built constraint that names the dim of the table its rows belong to.
TABLE = "table"


def _table(dims: tuple[str, ...]) -> dict[str, str]:
    """Return the one spec dim of a constraint besides `scenario` and `snapshot` under `TABLE`, nothing with none or several."""
    rows = [d for d in dims if d not in ("scenario", "snapshot")]
    return {TABLE: rows[0]} if len(rows) == 1 else {}


def _constraint(
    m: Model, lhs: LinearExpression, con: Constraint, dims: tuple[str, ...]
) -> Constraint:
    """Return `con` on `lhs`, a relabelling of its lhs, each field laid on the grid of `lhs`.

    `dims` are its spec dims. A constraint over the rows of one table keeps
    the dim of that table as the attribute `TABLE`, which routes its dual.
    """
    like = lhs.const
    fields = {
        k: like.copy(deep=False, data=getattr(con, k).values).rename(k) for k in FIELDS
    }
    attrs = dict(con.attrs) | _table(dims)
    return Constraint(lhs, model=m, name=con.name, attrs=attrs, **fields)


def _built(labels: xr.DataArray) -> bool:
    """Return whether *labels* hold a single built row or column."""
    return bool((labels.values != -1).any())


def relabel(m: Model, *, model_index: pd.Index, network_index: pd.Index) -> None:
    """Rename every dim of `m` as PyPSA names it, in linopy's order and with linopy's labels.

    A named expression is renamed as a variable is, and kept even without a row.
    Variables and constraints without a single row are removed, as PyPSA does not build them.
    A network without scenarios keeps its one scenario, labelled `BASE_SCENARIO`.
    A unit without a row stays as a masked coordinate.
    """
    levels: dict[str, tuple[str, np.ndarray]] = {}
    if isinstance(network_index, pd.MultiIndex) and not isinstance(
        model_index, pd.MultiIndex
    ):
        for name in network_index.names:
            levels[name] = ("snapshot", network_index.get_level_values(name).to_numpy())

    def frame[T: (LinearExpression, xr.Dataset)](
        obj: T, dims: tuple[str, ...], renamed: dict[str, str]
    ) -> T:
        if renamed:
            obj = obj.rename(renamed)
        if "snapshot" in dims:
            own = {k: v for k, v in levels.items() if k not in dims}
            obj = obj.assign_coords({"snapshot": model_index, **own})
        return obj

    for name, var in list(m.variables.items()):
        if not _built(var.labels):
            m.variables.remove(name)
            continue
        dims = tuple(var.labels.dims)
        data = frame(var.data, dims, _pypsa_dims(dims, False))
        m.variables.add(Variable(data, m, name, skip_broadcast=True))

    for _, expr in list(m.expressions.items()):
        dims = tuple(expr.coord_dims)
        m.expressions.add(frame(expr, dims, _pypsa_dims(dims, False)))

    for name, con in list(m.constraints.items()):
        if not _built(con.labels):
            m.constraints.remove(name)
            continue
        dims = tuple(con.labels.dims)
        renamed = _pypsa_dims(dims, True) | DIMS.get(name, {})
        m.constraints.add(_constraint(m, frame(con.lhs, dims, renamed), con, dims))
