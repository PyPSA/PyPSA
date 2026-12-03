# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The data of the groups of a network in the `meta` of a record.

A record keeps the definitions of the groups with the registries. The tables are
kept next to them, because a dim which PyPSA's schema does not declare is a
collection of networks in a record.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import pypsa

GROUPS = "groups"


def _as_lists(axis: pd.Index) -> list[Any]:
    """Return the labels of `axis`, those of several levels as lists."""
    return [list(label) if isinstance(label, tuple) else label for label in axis]


def _as_json(df: pd.DataFrame) -> dict[str, Any]:
    """Return the labels, dtypes and cells of `df`, an empty cell as `None`."""
    cells = df.astype(object).where(df.notna(), None)
    return {
        "index": _as_lists(df.index),
        "columns": _as_lists(df.columns),
        "dtypes": [str(dtype) for dtype in df.dtypes],
        "data": cells.to_numpy().tolist(),
    }


def _axis(labels: list[Any]) -> pd.Index:
    """Return the axis which `_as_json` wrote as `labels`."""
    if labels and isinstance(labels[0], list):
        return pd.MultiIndex.from_tuples(map(tuple, labels))
    return pd.Index(labels, dtype=object)


def _from_json(table: dict[str, Any]) -> pd.DataFrame:
    """Return the frame which `_as_json` wrote."""
    df = pd.DataFrame(table["data"], columns=range(len(table["columns"])))
    df = df.fillna(np.nan).astype(dict(enumerate(table["dtypes"])))
    return df.set_axis(_axis(table["index"])).set_axis(_axis(table["columns"]), axis=1)


def group_tables(n: pypsa.Network) -> dict[str, Any]:
    """Return the static and time-varying data of the filled groups of `n` for the `meta` of a record."""
    tables = {}
    for group in n.groups._user_groups():
        if group.empty:
            continue
        dynamic = {
            attr: _as_json(df.reset_index(drop=True))
            for attr, df in group.dynamic.items()
            if not df.columns.empty
        }
        tables[group.name] = {"static": _as_json(group.static), "dynamic": dynamic}
    return tables


def apply_group_tables(n: pypsa.Network, tables: dict[str, Any]) -> None:
    """Replace the group data of `n` with `tables`, which `group_tables` wrote.

    The registries, snapshots and scenarios of `n` must be set already.
    """
    n._groups = {}
    for name, table in tables.items():
        group = n.groups._user_group(name)
        group._import_static(_from_json(table["static"]))
        for attr, series in table["dynamic"].items():
            df = _from_json(series).set_axis(n.snapshots)
            group._import_dynamic(attr, df)
