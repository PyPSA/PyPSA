# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The user groups of a network as a layer of the spec and as its sources.

Each user group is a dimension named after it, with its rows as labels. A
column of the group is the parameter `<group>_<column>`, and a column that
points to buses or carriers the relation `<group>_<column>`. A component
with a formulation, a built-in group or another user group whose rows reach
the group has the relation `<Table>_<group>`. It maps its rows to the rows of
the group as the resolver finds them: by a column named after the group, by a
chain of such columns, or by the keys of the group. A build lays the layer
over the formulation before the composite types.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pandas as pd

from pypsa._pointers import find_pointers
from pypsa._resolve import BUILT_IN_NAMES, reaches, resolve
from pypsa.common import camel_to_snake
from pypsa.components.common import invariant
from pypsa.components.groups import BUILT_IN_GROUPS
from pypsa.optimization.spec.render import select_formulated
from pypsa.optimization.spec.sources import blank, network_labels

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pypsa import Network
    from pypsa.components.groups import Group
    from pypsa.components.table import Table
    from pypsa.optimization.spec.sources import SpecSources

Provider = Callable[["SpecSources", str], Any]


def _chains(n: Network) -> dict[str, tuple[Table, str]]:
    """Return the table and the user group of each relation `<Table>_<group>`, for every group the rows of the table reach.

    The tables are the components with a formulation, the built-in groups
    and the user groups. A branch reaches a group through one bus per port,
    so it has no such relation.
    """
    built_in = [n.c[name] for name in BUILT_IN_NAMES.values()]
    tables: list[Table] = [*select_formulated(n), *built_in, *n.groups._user_groups()]
    return {
        f"{table.name}_{group}": (table, group)
        for table in tables
        for group in n.groups._user_names
        if group != table.name and reaches(table, group)
    }


def _pointers(group: Group) -> dict[str, str]:
    """Return the dimension each column of `group` points to, for its pointers to built-in groups."""
    found = find_pointers(group.name, group.static.columns)
    return {
        column: camel_to_snake(pointer.target)
        for column, pointer in found.items()
        if pointer.target in BUILT_IN_GROUPS
    }


def _dtype(kinds: set[str]) -> dict[str, str]:
    """Return how a parameter states data of the NumPy kinds `kinds`: its dtype, or for floats that a NaN cell is absent."""
    if kinds <= {"b"}:
        return {"dtype": "bool"}
    if kinds <= {"i", "u"}:
        return {"dtype": "int"}
    if kinds <= {"b", "i", "u", "f"}:
        return {"missing": "absent"}
    return {"dtype": "str"}


def _parameters(group: Group, relations: Mapping[str, Any]) -> dict[str, Any]:
    """Return the parameter of each column of `group` that is no relation and whose name is an identifier.

    A column of a group without rows has no dtype to tell, so it is a float.
    """
    varying = {k: df for k, df in group.dynamic.items() if not df.columns.empty}
    parameters = {}
    for column in dict.fromkeys([*group.static.columns, *varying]):
        key = f"{group.name}_{column}"
        if key in relations or not column.isidentifier():
            continue
        if column in varying:
            kinds = {dtype.kind for dtype in varying[column].dtypes}
            dims = ["scenario", "snapshot", group.name]
        else:
            kinds = {group.static[column].dtype.kind} if len(group) else {"f"}
            dims = ["scenario", group.name]
        parameters[key] = {
            "description": f"the column `{column}` of the group `{group.name}`",
            "dims": dims,
        } | _dtype(kinds)
    return parameters


def patch(n: Network) -> dict[str, Any]:
    """Return the spec patch of the user groups of `n`: their dimensions, relations and parameters, nothing without user groups.

    Examples
    --------
    >>> from pypsa.optimization.spec.groups import patch
    >>> n = pypsa.Network()
    >>> n.add("Bus", "b0", country="DE")
    >>> n.groups.add("country", ["DE", "FR"], area=[357.0, 544.0])
    'country' Group
    ---------------
    Attached to PyPSA Network 'Unnamed Network'
    Rows: 2
    >>> patch(n)["parameters"]
    {'country_area': {'description': 'the column `area` of the group `country`', 'dims': ['scenario', 'country'], 'missing': 'absent'}}
    >>> patch(n)["relations"]["Generator_country"]
    {'description': 'the row of the group `country` of each row of `Generator`', 'key': 'Generator', 'values': 'country', 'missing': 'absent'}

    """
    groups = n.groups._user_groups()
    if not groups:
        return {}
    dims = {name: dim for dim, name in BUILT_IN_NAMES.items()}
    relations = {
        key: {
            "description": f"the row of the group `{group}` of each row of `{table.name}`",
            "key": dims.get(table.name, table.name),
            "values": group,
            "missing": "absent",
        }
        for key, (table, group) in _chains(n).items()
    }
    parameters: dict[str, Any] = {}
    for group in groups:
        for column, dim in _pointers(group).items():
            relations[f"{group.name}_{column}"] = {
                "description": f"the column `{column}` of the group `{group.name}`",
                "key": group.name,
                "values": dim,
                "missing": "absent",
            }
        parameters |= _parameters(group, relations)
    dimensions = {
        g.name: {"description": f"the rows of the group `{g.name}`"} for g in groups
    }
    declared = {
        "dimensions": dimensions,
        "relations": relations,
        "parameters": parameters,
    }
    return {section: entries for section, entries in declared.items() if entries}


def _rows(s: SpecSources, name: str, *, group: Group) -> pd.Index:
    """Return the rows of a user group as the labels of its dimension."""
    return network_labels(group.names)


def _members(s: SpecSources, name: str, labels: pd.Series) -> pd.DataFrame:
    """Map each row of the build to its label in `labels`, a row with a blank or missing label to none.

    Raises
    ------
    ValueError
        The labels differ across scenarios, or one is no label of the
        dimension the relation maps into.

    """
    (_, key), (role, dim) = s.spec.relations[name].pairs
    labels = invariant(labels)
    labels = labels[labels.index.isin(s.coords(key)) & ~blank(labels)]
    unknown = labels[~labels.isin(s.coords(dim))]
    if not unknown.empty:
        msg = f"The relation {name!r} maps {list(unknown.index)} to {sorted(unknown.unique())}, which are no labels of {dim!r}. Add them there, or blank the cells."
        raise ValueError(msg)
    return pd.DataFrame(
        {
            key: labels.index.to_numpy(dtype=object),
            role: labels.to_numpy(dtype=object),
        }
    )


def _resolved(s: SpecSources, name: str, *, table: Table, group: str) -> pd.DataFrame:
    """Map each row of `table` to its row of a user group, as the resolver finds it."""
    return _members(s, name, resolve(table, group))


def _column(s: SpecSources, name: str, *, group: Group, column: str) -> pd.DataFrame:
    """Map each row of a user group to the label in its pointer column."""
    return _members(s, name, group.static[column])


def providers(n: Network) -> dict[str, Provider]:
    """Return the derivation of each dimension and relation the user groups of `n` generate.

    The parameters need none: a parameter `<group>_<column>` is read off the
    group as a parameter `<Component>_<attr>` is read off its component.
    """
    groups = n.groups._user_groups()
    found: dict[str, Provider] = {
        group.name: functools.partial(_rows, group=group) for group in groups
    }
    for key, (table, group_name) in _chains(n).items():
        found[key] = functools.partial(_resolved, table=table, group=group_name)
    for group in groups:
        for column in _pointers(group):
            found[f"{group.name}_{column}"] = functools.partial(
                _column, group=group, column=column
            )
    return found


def _stated(entry: Any) -> Any:
    """Return a spec entry without its description."""
    if isinstance(entry, dict):
        return {k: v for k, v in entry.items() if k != "description"}
    return entry


def restated(
    label: str, entries: Mapping[str, Any], generated: Mapping[str, Any]
) -> set[str]:
    """Return the keys of `entries` that state an entry the groups generate as the groups do, descriptions apart.

    Parameters
    ----------
    label : str
        What a refusal names the override by.
    entries, generated : Mapping
        What the override and the groups write, as `flatten_patch` names it.

    Raises
    ------
    ValueError
        The override states an entry the groups generate differently, or
        removes it.

    """
    shared = entries.keys() & generated.keys()
    differing = sorted(
        k for k in shared if _stated(entries[k]) != _stated(generated[k])
    )
    if differing:
        key = differing[0]
        msg = f"{label[:1].upper()}{label[1:]} declares {differing} differently from the groups of the network. Declare {key!r} as {_stated(generated[key])}, or leave it to the groups."
        raise ValueError(msg)
    return shared
