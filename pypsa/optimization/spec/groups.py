# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The user groups of a network as a layer of the spec and as its sources.

Each user group is a dimension named after it, with its rows as labels. A
column of the group is the parameter `<group>_<column>`, and a column that
points to buses or carriers the relation `<group>_<column>`. A component
with a formulation, a built-in group or another user group has the relation
`<Table>_<group>`. It maps its rows to the rows of the group as the resolver
finds them: by a column named after the group, by a chain of such columns,
or by the keys of the group. The layer declares only the entries that the
overrides of a build name, so a group that no override uses costs nothing.
A build lays the layer over the formulation before the composite types.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pandas as pd
from mathspec.spec import DimensionSpec, ParameterSpec, RelationSpec

from pypsa._pointers import find_pointers
from pypsa._resolve import BUILT_IN_NAMES, _table, reaches, resolve
from pypsa.common import camel_to_snake
from pypsa.components.common import invariant
from pypsa.components.groups import BUILT_IN_GROUPS, duals
from pypsa.optimization.spec.render import select_formulated
from pypsa.optimization.spec.sources import blank, network_labels

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from pydantic import BaseModel

    from pypsa import Network
    from pypsa.components.groups import Group
    from pypsa.components.table import Table
    from pypsa.optimization.spec.sources import SpecSources

Provider = Callable[["SpecSources", str], Any]
NUMBERS = frozenset({"empty", "integer", "floating", "mixed-integer-float", "decimal"})
MODELS: dict[str, type[BaseModel]] = {
    "dimensions": DimensionSpec,
    "relations": RelationSpec,
    "parameters": ParameterSpec,
}


def _tables(n: Network) -> list[Table]:
    """Return the tables whose rows may reach a user group: the components with a formulation, the built-in groups and the user groups."""
    built_in = [n.c[name] for name in BUILT_IN_NAMES.values()]
    return [*select_formulated(n), *built_in, *n.groups._user_groups()]


def _pointers(group: Group) -> dict[str, str]:
    """Return the dimension each column of `group` points to, for its pointers to built-in groups."""
    found = find_pointers(group.name, group.static.columns)
    return {
        column: camel_to_snake(pointer.target)
        for column, pointer in found.items()
        if pointer.target in BUILT_IN_GROUPS
    }


def _dtype(values: pd.Series) -> dict[str, str]:
    """Return how a parameter states the cells `values`: as bools, or as floats where a blank cell is absent, or as labels.

    A blank cell of bools is false. The rule reads the values, not their
    pandas dtype, which a file round trip or a new row may change.
    """
    inferred = pd.api.types.infer_dtype(values, skipna=True)
    if inferred == "boolean":
        return {"dtype": "bool"}
    if inferred in NUMBERS:
        return {"missing": "absent"}
    return {"dtype": "str"}


def _parameters(group: Group, used: Collection[str]) -> dict[str, Any]:
    """Return the parameter of each column of `group` that `used` names, but of its pointers and duals."""
    varying = {k: df for k, df in group.dynamic.items() if not df.columns.empty}
    skipped = {*_pointers(group), *duals([*group.static.columns, *varying])}
    parameters = {}
    for column in dict.fromkeys([*group.static.columns, *varying]):
        key = f"{group.name}_{column}"
        if key not in used or column in skipped:
            continue
        if column in varying:
            values = pd.Series(varying[column].to_numpy().ravel())
            dims = ["scenario", "snapshot", group.name]
        else:
            values = group.static[column]
            dims = ["scenario", group.name]
        parameters[key] = {
            "description": f"the column `{column}` of the group `{group.name}`",
            "dims": dims,
        } | _dtype(values)
    return parameters


def _relations(n: Network, used: Collection[str]) -> dict[str, Any]:
    """Return the relations of the user groups that `used` names."""
    groups = n.groups._user_names
    dims = {name: dim for dim, name in BUILT_IN_NAMES.items()}
    relations = {
        f"{table.name}_{group}": {
            "description": f"the row of the group `{group}` of each row of `{table.name}`",
            "key": dims.get(table.name, table.name),
            "values": group,
            "missing": "absent",
        }
        for table in _tables(n)
        for group in groups
        if group != table.name and f"{table.name}_{group}" in used
    }
    for group in n.groups._user_groups():
        for column, dim in _pointers(group).items():
            if f"{group.name}_{column}" in used:
                relations[f"{group.name}_{column}"] = {
                    "description": f"the column `{column}` of the group `{group.name}`",
                    "key": group.name,
                    "values": dim,
                    "missing": "absent",
                }
    return relations


def patch(
    n: Network, used: Collection[str], held: Collection[str] = ()
) -> dict[str, Any]:
    """Return the spec patch of the user groups of `n` that `used` names: their dimensions, relations and parameters.

    Parameters
    ----------
    n : Network
        The network.
    used : Collection
        The names the overrides of a build use.
    held : Collection
        The names the formulation holds, which no group may generate.

    Raises
    ------
    ValueError
        A group generates an entry `used` names that `held` holds.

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
    >>> patch(n, {"Generator_country"})
    {'relations': {'Generator_country': {'description': 'the row of the group `country` of each row of `Generator`', 'key': 'Generator', 'values': 'country', 'missing': 'absent'}}, 'dimensions': {'country': {'description': 'the rows of the group `country`'}}}
    >>> patch(n, {"country_area"})["parameters"]
    {'country_area': {'description': 'the column `area` of the group `country`', 'dims': ['scenario', 'country'], 'missing': 'absent'}}
    >>> patch(n, set())
    {}

    """
    relations = _relations(n, used)
    parameters: dict[str, Any] = {}
    for group in n.groups._user_groups():
        parameters |= _parameters(group, used)
    named = {*used}
    named |= {r[role] for r in relations.values() for role in ("key", "values")}
    named |= {d for p in parameters.values() for d in p["dims"]}
    dimensions = {
        g: {"description": f"the rows of the group `{g}`"}
        for g in n.groups._user_names
        if g in named
    }
    declared = {
        "relations": relations,
        "parameters": parameters,
        "dimensions": dimensions,
    }
    entries = {k: e for section in declared.values() for k, e in section.items()}
    if taken := sorted(entries.keys() & set(held)):
        key = taken[0]
        msg = f"An override uses {key!r}, which the formulation holds and the groups of the network generate as {entries[key]['description']}. Rename the group or its column."
        raise ValueError(msg)
    return {section: entries for section, entries in declared.items() if entries}


def _rows(s: SpecSources, name: str, *, group: Group) -> pd.Index:
    """Return the rows of a user group as the labels of its dimension."""
    return network_labels(group.names)


def _members(s: SpecSources, name: str, table: str, labels: pd.Series) -> pd.DataFrame:
    """Map each row of the table `table` to its label in `labels`, a row with a blank or missing label to none.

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
        msg = f"The rows {list(unknown.index)} of {table!r} point to {sorted(unknown.unique())}, which are no rows of the group {dim!r}, in the relation {name!r}. Add them to the group, or blank the cells."
        raise ValueError(msg)
    return pd.DataFrame(
        {
            key: labels.index.to_numpy(dtype=object),
            role: labels.to_numpy(dtype=object),
        }
    )


def _resolved(s: SpecSources, name: str, *, table: Table, group: str) -> pd.DataFrame:
    """Map each row of `table` to its row of a user group, as the resolver finds it.

    Raises
    ------
    ValueError
        The rows of `table` do not reach the group, or reach it through
        several paths of equal length.

    """
    if not reaches(table, group):
        msg = f"The relation {name!r} needs the rows of {table.name!r} to reach the group {group!r}, but they do not: give {table.name!r} or a group it points to a column {group!r}. A branch reaches a group only through one bus per port."
        raise ValueError(msg)
    return _members(s, name, table.name, resolve(table, group))


def _column(s: SpecSources, name: str, *, group: Group, column: str) -> pd.DataFrame:
    """Map each row of a user group to the label in its pointer column."""
    return _members(s, name, group.name, group.static[column])


def providers(n: Network, generated: Mapping[str, Any]) -> dict[str, Provider]:
    """Return the derivation of each dimension and relation in `generated`, a patch of the user groups of `n`.

    The parameters need none: a parameter `<group>_<column>` is read off the
    group as a parameter `<Component>_<attr>` is read off its component.
    """
    found: dict[str, Provider] = {
        dim: functools.partial(_rows, group=n.groups._user_group(dim))
        for dim in generated.get("dimensions", {})
    }
    users = n.groups._user_names
    for key, entry in generated.get("relations", {}).items():
        if entry["values"] in users:
            table = _table(n, BUILT_IN_NAMES.get(entry["key"], entry["key"]))
            found[key] = functools.partial(
                _resolved, table=table, group=entry["values"]
            )
        else:
            group = n.groups._user_group(entry["key"])
            column = key.removeprefix(f"{group.name}_")
            found[key] = functools.partial(_column, group=group, column=column)
    return found


def _stated(section: str, entry: Any) -> Any:
    """Return a spec entry as mathspec reads it, without its description and the fields it leaves at their defaults."""
    model = MODELS.get(section.partition(".")[0])
    if model is None or not isinstance(entry, dict):
        return entry
    try:
        read = model.model_validate(entry)
    except ValueError:
        return entry
    return read.model_dump(exclude={"description"}, exclude_defaults=True)


def restated(
    label: str, entries: Mapping[str, Any], generated: Mapping[str, Any]
) -> set[str]:
    """Return the keys of `entries` that state an entry the groups generate as the groups do, descriptions and defaults apart.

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
    stated = {k: (_stated(k, entries[k]), _stated(k, generated[k])) for k in shared}
    differing = sorted(k for k, (mine, theirs) in stated.items() if mine != theirs)
    if differing:
        key = differing[0]
        msg = f"{label[:1].upper()}{label[1:]} declares {differing} differently from the groups of the network. Declare {key!r} as {stated[key][1]}, or leave it to the groups."
        raise ValueError(msg)
    return shared
