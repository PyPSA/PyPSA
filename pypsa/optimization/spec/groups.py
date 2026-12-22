# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The user groups of a network as a layer of the spec and as its sources.

Each user group is a dimension named after it, with its rows as labels. A
column of the group is the parameter `<group>_<column>`, and a column that
points to buses or carriers the mapping `<group>[<column>]`. A component
with a formulation, a built-in group or another user group has the mapping
`<dim>[<group>]`, as `generator[country]`. It maps its rows to the rows of the group as the resolver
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
from mathspec.spec import DimensionSpec, MappingSpec, ParameterSpec

from pypsa._pointers import find_pointers
from pypsa._resolve import BUILT_IN_NAMES, _table, reaches, resolve
from pypsa.common import camel_to_snake
from pypsa.components.common import invariant
from pypsa.components.groups import BUILT_IN_GROUPS, duals
from pypsa.optimization.spec.layers import flatten_patch
from pypsa.optimization.spec.naming import table_of
from pypsa.optimization.spec.render import select_formulated, snake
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
    "mappings": MappingSpec,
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


def _mappings(n: Network, used: Collection[str]) -> dict[str, dict[str, Any]]:
    """Return the mappings of the user groups that `used` names as `<subject>.<mapping>`, by subject."""
    mappings: dict[str, dict[str, Any]] = {}
    for table in _tables(n):
        subject = snake(table.name)
        for group in n.groups._user_names:
            if group != table.list_name and f"{subject}.{group}" in used:
                mappings.setdefault(subject, {})[group] = {
                    "description": f"the row of the group `{group}` of each row of `{table.list_name}`",
                    "dim": group,
                    "missing": "absent",
                }
    for user in n.groups._user_groups():
        for column, dim in _pointers(user).items():
            if f"{user.name}.{column}" in used:
                mappings.setdefault(user.name, {})[column] = {
                    "description": f"the column `{column}` of the group `{user.name}`",
                    "dim": dim,
                    "missing": "absent",
                }
    return mappings


def patch(
    n: Network, used: Collection[str], held: Collection[str] = ()
) -> dict[str, Any]:
    """Return the spec patch of the user groups of `n` that `used` names: their dimensions, mappings and parameters.

    Parameters
    ----------
    n : Network
        The network.
    used : Collection
        The names the overrides of a build use, a mapping as `<subject>.<mapping>`.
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
    >>> patch(n, {"generator.country"})
    {'mappings': {'generator': {'country': {'description': 'the row of the group `country` of each row of `generators`', 'dim': 'country', 'missing': 'absent'}}}, 'dimensions': {'country': {'description': 'the rows of the group `country`'}}}
    >>> patch(n, {"country_area"})["parameters"]
    {'country_area': {'description': 'the column `area` of the group `country`', 'dims': ['scenario', 'country'], 'missing': 'absent'}}
    >>> patch(n, set())
    {}

    """
    mappings = _mappings(n, used)
    parameters: dict[str, Any] = {}
    for group in n.groups._user_groups():
        parameters |= _parameters(group, used)
    named = {*used, *mappings}
    named |= {m["dim"] for columns in mappings.values() for m in columns.values()}
    named |= {d for p in parameters.values() for d in p["dims"]}
    dimensions = {
        g: {"description": f"the rows of the group `{g}`"}
        for g in n.groups._user_names
        if g in named
    }
    declared = {
        "mappings": mappings,
        "parameters": parameters,
        "dimensions": dimensions,
    }
    patched = {section: entries for section, entries in declared.items() if entries}
    entries = {k.partition(".")[2]: e for k, e in flatten_patch(patched).items()}
    if taken := sorted(entries.keys() & set(held)):
        key = taken[0]
        msg = f"An override uses {key!r}, which the formulation holds and the groups of the network generate as {entries[key]['description']}. Rename the group or its column."
        raise ValueError(msg)
    return patched


def _rows(s: SpecSources, name: str, *, group: Group) -> pd.Index:
    """Return the rows of a user group as the labels of its dimension."""
    return network_labels(group.names)


def _members(s: SpecSources, name: str, table: str, labels: pd.Series) -> pd.DataFrame:
    """Map each row of the table `table` to its label in `labels`, a row with a blank or missing label to none.

    Raises
    ------
    ValueError
        The labels differ across scenarios, or one is no label of the
        dimension the mapping maps into.

    """
    key, role, mapping = s.mappings[name]
    dim = mapping.dim
    labels = invariant(labels)
    labels = labels[labels.index.isin(s.coords(key)) & ~blank(labels)]
    unknown = labels[~labels.isin(s.coords(dim))]
    if not unknown.empty:
        msg = f"The rows {list(unknown.index)} of {table!r} point to {sorted(unknown.unique())}, which are no rows of the group {dim!r}, in the mapping {name!r}. Add them to the group, or blank the cells."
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
        msg = f"The mapping {name!r} needs the rows of {table.name!r} to reach the group {group!r}, but they do not: give {table.name!r} or a group it points to a column {group!r}. A branch reaches a group only through one bus per port."
        raise ValueError(msg)
    return _members(s, name, table.name, resolve(table, group))


def providers(n: Network, generated: Mapping[str, Any]) -> dict[str, Provider]:
    """Return the derivation of each dimension and mapping in `generated`, a patch of the user groups of `n`.

    The parameters need none: a parameter `<group>_<column>` is read off the
    group as a parameter `<list_name>_<attr>` is read off its component.
    """
    found: dict[str, Provider] = {
        dim: functools.partial(_rows, group=n.groups._user_group(dim))
        for dim in generated.get("dimensions", {})
    }
    users = n.groups._user_names
    for subject, mappings in generated.get("mappings", {}).items():
        for column, entry in mappings.items():
            key = f"{subject}.{column}"
            if entry["dim"] in users:
                table = _table(n, table_of(subject))
                found[key] = functools.partial(
                    _resolved, table=table, group=entry["dim"]
                )
            else:
                labels = n.groups._user_group(subject).static[column]
                found[key] = functools.partial(_members, table=subject, labels=labels)
    return found


def _stated(section: str, entry: Any) -> Any:
    """Return a spec entry as mathspec reads it, without its description and the fields it leaves at their defaults."""
    if not isinstance(entry, dict):
        return entry
    try:
        read = MODELS[section.partition(".")[0]].model_validate(entry)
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
