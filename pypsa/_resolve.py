# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Resolve the group of each row of a table through its pointer columns."""

from __future__ import annotations

from functools import cache
from itertools import pairwise, product
from typing import TYPE_CHECKING, cast

import networkx as nx
import numpy as np
import pandas as pd

from pypsa._pointers import Pointer, find_pointers
from pypsa.common import camel_to_snake
from pypsa.components.groups import BUILT_IN_GROUPS, Group, GroupsStore
from pypsa.constants import RE_PORTS

if TYPE_CHECKING:
    from pypsa import Network, NetworkCollection
    from pypsa.components.table import Table

BUILT_IN_NAMES: dict[str, str] = {
    camel_to_snake(name): name for name in BUILT_IN_GROUPS
}
"""Component type names of the built-in groups, by their pointer name, e.g. "bus"."""

Path = tuple[tuple[str, str], ...]


def _table(n: Network, node: str) -> Table:
    """Get a component by its type name or a user group by its name."""
    return n.groups[node] if node in n.groups._user_names else n.c[node]


def group_static(n: Network | NetworkCollection, name: str) -> pd.DataFrame | None:
    """Get the static data of a group by its pointer name, None if no group has it.

    A built-in group goes by its pointer name (`"carrier"`), a user group by its
    name (`"country"`). A collection takes its user groups from its first network.

    Examples
    --------
    >>> from pypsa._resolve import group_static
    >>> n = pypsa.Network()
    >>> n.groups.add("country", ["DE", "FR"], nice_name=["Germany", "France"])
    'country' Group
    ---------------
    Attached to PyPSA Network 'Unnamed Network'
    Rows: 2
    >>> group_static(n, "country")
         nice_name
    name
    DE     Germany
    FR      France
    >>> group_static(n, "zone") is None
    True

    """
    if name in BUILT_IN_NAMES:
        return n.c[BUILT_IN_NAMES[name]].static
    store = n.groups
    if not isinstance(store, GroupsStore):
        store = cast("NetworkCollection", n).networks.iloc[0].groups
    return n.groups[name].static if name in store._user_names else None


@cache
def _pointers(
    node: str, columns: tuple[str, ...], groups: tuple[str, ...]
) -> dict[str, Pointer]:
    """Find the pointer columns of a table, cached by its columns."""
    return find_pointers(node, columns, groups=groups)


def _graph(n: Network, roots: set[str]) -> nx.MultiDiGraph:
    """Build the graph of pointers to groups reachable from `roots`, one edge per column.

    Raises
    ------
    ValueError
        If the pointers form a cycle.

    """
    groups = tuple(n.groups._user_names)
    targets = {*BUILT_IN_GROUPS, *groups}
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(roots)
    todo = list(roots)
    while todo:
        node = todo.pop()
        columns = tuple(_table(n, node).static.columns)
        for column, p in _pointers(node, columns, groups).items():
            if p.target not in targets:
                continue
            if p.target not in graph:
                todo.append(p.target)
            graph.add_edge(node, p.target, key=column)
    if not nx.is_directed_acyclic_graph(graph):
        cycle = [u for u, *_ in nx.find_cycle(graph)]
        path = " -> ".join([*cycle, cycle[0]])
        msg = f"Pointers between groups form the cycle {path}. Remove a pointer column of the cycle."
        raise ValueError(msg)
    return graph


def _path(graph: nx.MultiDiGraph, start: str, node: str, port: str) -> Path | None:
    """Find the shortest path of (table, column) hops, or None if there is none.

    Raises
    ------
    KeyError
        If the path leads through a bus column other than `bus{port}`.
    ValueError
        If two paths tie.

    """
    if not nx.has_path(graph, start, node):
        return None
    paths: list[Path] = []
    for nodes in nx.all_shortest_paths(graph, start, node):
        hops = [[(u, column) for column in graph[u][v]] for u, v in pairwise(nodes)]
        paths.extend(product(*hops))
    ports = sorted({p[0][1] for p in paths if RE_PORTS.fullmatch(p[0][1])})
    if ports and f"bus{port}" not in ports:
        msg = f"'{start}' reaches '{node}' through the columns {ports}, not through 'bus{port}'. Pass the `port` of one of them."
        raise KeyError(msg)
    paths = [p for p in paths if p[0][1] not in ports or p[0][1] == f"bus{port}"]
    if len(paths) > 1:
        ties = [".".join(column for _, column in p) for p in paths]
        msg = f"'{start}' reaches '{node}' through several paths of equal length: {ties}. Remove a pointer column to make the path unique."
        raise ValueError(msg)
    return paths[0]


def _lookup(values: pd.Series, *labels: pd.Series) -> pd.Series:
    """Look up `values` at the labels, in the same scenario if `values` has scenarios."""
    index = labels[0].index
    arrays = [label.to_numpy() for label in labels]
    if "scenario" in values.index.names:
        arrays.insert(0, index.get_level_values("scenario"))
    if len(arrays) == 1:
        return labels[0].map(values)
    return pd.Series(_index(arrays).to_flat_index(), index=index).map(values)


def nice_labels(labels: pd.Series, nice_name: pd.Series) -> pd.Series:
    """Replace labels by their nice names, unless the nice name is blank or NaN.

    `nice_name` is indexed by label, and by scenario if it has scenarios.
    """
    nice = _lookup(nice_name, labels)
    return labels.mask(nice.notna() & (nice != ""), nice)


def _index(arrays: list, names: list | None = None) -> pd.Index:
    """Build a flat index from one array, a multi-index from several."""
    if len(arrays) == 1:
        return pd.Index(arrays[0], name=names[0] if names else None)
    return pd.MultiIndex.from_arrays(arrays, names=names)


def _names(table: Table) -> pd.Series:
    """Get the row names of a table, indexed like its static data."""
    index = table.static.index
    return pd.Series(index.get_level_values("name"), index=index)


def resolve(c: Table, target: str, port: str = "") -> pd.Series:
    """Find the group row, or a group attribute, of each row of a table.

    A column named after a group points to its rows. A table reaches a group
    directly or through a chain of such pointers, e.g. generator -> bus -> country.
    The shortest chain wins, so a direct column wins over a chain. A row reaches
    the row of a group with keys whose key cells equal the row's own resolved keys.

    Parameters
    ----------
    c : Table
        Component or group whose rows are resolved.
    target : str
        Group, by its pointer name for a built-in group (`"bus"`, `"carrier"`) or
        by its name for a user group (`"country"`). With a dot, an attribute of
        the group, e.g. `"bus.country"` or `"carrier.nice_name"`.
    port : str, default ""
        Port of a component with several bus columns, e.g. "0" for `bus0`. Only
        used if the path leads through a bus column.

    Returns
    -------
    pandas.Series
        Group row label, or attribute value, indexed like `c.static`. The label
        is the cell of the last pointer column, as it is. NaN means absent: a
        blank pointer cell, no row with the label of a pointer cell before the
        last one, no row of a group with keys, or no path to the group.
        Attribute values are returned as they are.

    Raises
    ------
    KeyError
        If `target` names no group or no attribute of it, or the path leads
        through a bus column other than `bus{port}`.
    ValueError
        If a component has a column named after a group with keys, two paths
        of equal length tie, or the pointers form a cycle.

    Examples
    --------
    >>> from pypsa._resolve import resolve
    >>> n = pypsa.Network()
    >>> n.add("Bus", ["b0", "b1"], country=["DE", "FR"])
    >>> n.add("Generator", "g0", bus="b1", carrier="solar")
    >>> n.groups.add("country", ["DE", "FR"], tso=["Amprion", "RTE"])
    'country' Group
    ---------------
    Attached to PyPSA Network 'Unnamed Network'
    Rows: 2
    >>> resolve(n.c.generators, "country.tso")
    name
    g0    RTE
    Name: country.tso, dtype: str
    >>> resolve(n.c.generators, "bus.country")
    name
    g0    FR
    Name: bus.country, dtype: str

    """
    n = c.n
    name, _, attr = target.partition(".")
    node = BUILT_IN_NAMES.get(name, name)
    if node not in BUILT_IN_GROUPS and node not in n.groups._user_names:
        msg = f"'{name}' is not a group. Groups are {[*BUILT_IN_NAMES, *n.groups._user_names]}."
        raise KeyError(msg)
    if attr and attr not in _table(n, node).static:
        msg = f"Group '{name}' has no attribute '{attr}'."
        raise KeyError(msg)
    labels = _rows(c, node, port)
    if attr:
        return _lookup(_table(n, node).static[attr], labels).rename(target)
    return labels.where(labels != "").rename(target)


def reaches(c: Table, group: str) -> bool:
    """Check if the rows of `c` reach the user group `group` without a choice of port.

    Raises
    ------
    ValueError
        If two paths of equal length tie, or the pointers form a cycle.

    Examples
    --------
    >>> from pypsa._resolve import reaches
    >>> n = pypsa.Network()
    >>> n.add("Bus", "b0", country="DE")
    >>> n.groups.add("country", "DE")
    'country' Group
    ---------------
    Attached to PyPSA Network 'Unnamed Network'
    Rows: 1
    >>> reaches(n.c.generators, "country"), reaches(n.c.links, "country")
    (True, False)

    """
    return _reaches(c, group)


def _reaches(c: Table, node: str) -> bool:
    """Check if the rows of `c` reach the table `node`, each key of a group with keys."""
    if c.name == node:
        return True
    table = _table(c.n, node)
    if isinstance(table, Group) and table.keys:
        return all(_reaches(c, BUILT_IN_NAMES.get(k, k)) for k in table.keys)
    try:
        return _path(_graph(c.n, {c.name, node}), c.name, node, "") is not None
    except KeyError:
        return False


def _rows(c: Table, node: str, port: str) -> pd.Series:
    """Find the row of the group `node` for each row of `c`, NaN if absent.

    A blank cell of the last pointer column stays blank.
    """
    if c.name == node:
        return _names(c)
    n = c.n
    table = _table(n, node)
    if isinstance(table, Group) and table.keys:
        if node in c.static and not isinstance(c, Group):
            msg = f"'{c.name}' has a column '{node}' next to the group '{node}', which has keys. Rows of a group with keys are found by their key columns. Remove the column."
            raise ValueError(msg)
        resolved = [_rows(c, BUILT_IN_NAMES.get(k, k), port) for k in table.keys]
        index = table.static.index
        levels = [index.get_level_values(level) for level in index.names[:-1]]
        arrays = [*levels, *(table.static[k] for k in table.keys)]
        names = [*index.names[:-1], *table.keys]
        return _lookup(_names(table).set_axis(_index(arrays, names)), *resolved)
    path = _path(_graph(n, {c.name, node}), c.name, node, port)
    if path is None:
        return pd.Series(np.nan, index=c.static.index, dtype=object)
    (_, first), *rest = path
    labels = c.static[first]
    for u, column in rest:
        labels = _lookup(_table(n, u).static[column], labels)
    return labels
