# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Groups module.

Contains [pypsa.components.groups.Group][], a user table without attribute schema
whose rows are the labels of a dimension, and the store `n.groups`, which holds the
user groups next to the built-in groups (buses, carriers, global constraints).

"""

from __future__ import annotations

import re
from itertools import count, islice
from typing import TYPE_CHECKING, Any

from pypsa._pointers import POINTERS, find_pointers
from pypsa._registry import TAGS, keys_with, stored
from pypsa.components.table import Table
from pypsa.components.types import all_components, component_types_df
from pypsa.definitions.structures import Dict
from pypsa.type_utils import is_1d_list_like

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Sequence

    import pandas as pd

    from pypsa import Network

BUILT_IN_GROUPS: dict[str, str] = component_types_df.list_name[
    component_types_df.category == "group"
].to_dict()
"""List names of the built-in groups, by their component type name."""

RESERVED_NAMES = frozenset(
    {
        "snapshot",
        "period",
        "timestep",
        "name",
        "port",
        "cycle",
        "outage",
        "cut",
        "global_constraint",
        "flow_based_domain",
        "component",
        "attribute",
        "breakpoint",
        "lag",
        "secant",
        "group",
    }
)
"""Dimension names of snapshots, piecewise data and the math, which a user group must not take."""

FILE_SLOTS = frozenset(
    {
        "network",
        "meta",
        "crs",
        "registries",
        "snapshots",
        "investment_periods",
        "scenario",
    }
)
"""Names of network data in files, which a user group must not take or extend."""

NON_STRING_ATTRS = frozenset(
    attr
    for component in all_components.values()
    for attr in component.defaults.index[component.defaults.type != "string"]
)
"""Standard attributes which are not strings and so cannot point to a group."""


def duals(columns: Iterable[Any]) -> list[str]:
    """Return the columns that hold the duals of an optimisation, those named `mu_<constraint>`."""
    return [c for c in columns if isinstance(c, str) and c.startswith("mu_")]


def _blank(df: pd.DataFrame) -> pd.DataFrame:
    """Mark the blank cells of a frame: NaN, None or ""."""
    return df.isna() | df.eq("")


def _filled_rows(name: str, a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Return `a` with the columns of `b`, where blank cells of shared rows take `b`.

    Raises
    ------
    ValueError
        If a row of both frames holds different values in a cell filled on both sides.

    """
    a = a.reindex(columns=a.columns.union(b.columns, sort=False))
    b = b.reindex(index=a.index, columns=a.columns)
    a_blank, b_blank = _blank(a), _blank(b)
    differ = ~(a.eq(b) | a_blank | b_blank).to_numpy(dtype=bool).all(axis=1)
    if differ.any():
        msg = f"Both networks hold different data of group '{name}' for {a.index[differ].tolist()}."
        raise ValueError(msg)
    fill = a_blank & ~b_blank
    return a.mask(fill, b) if fill.to_numpy().any() else a


def _check_columns(name: str, columns: Sequence[str]) -> None:
    """Raise if a column makes a file key of the group ambiguous."""
    ambiguous = [c for c in columns if c == "i" or c.startswith(("t_", "pw_"))]
    if ambiguous:
        msg = f"Columns {ambiguous} of group '{name}' are not allowed: the file keys '{name}_i', '{name}_t_<attr>' and '{name}_pw_<attr>' are reserved for the index, the dynamic and the piecewise data."
        raise ValueError(msg)


def _check_name(name: str, users: Collection[str]) -> None:
    """Raise if `name` would make two readings next to the user groups `users`."""
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or name[0] == "_"
        or name != name.lower()
    ):
        msg = f"Group name {name!r} must be a lower-case Python identifier that does not start with '_'."
        raise ValueError(msg)
    if name in component_types_df.list_name.values:
        msg = f"Group name '{name}' is a component name."
        raise ValueError(msg)
    if name in RESERVED_NAMES:
        msg = f"Group name '{name}' is a reserved dimension name."
        raise ValueError(msg)
    if name in FILE_SLOTS:
        msg = f"Group name '{name}' is reserved for network data in files."
        raise ValueError(msg)
    if name in TAGS:
        msg = f"Group name '{name}' is a column that tags the members of a composite."
        raise ValueError(msg)
    if any(re.fullmatch(p.column, name) for p in POINTERS):
        msg = f"Group name '{name}' is a built-in pointer column, e.g. of `n.generators.bus` or `n.lines.type`."
        raise ValueError(msg)
    if name in NON_STRING_ATTRS:
        msg = f"Group name '{name}' is a standard attribute which is not a string, e.g. `n.generators.p_nom`."
        raise ValueError(msg)
    if hasattr(GroupsStore, name):
        msg = f"Group name '{name}' is an attribute of `n.groups`."
        raise ValueError(msg)
    tables = [*users, *component_types_df.list_name, *FILE_SLOTS]
    clash = [t for t in tables if t.startswith(f"{name}_") or name.startswith(f"{t}_")]
    if clash:
        msg = f"Group name '{name}' and the names {clash} must not extend one another with '_'."
        raise ValueError(msg)


def _check_composites(groups: Collection[str], composites: Collection[str]) -> None:
    """Raise if a user group and a composite type share a name or extend one another with '_'.

    Both are a dimension of the optimisation problem and the prefix of its entries.
    """
    clash = [
        (g, t)
        for g in groups
        for t in composites
        if g == t or g.startswith(f"{t}_") or t.startswith(f"{g}_")
    ]
    if clash:
        g, t = clash[0]
        msg = f"The group '{g}' and the composite type '{t}' must have different names that do not extend one another with '_'. Rename one of them."
        raise ValueError(msg)


def _check_keys(name: str, keys: list[str], users: Collection[str]) -> None:
    """Raise if the keys are not distinct pointer columns of other groups."""
    if len(set(keys)) < len(keys):
        msg = f"Keys {keys} of group '{name}' must be distinct."
        raise ValueError(msg)
    targets = {*BUILT_IN_GROUPS, *users} - {name}
    pointers = find_pointers(name, keys, groups=users)
    unknown = [
        k for k in keys if k not in pointers or pointers[k].target not in targets
    ]
    if unknown:
        msg = f"Keys {unknown} of group '{name}' are not groups. A key is the pointer column of a group, e.g. 'bus', 'carrier' or the name of a user group."
        raise ValueError(msg)


class Group(Table):
    """User group: a table without attribute schema.

    Its rows are the labels of the dimension named after the group. A column named
    after the group, on a component or on another group, points to these labels.
    Create a group with [`n.groups.add`][pypsa.components.groups.GroupsStore.add].
    Dtypes are inferred, so a file round trip may change them, e.g. Excel reads
    integral floats as integers and netCDF reads a missing string as "".

    Examples
    --------
    >>> n = pypsa.Network()
    >>> n.groups.add("country", ["DE", "FR"], nice_name=["Germany", "France"])
    'country' Group
    ---------------
    Attached to PyPSA Network 'Unnamed Network'
    Rows: 2
    >>> n.groups.country.static
         nice_name
    name
    DE     Germany
    FR      France

    """

    def __str__(self) -> str:
        """Get string representation of the group.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> str(n.groups.add("country"))
        "'country' Group"

        """
        return f"'{self.name}' Group"

    def __repr__(self) -> str:
        """Get representation of the group.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.add("Carrier", ["solar", "wind"])
        >>> n.groups.add("country", ["DE"])
        'country' Group
        ---------------
        Attached to PyPSA Network 'Unnamed Network'
        Rows: 1
        >>> n.groups.add("ccl", keys=["country", "carrier"], country="DE", carrier=["solar", "wind"])
        'ccl' Group
        -----------
        Attached to PyPSA Network 'Unnamed Network'
        Keys: country, carrier
        Rows: 2

        """
        if self.empty:
            return f"Empty {self}"
        lines = [str(self), "-" * len(str(self)), f"Attached to {self.n}"]
        if self.keys:
            lines.append(f"Keys: {', '.join(self.keys)}")
        lines.append(f"Rows: {len(self.names)}")
        return "\n".join(lines)

    @property
    def keys(self) -> tuple[str, ...]:
        """Key columns of the group, empty for a group without keys.

        Each key column points to another group. The key tuple of each row is unique.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.groups.add("country")
        Empty 'country' Group
        >>> n.groups.add("ccl", keys=["country", "carrier"]).keys
        ('country', 'carrier')

        """
        entry = self.n._registries.get("groups", {}).get(self.name, {})
        return tuple(entry.get("keys", ()))

    def add(
        self,
        name: str | int | Sequence[int | str] | None = None,
        suffix: str | Sequence[str] = "",
        overwrite: bool = False,
        return_names: bool | None = None,
        **kwargs: Any,
    ) -> pd.Index | None:
        """Add new rows to the group.

        Works like [`n.add`][pypsa.Network.add].
        A group with keys checks that key cells are not blank and key tuples are
        unique, and numbers new rows "0", "1", ... if no names are passed.

        Parameters
        ----------
        name : str or int or list of str or list of int, optional
            Row name(s). Required for a group without keys.
        suffix : str or list of str, default ""
            Suffix added to each name.
        overwrite : bool, default False
            If True, existing rows with the same names are overwritten.
        return_names : bool | None, default=None
            Whether to return the names of the new rows.
        kwargs : Any
            Columns of the new rows.

        Returns
        -------
        new_names : pandas.Index or None
            Names of the new rows if return_names is `True`, otherwise `None`.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.add("Carrier", ["solar", "wind"])
        >>> n.groups.add("country", ["DE", "FR"])
        'country' Group
        ---------------
        Attached to PyPSA Network 'Unnamed Network'
        Rows: 2
        >>> ccl = n.groups.add("ccl", keys=["country", "carrier"])
        >>> ccl.add(country=["DE", "FR"], carrier="solar", max=[5e3, 8e3])
        >>> ccl.static
             country carrier     max
        name
        0         DE   solar  5000.0
        1         FR   solar  8000.0

        """
        _check_columns(self.name, list(kwargs))
        if name is None:
            name = self._free_names(kwargs)
        static, dynamic = self.static, dict(self.dynamic)
        new_names = super().add(
            name, suffix, overwrite=overwrite, return_names=return_names, **kwargs
        )
        try:
            self._check_key_cells()
        except ValueError:
            self.static, self.dynamic = static, Dict(dynamic)
            raise
        return new_names

    def _free_names(self, kwargs: dict[str, Any]) -> str | list[str]:
        """Return unused labels "0", "1", ..., one per row given by the key columns.

        A single label is a string, so that a Series adds dynamic data as in `add`.
        """
        if not self.keys:
            msg = f"Pass the row names of group '{self.name}'. Only a group with keys numbers its rows."
            raise ValueError(msg)
        lengths = [len(kwargs[k]) for k in self.keys if is_1d_list_like(kwargs.get(k))]
        free = (str(i) for i in count() if str(i) not in self.names)
        return list(islice(free, max(lengths))) if lengths else next(free)

    def _united(self, other: Group, with_time: bool = True) -> Group:
        """Return a new table with the rows of this group followed by those of `other`.

        Parameters
        ----------
        other : Group
            Group of the same name, e.g. of another network.
        with_time : bool, default True
            Whether to take the dynamic data of `other`.

        Returns
        -------
        Group
            New table, attached to the network of this group, with dynamic data
            aligned to its snapshots. Blank cells of a row in both groups take the
            value of `other`.

        Raises
        ------
        ValueError
            If a row of both groups holds different data.

        """
        united = Group(self.n, self.name)
        for table in (self, other):
            united._set_static(_filled_rows(self.name, united.static, table.static))
            shared = united.static.index.intersection(table.static.index)
            united._import_static(table.static.drop(shared))
            dynamic = table.dynamic if with_time or table is self else {}
            for attr, df in dynamic.items():
                if attr in united.dynamic:
                    filled = _filled_rows(self.name, united.dynamic[attr].T, df.T)
                    united._set_dynamic(attr, filled.T)
                united._import_dynamic(attr, df)
        united._reindex_snapshots()
        return united

    def _keep_buses(self, buses: pd.Index) -> None:
        """Drop rows whose bus key is not in `buses` and blank other such bus cells."""
        columns = list(find_pointers(self.name, self.static.columns, "Bus"))
        cells = self.static[columns]
        outside = ~(_blank(cells) | cells.isin(buses))
        keys = [c for c in columns if c in self.keys]
        blanked = {c: cells[c].mask(outside[c]) for c in columns if c not in keys}
        self._set_static(self.static.assign(**blanked))
        dropped = self.static.index[outside[keys].any(axis=1)]
        self._drop(dropped.unique("name"))

    def _check_key_cells(self) -> None:
        """Raise if a key cell is blank or a key tuple repeats."""
        keys = list(self.keys)
        if not keys:
            return
        rows = self.static.reindex(columns=keys).reset_index()
        blank = rows[keys].isna() | rows[keys].eq("")
        if blank.to_numpy().any():
            names = rows["name"][blank.any(axis=1)].unique().tolist()
            msg = f"Key cells of group '{self.name}' must not be blank. Fill the columns {keys} in the rows {names}."
            raise ValueError(msg)
        levels = [level for level in self.static.index.names if level != "name"]
        repeated = rows.duplicated([*levels, *keys], keep=False)
        if repeated.any():
            names = rows["name"][repeated].unique().tolist()
            msg = f"Key tuples of group '{self.name}' must be unique. The rows {names} share theirs."
            raise ValueError(msg)


class GroupsStore:
    """Store of the groups of a network, reachable as `n.groups`.

    It shows the built-in groups (the same objects as `n.c.buses`, `n.c.carriers`
    and `n.c.global_constraints`) and the user groups. Access a group by attribute
    or item, iterate over the groups, or check if a name is a group.

    Examples
    --------
    >>> n = pypsa.Network()
    >>> n.groups.add("country", ["DE", "FR"])
    'country' Group
    ---------------
    Attached to PyPSA Network 'Unnamed Network'
    Rows: 2
    >>> n.groups
    PyPSA Groups Store
    ==================
    - 0 'Bus' Components
    - 0 'Carrier' Components
    - 0 'GlobalConstraint' Components
    - 2 'country' Group
    >>> n.groups.carriers is n.c.carriers
    True
    >>> "country" in n.groups
    True

    """

    def __init__(self, n: Network) -> None:
        """Initialize the store of the network `n`."""
        self._n = n

    @property
    def _user_names(self) -> tuple[str, ...]:
        """Names of the user groups, in the order of creation."""
        return tuple(stored(self._n._registries, "groups"))

    def _user_groups(self) -> list[Group]:
        """User groups, in the order of creation."""
        return [self._user_group(name) for name in self._user_names]

    def _user_group(self, name: str) -> Group:
        """Get the table of a registered user group, creating it if missing."""
        tables = self._n._groups
        if name not in tables:
            tables[name] = Group(self._n, name)
        return tables[name]

    def _copy_from(self, other: GroupsStore, with_time: bool = True) -> None:
        """Fill the user groups with the data of the user groups of `other`.

        The groups must be registered already. Dynamic data is aligned to the
        snapshots of this network.

        Parameters
        ----------
        other : GroupsStore
            Groups of the source network.
        with_time : bool, default True
            Whether to copy the dynamic data.

        """
        for source in other._user_groups():
            empty = Group(self._n, source.name)
            self._n._groups[source.name] = empty._united(source, with_time)

    def __getitem__(self, name: str) -> Table:
        """Get a group by name.

        Built-in groups go by their list name (`"carriers"`), user groups by their
        name (`"country"`).

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.groups["carriers"] is n.c.carriers
        True

        """
        if name in BUILT_IN_GROUPS.values():
            return self._n.components[name]
        if name not in self._user_names:
            msg = f"Network has no group '{name}'."
            raise KeyError(msg)
        return self._user_group(name)

    def __getattr__(self, name: str) -> Table:
        """Get a group by attribute access, e.g. `n.groups.country`."""
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(e.args[0]) from e

    def __iter__(self) -> Iterator[Table]:
        """Iterate over the built-in groups, then the user groups."""
        builtins = [self._n.components[name] for name in BUILT_IN_GROUPS.values()]
        return iter([*builtins, *self._user_groups()])

    def __len__(self) -> int:
        """Get the number of groups, built-in groups included."""
        return len(BUILT_IN_GROUPS) + len(self._user_names)

    def __contains__(self, name: object) -> bool:
        """Check if `name` is a group."""
        return name in BUILT_IN_GROUPS.values() or name in self._user_names

    def __dir__(self) -> list[str]:
        """List attributes and group names, for tab completion."""
        return [*super().__dir__(), *BUILT_IN_GROUPS.values(), *self._user_names]

    def __repr__(self) -> str:
        """Get representation of the store."""
        rows = "\n".join(f"- {len(group)} {group}" for group in self)
        return f"PyPSA Groups Store\n==================\n{rows}"

    def add(
        self,
        name: str,
        names: str | int | Sequence[int | str] | None = None,
        keys: Sequence[str] | None = None,
        **columns: Any,
    ) -> Group:
        """Add a user group and optionally its first rows.

        The name of a group is also its dimension and its pointer column: a column
        `name` on a component or on another group points to the rows of the group.

        Parameters
        ----------
        name : str
            Name of the group, e.g. `"country"`.
        names : str or int or list of str or list of int, optional
            Names of the first rows. A group with keys numbers them "0", "1", ...
            if not given.
        keys : list of str, optional
            Key columns. Each is a pointer column of another group, e.g.
            `"carrier"`, `"bus"` or the name of a user group.
        **columns : Any
            Columns of the first rows, as in [pypsa.Network.add][].

        Returns
        -------
        Group
            The new group.

        Raises
        ------
        ValueError
            If the name or the keys are not allowed, or the rows break the key
            rules. The network is then unchanged.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.add("Carrier", ["solar", "onwind"])
        >>> n.groups.add("country", ["DE", "FR"], nice_name=["Germany", "France"])
        'country' Group
        ---------------
        Attached to PyPSA Network 'Unnamed Network'
        Rows: 2
        >>> n.groups.add(
        ...     "ccl",
        ...     keys=["country", "carrier"],
        ...     country=["DE", "DE"],
        ...     carrier=["solar", "onwind"],
        ...     max=[50e3, 80e3],
        ... )
        'ccl' Group
        -----------
        Attached to PyPSA Network 'Unnamed Network'
        Keys: country, carrier
        Rows: 2

        """
        if name in self._user_names:
            msg = f"Group '{name}' exists already. Add rows with `n.groups.{name}.add` or remove it first."
            raise ValueError(msg)
        _check_name(name, self._user_names)
        _check_composites([name], stored(self._n._registries, "composites"))
        keys = list(keys or [])
        _check_keys(name, keys, self._user_names)
        self._n._registries.setdefault("groups", {})[name] = {"keys": keys}
        group = self._n._groups[name] = Group(self._n, name)
        if names is not None or columns:
            try:
                group.add(names, **columns)
            except Exception:
                self.remove(name)
                raise
        return group

    def _check_unused(self, name: str) -> None:
        """Raise if the stored overrides of the network do not hold without the user group `name`."""
        n = self._n
        if not n.optimize.overrides:
            return
        definitions = {k: v for k, v in n._registries["groups"].items() if k != name}
        root = {**n._registries, "groups": definitions}
        try:
            keys_with(n, root, {k: v for k, v in n._groups.items() if k != name})
        except ValueError as e:
            msg = f"The stored overrides {list(n.optimize.overrides)} need the group '{name}'. Unregister the ones that use it first. Without the group: {e}"
            raise ValueError(msg) from e

    def remove(self, name: str) -> None:
        """Remove a user group with its data.

        Pointer columns to the group stay as plain columns.

        Parameters
        ----------
        name : str
            Name of the group.

        Raises
        ------
        ValueError
            If the group is built in, a key of another group, or used by a
            stored override of `n.optimize.overrides`.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.groups.add("country")
        Empty 'country' Group
        >>> n.groups.remove("country")
        >>> "country" in n.groups
        False

        """
        if name in BUILT_IN_GROUPS.values():
            msg = f"'{name}' is a built-in group and cannot be removed."
            raise ValueError(msg)
        if name not in self._user_names:
            msg = f"Network has no group '{name}'."
            raise KeyError(msg)
        users = [g.name for g in self._user_groups() if name in g.keys]
        if users:
            msg = f"Group '{name}' is a key of the groups {users}. Remove them first."
            raise ValueError(msg)
        self._check_unused(name)
        definitions = self._n._registries["groups"]
        del definitions[name]
        if not definitions:
            del self._n._registries["groups"]
        self._n._groups.pop(name, None)
