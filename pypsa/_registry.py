# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The composite types and stored overrides a network registers: their stored state and every change to it.

A network keeps them in `n._registries`, by kind and by name in the order they
were registered. A build lays them over the formulation in that order, the
composite types before the stored overrides, so an entry may build on any
entry laid before it. Every change is tried first: the network keeps it only
where the default formulation holds with it. A saved network holds the
registries in a slot of their own, apart from `n.meta`.
"""

from __future__ import annotations

import copy
import json
import re
from abc import abstractmethod
from collections.abc import Collection, Iterator, Mapping
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from pypsa import Network

#: The columns that tag a member of a composite.
TAGS = ["composite", "composite_type", "composite_member"]


def jsonable(content: Any, what: str) -> Any:
    """Return `content` as JSON reads it back, a deep copy.

    Raises
    ------
    ValueError
        `content` changes under the round trip, as a NumPy number, a date, a
        tuple or a key that is no str does.

    """
    try:
        read = json.loads(json.dumps(content))
    except (TypeError, ValueError):
        read = None
    if read != content:
        msg = f"{what} holds a value that JSON cannot store. Use only mappings with str keys, lists, str, numbers, bool and None."
        raise ValueError(msg)
    return read


def _strings(entry: Any) -> Iterator[str]:
    """Yield the strings of a math entry, its descriptions left out."""
    if isinstance(entry, Mapping):
        for key, value in entry.items():
            if key != "description":
                yield from _strings(value)
    elif isinstance(entry, list):
        for value in entry:
            yield from _strings(value)
    elif isinstance(entry, str):
        yield entry


def text(entry: Any) -> str:
    """Return the strings of a math entry joined by spaces, its descriptions left out."""
    return " ".join(_strings(entry))


def stored(root: Any, kind: str) -> dict[str, Any]:
    """Return the entries of one kind in the registries `root`, by name in the order they were registered.

    Raises
    ------
    ValueError
        The registries, or their entries of this kind, are no mapping of names
        to mappings, as a malformed saved file gives.

    """
    nested = isinstance(root, Mapping)
    entries = root.get(kind, {}) if nested else root
    if not isinstance(entries, Mapping) or not all(
        isinstance(e, Mapping) for e in entries.values()
    ):
        where = f" [{kind!r}]" if nested else ""
        msg = f"The saved registries{where} must map each name to a mapping, not {type(entries).__name__}: {str(entries)[:200]}. Fix or delete them in the saved file."
        raise ValueError(msg)
    return dict(entries)


def registries(n: Network) -> list[Registry]:
    """Return the registries of `n` in the order a build lays them."""
    return [n.composites, n.optimize.overrides]


class Registry[V](Mapping[str, V]):
    """The entries of one kind a network registers, by name in the order they were registered.

    It reads as a mapping of each name to its entry. Change it with
    `register`, `unregister` and `clear`.
    """

    #: The key of the kind in `n._registries`.
    kind: ClassVar[str]
    #: What an entry is called.
    noun: ClassVar[str]
    #: The key of a stored entry that holds the math its author wrote.
    _math: ClassVar[str]

    def __init__(self, n: Network) -> None:
        """Bind the registry to the network."""
        self._n = n

    def __contains__(self, name: object) -> bool:
        """Whether an entry of this name is registered."""
        return name in self._stored()

    def __iter__(self) -> Iterator[str]:
        """Iterate the names of the entries in order."""
        return iter(self._stored())

    def __len__(self) -> int:
        """Count the entries."""
        return len(self._stored())

    def __eq__(self, other: object) -> bool:
        """Whether both hold the same entries in the same order, since a later one wins."""
        if not isinstance(other, type(self)):
            return NotImplemented
        return list(self._stored().items()) == list(other._stored().items())

    def __repr__(self) -> str:
        """List the names of the entries."""
        return f"{type(self).__name__} {list(self)}"

    def unregister(self, name: str) -> None:
        """Unregister an entry, also one that no longer fits the formulation.

        Parameters
        ----------
        name : str
            The name of the entry.

        Raises
        ------
        KeyError
            No entry of this name is registered.
        ValueError
            Instances of the composite type exist, or a later composite type
            or a stored override depends on the entry. Nothing is
            unregistered then.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> up = {"constraints": {"Generator_p_ramp_limit_up": None}}
        >>> n.optimize.overrides.register(up, name="no_ramp")
        >>> n.optimize.overrides.unregister("no_ramp")
        >>> n.optimize.overrides
        Overrides []

        """
        self._entry(name)
        self._drop([name])

    def clear(self) -> None:
        """Unregister all entries, also those that no longer fit the formulation.

        Raises
        ------
        ValueError
            Instances of a composite type exist, or a stored override depends
            on an entry. Nothing is unregistered then.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> pair = {"name": "pair", "components": {"Generator": {"up": {}, "down": {}}}}
        >>> n.composites.register(pair)
        >>> n.composites.clear()
        >>> n.composites
        Composites []

        """
        self._drop(list(self._stored()))

    @abstractmethod
    def _writes(self, name: str) -> tuple[set[str], set[str]]:
        """Return the keys the entry `name` writes and those it creates, as `section.key`."""

    @classmethod
    def _told(cls, entry: Any) -> Any:
        """Return what tells a stored entry from another of its name."""
        return entry

    def _check_droppable(self, names: Collection[str]) -> None:
        """Refuse to unregister the entries `names` where something outside the registries needs them."""

    def _stored(self) -> dict[str, Any]:
        """Return the stored entries, by name in the order they were registered.

        Raises
        ------
        ValueError
            The registries of the network, or its entries of this kind, are no
            mapping of names to mappings, as a malformed saved file gives.

        """
        return stored(self._n._registries, self.kind)

    def _entry(self, name: str) -> Any:
        """Return the stored entry of a name.

        Raises
        ------
        KeyError
            None of this name is registered.

        """
        stored = self._stored()
        if name not in stored:
            msg = f"No {self.noun} {name!r} is registered."
            raise KeyError(msg)
        return stored[name]

    def _check_free(self, name: str, overwrite: bool) -> None:
        """Refuse a name that is registered, unless its entry is to be replaced.

        Raises
        ------
        ValueError
            The name is registered and `overwrite` is False.

        """
        if name in self._stored() and not overwrite:
            msg = f"The {self.noun} {name!r} is registered already. Pass `overwrite=True` to replace it."
            raise ValueError(msg)

    def _store(self, name: str, content: Any) -> None:
        """Store `content` under a name, in the place of the entry of that name where there is one.

        Raises
        ------
        ValueError
            The default formulation does not hold with it, as where an entry laid
            after it builds on what it replaces. Nothing is stored then.

        """
        root = self._with(self._stored() | {name: content})
        keys_with(self._n, root)
        self._n._registries = root

    def _drop(self, names: Collection[str]) -> None:
        """Unregister the entries `names` unless something needs them.

        Raises
        ------
        ValueError
            `_check_droppable` refuses them; an entry that stays, a later one
            of its kind or one of a later kind, builds on one of them; or the
            formulation held with them and does not without.

        """
        self._check_droppable(names)
        rest = self._with({k: e for k, e in self._stored().items() if k not in names})
        try:
            keys_with(self._n, rest)
        except ValueError as e:
            for name in names:
                healthy = _builds(self._n, self._lower(name, with_it=True))
                if healthy and (dependents := self._dependents(name, names)):
                    msg = f"{dependents} depend on {name!r}. Unregister them first."
                    raise ValueError(msg) from e
            if _builds(self._n, self._n._registries):
                raise
        self._n._registries = rest

    def _dependents(self, name: str, gone: Collection[str]) -> list[str]:
        """Return the entries that a build lays after the entry `name` and that build on it, without those of its kind in `gone`.

        An entry builds on it where its math writes a key that `name` writes, or
        names a key that `name` creates.
        """
        from pypsa.optimization.spec.layers import flatten_patch  # noqa: PLC0415

        stored = self._stored()
        touched, created = self._writes(name)
        words = [key.rpartition(".")[2] for key in created]

        def builds_on(math: Mapping[str, Any]) -> bool:
            if touched & flatten_patch(math).keys():
                return True
            written = text(math)
            return any(re.search(rf"\b{re.escape(w)}\b", written) for w in words)

        names = list(stored)
        later = [
            (k, stored[k].get(self._math, {}))
            for k in names[names.index(name) + 1 :]
            if k not in gone
        ]
        kinds = registries(self._n)
        order = [r.kind for r in kinds]
        for after in kinds[order.index(self.kind) + 1 :]:
            later += [(k, e.get(after._math, {})) for k, e in after._stored().items()]
        return [k for k, math in later if builds_on(math)]

    def _lower(self, name: str, with_it: bool = False) -> dict[str, Any]:
        """Return the registries a build lays before the entry `name`, with the entry on request and the kinds without a registry as they are.

        Where no entry has this name, they are those it lays before a new one.
        """
        kinds = [r.kind for r in registries(self._n)]
        root = {k: v for k, v in self._n._registries.items() if k not in kinds}
        for r in registries(self._n):
            root[r.kind] = r._stored()
            if r.kind == self.kind:
                names = list(root[r.kind])
                kept = names[: names.index(name)] if name in names else names
                if with_it:
                    kept.append(name)
                root[r.kind] = {k: root[r.kind][k] for k in kept}
                break
        return root

    def _with(self, stored: Mapping[str, Any]) -> dict[str, Any]:
        """Return the registries of the network with `stored` as the entries of this kind, the kind left out where there are none."""
        root = {k: v for k, v in self._n._registries.items() if k != self.kind}
        return root | {self.kind: dict(stored)} if stored else root


def keys_with(
    n: Network, root: dict[str, Any], groups: dict[str, Any] | None = None
) -> set[str]:
    """Return the keys the default formulation declares with the registries `root` and the user group tables `groups`, which `n` does not keep.

    Raises
    ------
    ValueError
        The formulation does not hold with them.

    """
    from pypsa.optimization.spec.layers import check_stack  # noqa: PLC0415

    before = n._registries, n._groups
    n._registries = root
    n._groups = n._groups if groups is None else groups
    try:
        return check_stack(n)
    finally:
        n._registries, n._groups = before


def _builds(n: Network, root: dict[str, Any]) -> bool:
    """Whether the default formulation holds with the registries `root`."""
    try:
        keys_with(n, root)
    except ValueError:
        return False
    return True


def united(n: Network, other: Network) -> dict[str, Any]:
    """Return the entries of `n` followed by those of `other`, keeping every kind.

    Raises
    ------
    ValueError
        A name holds a different entry in both, an override told by its patch.

    """
    known = {r.kind: r for r in registries(n)}
    root = copy.deepcopy(n._registries)
    for kind, theirs in other._registries.items():
        mine = root.setdefault(kind, {})
        registry = known.get(kind)
        told = registry._told if registry else Registry._told
        clash = sorted(
            k for k in mine.keys() & theirs.keys() if told(mine[k]) != told(theirs[k])
        )
        if clash:
            noun = registry.noun if registry else f"{kind!r} entry"
            msg = f"Both networks register a different {noun} under the names {clash}. Rename or unregister them in one network before you merge."
            raise ValueError(msg)
        mine |= copy.deepcopy({k: e for k, e in theirs.items() if k not in mine})
    return root


def check_united(n: Network, root: dict[str, Any], groups: dict[str, Any]) -> None:
    """Check that the default formulation holds with the united registries `root` and user group tables `groups` of a merge into `n`.

    Raises
    ------
    ValueError
        It does not hold.

    """
    try:
        keys_with(n, root, groups)
    except ValueError as e:
        msg = f"The composite types and stored overrides of both networks do not work together. Unregister the conflicting ones in one network before you merge. Cause: {e}"
        raise ValueError(msg) from e


def ordered(root: Mapping[str, Mapping[str, Any]]) -> dict[str, list]:
    """Return the registries `root` in a form that compares the order of the entries too."""
    return {k: list(v.items()) for k, v in root.items()}
