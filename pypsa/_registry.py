# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The definitions a network registers: their stored state, how it is saved, copied and merged.

A network keeps them in `n._registries`, by kind and by name in the order they
were registered. A saved network holds the registries under the meta key
`"_pypsa"`.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pypsa import Network
    from pypsa.network.abstract import _NetworkABC

ROOT = "_pypsa"


def entries(n: Network, kind: str) -> dict[str, Any]:
    """Return the stored entries of a kind, by name in the order they were registered.

    Raises
    ------
    ValueError
        The registries of the network, or its entries of this kind, are no
        mapping of names to mappings, as a saved network with a malformed meta
        key `"_pypsa"` gives.

    """
    root = n._registries
    nested = isinstance(root, Mapping)
    stored = root.get(kind, {}) if nested else root
    if not isinstance(stored, Mapping) or not all(
        isinstance(e, Mapping) for e in stored.values()
    ):
        where = f"[{ROOT!r}][{kind!r}]" if nested else f"[{ROOT!r}]"
        msg = f"The saved meta {where} must map each name to a mapping, not {type(stored).__name__}: {str(stored)[:200]}. Fix or delete it in the saved file."
        raise ValueError(msg)
    return dict(stored)


def unite(n: Network, other: Network) -> None:
    """Add the entries of `other` to those of `n`, after them, for every kind either holds.

    Raises
    ------
    ValueError
        A name holds a different entry of the same kind in both. Nothing
        changes then.

    """
    root = {}
    for kind in dict.fromkeys([*n._registries, *other._registries]):
        mine, theirs = entries(n, kind), entries(other, kind)
        clash = sorted(k for k in mine.keys() & theirs.keys() if mine[k] != theirs[k])
        if clash:
            msg = f"Both networks register a different {kind!r} entry under the names {clash}. Rename or unregister them in one network before you merge."
            raise ValueError(msg)
        if both := mine | {k: e for k, e in theirs.items() if k not in mine}:
            root[kind] = copy.deepcopy(both)
    n._registries = root


def ordered(root: Mapping[str, Mapping[str, Any]]) -> dict[str, list]:
    """Return the registries `root` in a form that compares the order of the entries too."""
    return {k: list(v.items()) for k, v in root.items()}


def saved(n: _NetworkABC) -> dict[str, Any]:
    """Return the meta that saves the registries of `n`, none where it has no entries."""
    return {ROOT: n._registries} if n._registries else {}


def restore(n: _NetworkABC, meta: dict[str, Any]) -> None:
    """Give `n` the registries a saved `meta` holds, and take them out of `meta`."""
    n._registries = meta.pop(ROOT, {})


def carry(n: _NetworkABC, new: _NetworkABC) -> None:
    """Give `new` a deep copy of the registries of `n`.

    Parameters
    ----------
    n : Network
        The network to take the registries from.
    new : Network
        The network built from `n`, which keeps a copy that shares nothing with `n`.

    """
    new._registries = copy.deepcopy(n._registries)
