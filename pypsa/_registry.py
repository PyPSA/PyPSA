# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Registry of user definitions, stored in `n._registries` by kind and name."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pypsa.network.abstract import _NetworkABC


def united(n: _NetworkABC, other: _NetworkABC) -> dict[str, dict]:
    """Return the entries of `n` followed by those of `other`; raise if a name holds two different entries."""
    root = copy.deepcopy(n._registries)
    for kind, theirs in other._registries.items():
        mine = root.setdefault(kind, {})
        clash = sorted(k for k in mine.keys() & theirs.keys() if mine[k] != theirs[k])
        if clash:
            msg = f"Both networks register a different {kind!r} entry under the names {clash}."
            raise ValueError(msg)
        mine |= copy.deepcopy({k: e for k, e in theirs.items() if k not in mine})
    return root


def ordered(root: Mapping[str, Mapping[str, Any]]) -> dict[str, list]:
    """Return `root` with its entries as lists, so that a comparison sees their order.

    The order matters because it is the order in which the entries are applied.
    """
    return {k: list(v.items()) for k, v in root.items()}
