# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Registry of pointer columns, i.e. columns whose values are names in another table."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pypsa.constants import RE_PORTS, RE_PORTS_GE_2

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True)
class Pointer:
    """Declaration of a pointer column.

    Parameters
    ----------
    target : str
        Component type name of the table the column points to, e.g. "Bus".
    column : re.Pattern
        Pattern which must fully match the column name. A capture group, if present,
        gives the port, e.g. "2" for column "bus2".
    components : frozenset of str or None
        Component type names which hold the column. None matches any component.
    optional : bool
        Whether an empty string means "no reference" instead of an unknown name.

    """

    target: str
    column: re.Pattern[str]
    components: frozenset[str] | None = None
    optional: bool = False

    def matches(self, component: str, column: str) -> bool:
        """Check if the column of the component is declared by this pointer."""
        in_component = self.components is None or component in self.components
        return in_component and self.column.fullmatch(column) is not None

    def port(self, column: str) -> str | None:
        """Get the port of a matching column, or None if the pointer has no ports."""
        match = self.column.fullmatch(column)
        if match is None:
            msg = f"Column '{column}' does not match pointer pattern '{self.column.pattern}'."
            raise ValueError(msg)
        return match.group(1) if self.column.groups else None


_BRANCHES = frozenset({"Line", "Transformer", "Link", "Process"})

POINTERS: list[Pointer] = [
    Pointer("Bus", re.compile("bus"), frozenset({"GlobalConstraint"}), optional=True),
    Pointer("Bus", re.compile("slack_bus"), frozenset({"SubNetwork"}), optional=True),
    Pointer("Bus", RE_PORTS_GE_2, _BRANCHES, optional=True),
    Pointer("Bus", RE_PORTS),
    Pointer("Carrier", re.compile("carrier"), optional=True),
    Pointer("Generator", re.compile("generator"), frozenset({"Bus"}), optional=True),
    Pointer(
        "SubNetwork",
        re.compile("sub_network"),
        frozenset({"Bus", "Line", "Transformer"}),
        optional=True,
    ),
    Pointer("LineType", re.compile("type"), frozenset({"Line"}), optional=True),
    Pointer(
        "TransformerType", re.compile("type"), frozenset({"Transformer"}), optional=True
    ),
]
"""Built-in pointers. The first matching pointer declares a column."""


def find_pointers(
    component: str, columns: Iterable[str], target: str | None = None
) -> dict[str, Pointer]:
    """Find the pointer columns of a component.

    Parameters
    ----------
    component : str
        Component type name, e.g. "Link".
    columns : iterable of str
        Column names to check.
    target : str, optional
        Only return pointers to this component type.

    Returns
    -------
    dict
        Mapping of column name to its pointer declaration.

    """
    found = {}
    for column in columns:
        pointer = next((p for p in POINTERS if p.matches(component, column)), None)
        if pointer is not None and target in (None, pointer.target):
            found[column] = pointer
    return found
