# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Registry of pointer columns, i.e. columns whose values are names in another table."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

from pypsa.components.types import component_types_df
from pypsa.constants import RE_PORTS, RE_PORTS_GE_2

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    import pandas as pd


@dataclass(frozen=True)
class Pointer:
    """Declaration of a pointer column.

    Parameters
    ----------
    target : str
        Component type name or user group name of the table the column points
        to, e.g. "Bus" or "country".
    column : str or re.Pattern
        Pattern which must fully match the column name.
    components : frozenset of str or None
        Component type names which hold the column. None matches any component.
    optional : bool
        Whether an empty string means "no reference" instead of an unknown name.

    """

    target: str
    column: str | re.Pattern[str]
    components: frozenset[str] | None = None
    optional: bool = False

    def matches(self, component: str, column: str) -> bool:
        """Check if the column of the component is declared by this pointer."""
        in_component = self.components is None or component in self.components
        return in_component and re.fullmatch(self.column, column) is not None


_BRANCHES = frozenset(
    component_types_df.index[component_types_df.category.str.endswith("_branch")]
)

POINTERS: list[Pointer] = [
    Pointer("Bus", "bus", frozenset({"GlobalConstraint"}), optional=True),
    Pointer("Bus", "slack_bus", frozenset({"SubNetwork"}), optional=True),
    Pointer("Bus", RE_PORTS_GE_2, _BRANCHES, optional=True),
    Pointer("Bus", RE_PORTS),
    Pointer("Carrier", "carrier", optional=True),
    Pointer("Generator", "generator", frozenset({"Bus"}), optional=True),
    Pointer(
        "SubNetwork",
        "sub_network",
        frozenset({"Bus", "Line", "Transformer"}),
        optional=True,
    ),
    Pointer("LineType", "type", frozenset({"Line"}), optional=True),
    Pointer("TransformerType", "type", frozenset({"Transformer"}), optional=True),
]
"""Built-in pointers. The first matching pointer declares a column."""


@cache
def _group_pointer(group: str) -> Pointer:
    """Declare the column named after a user group as a pointer to it."""
    return Pointer(group, re.compile(re.escape(group)), optional=True)


def find_pointers(
    component: str,
    columns: Iterable[str],
    target: str | None = None,
    groups: Iterable[str] = (),
) -> dict[str, Pointer]:
    """Find the pointer columns of a component.

    Parameters
    ----------
    component : str
        Component type name, e.g. "Link", or name of a user group.
    columns : iterable of str
        Column names to check.
    target : str, optional
        Only return pointers to this component type or user group.
    groups : iterable of str, default ()
        Names of the user groups of the network. A column named after one of
        them points to it.

    Returns
    -------
    dict
        Mapping of column name to its pointer declaration.

    """
    declared = [*POINTERS, *(_group_pointer(g) for g in groups)]
    found = {}
    for column in columns:
        pointer = next((p for p in declared if p.matches(component, column)), None)
        if pointer is not None and target in (None, pointer.target):
            found[column] = pointer
    return found


def group_pointers(
    table: str, columns: Iterable[str], groups: Collection[str]
) -> dict[str, str]:
    """Return the group each column of `table` points to, for the columns which point to one of `groups`."""
    pointers = find_pointers(table, columns, groups=groups)
    return {c: p.target for c, p in pointers.items() if p.target in groups}


def check_group_pointers(df: pd.DataFrame, table: str, groups: Collection[str]) -> None:
    """Check that the filled cells of the columns of `table` which point to `groups` are strings.

    Raises
    ------
    TypeError
        A filled cell is not a string. The labels of a group are strings, so
        another type would not match them.

    """
    for column, group in group_pointers(table, df.columns, groups).items():
        cells = df[column].dropna()
        wrong = cells[[not isinstance(v, str) for v in cells]]
        if not wrong.empty:
            value = wrong.iloc[0]
            msg = f"Column '{column}' of {table} points to the group '{group}' and must hold strings, but holds {value!r} ({type(value).__name__}). Pass the labels as strings, e.g. '{value}'."
            raise TypeError(msg)
