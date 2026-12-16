# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Library entries: one per OGS type, read from `entries/*.yaml`.

An entry binds a type to its target and to the two declarative layers of its
translator, the field map and the `ext` keys it reads, and names its hook.

```yaml
type: ThermalStandard
target: composite        # composite | component | group | override | absorbed
composite: {...}         # a composite definition without `name`
map:                     # parameter -> directive
  bus: {ref: bus}
  p_nom: {field: rating, unit: MW}
hook: thermal_cost       # a function in `hooks.py`
reads: [operation_cost]  # the fields the hook reads, for the report
ext: []                  # the `ext` keys the entry reads
```

A `component` target adds each instance as one plain component instead, as
buses: `component` has the shape of a composite definition with one member,
named `name: $name`, and no math. Its parameters fill the member's template.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).parent
TARGETS = {"composite", "component", "group", "override", "absorbed"}


@dataclass
class Entry:
    """The binding of one OGS type to a target and its translator."""

    type: str
    target: str
    description: str = ""
    composite: dict | None = None
    component: dict | None = None
    map: dict[str, Any] = field(default_factory=dict)
    hook: str | None = None
    reads: list[str] = field(default_factory=list)
    ext: list[str] = field(default_factory=list)
    inherit: list[str] = field(default_factory=list)
    sum_existing: list[str] = field(default_factory=list)
    group: dict | None = None
    override: dict | None = None
    standin: dict | None = None

    def __post_init__(self) -> None:
        """Check the target and the shape of the map."""
        if self.target not in TARGETS:
            msg = f"The entry of {self.type} has the target {self.target!r}, not one of {sorted(TARGETS)}."
            raise ValueError(msg)
        for param, d in self.map.items():
            if isinstance(d, dict) and not d.keys() <= {
                "field",
                "ref",
                "const",
                "table",
                "series",
                "ext",
                "fallback",
                "unit",
                "per_unit_of",
                "base_voltage",
                "key",
            }:
                msg = f"The map of {self.type} gives {param} the unknown directives {sorted(d)}."
                raise ValueError(msg)
        if self.target == "component":
            members = [
                (c, m)
                for c, ms in (self.component or {}).get("components", {}).items()
                for m in ms.values()
            ]
            if (
                len(members) != 1
                or members[0][1].get("name") != "$name"
                or (self.component or {}).get("math")
            ):
                msg = f"The component entry of {self.type} needs one member named `name: $name` and no math."
                raise ValueError(msg)

    @property
    def definition(self) -> dict:
        """Return the composite or component definition."""
        return (self.composite if self.target == "composite" else self.component) or {}

    @property
    def template(self) -> tuple[str, dict[str, Any]]:
        """Return the class and the template, without `name`, of a component entry."""
        ((cls, members),) = self.definition["components"].items()
        ((attrs),) = members.values()
        return cls, {k: v for k, v in attrs.items() if k != "name"}

    @property
    def named_class(self) -> str | None:
        """Return the class of the member that takes the instance's name."""
        for c, members in self.definition.get("components", {}).items():
            if any("name" in m for m in members.values()):
                return c
        return None


def load_entries(directory: Path = HERE / "entries") -> dict[str, Entry]:
    """Return the entries of every YAML file in a directory, by OGS type."""
    out = {}
    for path in sorted(directory.glob("*.yaml")):
        e = Entry(**yaml.safe_load(path.read_text()))
        out[e.type] = e
    return out


def load_ignored(path: Path = HERE / "ignore.yaml") -> dict[str, str]:
    """Return the types the library skips on purpose, each with its reason."""
    return {
        t: reason
        for reason, types in yaml.safe_load(path.read_text()).items()
        for t in types
    }


def load_tables(path: Path = HERE / "tables.yaml") -> dict[str, dict[tuple, Any]]:
    """Return the code tables, keyed by tuples of codes; `*` matches any second code."""
    raw = yaml.safe_load(path.read_text())
    return {
        name: {tuple(k.split(",")): v for k, v in table.items()}
        for name, table in raw.items()
    }
