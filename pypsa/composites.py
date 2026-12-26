# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Composites: reusable groups of components with the math that ties them.

A composite type is defined once, as a YAML file, YAML text or a mapping, and
registered on a network with `n.composites.register`. Each instance added with
`n.add("<type>", ...)` is nothing but its member components, tagged with the
columns `composite`, `composite_type` and `composite_member`. The definition is
kept by the network, so copies and saved networks keep their composites.

`Composites` and `Composite` are what a user reads and calls. The stored state
and the rules of every change to it are in `pypsa._registry`; the functions
`patches` and `providers` give a build the math and the data of the types.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pypsa._registry import TAGS, Registry, jsonable, text
from pypsa.components.groups import _check_composites
from pypsa.components.types import all_components
from pypsa.components.types import get as component_type
from pypsa.network.transform import _build_suffixed_names
from pypsa.optimization.spec.layers import flatten_patch, read_override, spec
from pypsa.optimization.spec.render import PLACEHOLDERS, snake, unit_dims
from pypsa.optimization.spec.sources import of_scenario

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    import xarray as xr

    from pypsa import Network
    from pypsa.optimization.spec import Override
    from pypsa.optimization.spec.sources import SpecSources

#: The sections of a definition.
SECTIONS = {"name", "description", "parameters", "components", "math"}
#: The sections of the math of a definition.
MATH = {"variables", "expressions", "constraints"}
#: The parameter names a type cannot take: the arguments of `n.add`.
RESERVED = {"class_name", "name", "suffix", "overwrite", "return_names"}


def _dim(class_name: str) -> str:
    """Return the spec dimension over the components of a class: its class name in snake case, as `storage_unit`, the class name where no type has it."""
    known = class_name in _components()
    return snake(component_type(class_name).name) if known else class_name


def _tags(n: Network, ctype: str | None = None) -> pd.DataFrame:
    """Return every member of a composite, or of a composite type: its class, its name and its tags."""
    frames = [
        of_scenario(c.static, n)[TAGS].assign(class_name=c.name)
        for c in n.components
        if "composite_type" in c.static
    ]
    if not frames:
        return pd.DataFrame(columns=["name", *TAGS, "class_name"])
    tags = pd.concat(frames).rename_axis("name").reset_index()
    if ctype is None:
        return tags[tags.composite_type != ""]
    return tags[tags.composite_type == ctype]


def _timed(value: Any, snapshots: pd.Index) -> bool:
    """Return whether a value of `n.add` is a time series."""
    series = isinstance(value, pd.Series) and value.index.equals(snapshots)
    return isinstance(value, pd.DataFrame) or series


def _ref(value: Any) -> str:
    """Return the sigil `$` or `@` a template value starts with, or an empty string."""
    return value[:1] if isinstance(value, str) and value[:1] in ("$", "@") else ""


def _components() -> set[str]:
    """Return the names and list names of every component type, custom ones included."""
    return {*all_components, *(c.name for c in all_components.values())}


def _instances(n: Network, ctype: str | None = None) -> list[str]:
    """Return the names of the instances of a composite type, or of all types."""
    return list(_tags(n, ctype).composite.unique())


@dataclass(frozen=True)
class CompositeType:
    """The definition of a composite type.

    Parameters
    ----------
    name : str
        The type's name, as `battery`. It names its dimension in the spec and
        prefixes every key of its math.
    parameters : dict
        The parameters `add` takes, each with its default. A default of None
        makes the parameter required.
    components : dict
        The members per component class, each a template of attributes. A
        value `$<parameter>` takes the parameter, `$name` the name of the
        instance and `@<member>` the name of another member of the same
        instance. A member is named `<instance> <member>`, or `<instance>`
        where its template sets `name: $name`.
    math : dict
        The variables, expressions and constraints of the type, as a spec
        patch. A parameter `<name>_<parameter>` and a mapping
        `<name>[<member>]` per member, which maps each instance to that
        member, are declared for it.
    description : str
        What an instance is.

    """

    name: str
    parameters: dict[str, Any]
    components: dict[str, dict[str, dict[str, Any]]]
    math: dict[str, dict[str, Any]]
    description: str = ""

    @classmethod
    def read(cls, definition: Override) -> CompositeType:
        """Return the type a YAML file, YAML text or mapping defines.

        Raises
        ------
        ValueError
            The definition is malformed or clashes with the formulation.

        """
        d = read_override(definition)
        unknown = d.keys() - SECTIONS
        if unknown or "name" not in d:
            msg = f"A composite definition needs a `name` and may only have the sections {sorted(SECTIONS - {'name'})}. This one has {sorted(d)}."
            raise ValueError(msg)
        t = cls(
            name=d["name"],
            parameters=dict(d.get("parameters") or {}),
            components={k: dict(v) for k, v in (d.get("components") or {}).items()},
            math={k: dict(v) for k, v in (d.get("math") or {}).items()},
            description=d.get("description") or "",
        )
        t._check()
        return t

    @property
    def members(self) -> dict[str, str]:
        """Return the class of each member."""
        return {m: c for c, ms in self.components.items() for m in ms}

    @property
    def templates(self) -> dict[str, dict[str, Any]]:
        """Return the template of each member, its `name` left out."""
        return {
            m: {k: v for k, v in a.items() if k != "name"}
            for ms in self.components.values()
            for m, a in ms.items()
        }

    @property
    def named(self) -> list[str]:
        """Return the members that take the name of their instance."""
        return [
            m for ms in self.components.values() for m, a in ms.items() if "name" in a
        ]

    def labels(self, member: str, names: pd.Index) -> pd.Index:
        """Return the names of a member of the instances."""
        return names if member in self.named else names + f" {member}"

    @property
    def anchor(self) -> str:
        """Return the first member, which carries the parameters of the math."""
        return next(iter(self.members))

    @property
    def math_parameters(self) -> list[str]:
        """Return the parameters the math reads as `<name>_<parameter>`."""
        used = set(re.findall(rf"\b{self.name}_(\w+)\b", text(self.math)))
        own = {k.removeprefix(f"{self.name}_") for s in self.math.values() for k in s}
        return [p for p in self.parameters if p in used - own]

    @property
    def layout(self) -> dict[str, dict[str, Any]]:
        """Return the attributes of each member, the math parameters as `$<parameter>` columns of the anchor."""
        math = {self.column(p): f"${p}" for p in self.math_parameters}
        return {
            m: template | math if m == self.anchor else template
            for m, template in self.templates.items()
        }

    @property
    def homes(self) -> dict[str, tuple[str, str]]:
        """Return the member and the attribute that hold each parameter."""
        return {
            v[1:]: (m, a)
            for m, template in self.layout.items()
            for a, v in template.items()
            if _ref(v) == "$" and v != "$name"
        }

    def column(self, parameter: str) -> str:
        """Return the column of the anchor that holds a parameter of the math."""
        return f"{self.name}_{parameter}"

    def patch(self) -> dict[str, Any]:
        """Return the spec patch of the type: its declarations and its math."""
        t = self.name
        parameters = {}
        for p in self.math_parameters:
            dtype = {bool: "bool", str: "str"}.get(type(self.parameters[p]))
            parameters[self.column(p)] = {"dims": ["scenario", t]} | (
                {"dtype": dtype} if dtype else {}
            )
        declared = {
            "dimensions": {t: {"description": self.description or f"{t} composites"}},
            "mappings": {
                t: {
                    m: {"description": f"the {m} of each {t}", "dim": _dim(c)}
                    for m, c in self.members.items()
                }
            },
            "parameters": parameters,
        }
        return declared | self.math

    @property
    def entries(self) -> set[str]:
        """Return the names the type declares in the spec."""
        return {k.partition(".")[2] for k in flatten_patch(self.patch())}

    def _check(self) -> None:
        t = self.name
        base = spec()
        taken = _components() | {*base.dimensions, *PLACEHOLDERS}
        if not isinstance(t, str) or not t.isidentifier() or t in taken:
            msg = f"{t!r} is not a valid composite type name. Use a Python identifier that is not the name of a component, dimension or placeholder."
            raise ValueError(msg)
        if clash := [
            k for k in all_components if t.startswith(f"{k}_") or k.startswith(f"{t}_")
        ]:
            msg = f"The composite type name {t!r} and the component list names {clash} must not extend one another with '_'. Rename the type."
            raise ValueError(msg)
        unknown = [c for c in self.components if _dim(c) not in {"bus", *unit_dims()}]
        if unknown or not self.components:
            msg = f"The composite type {t} must list its members by component class, such as 'Link'. Unknown classes: {unknown}."
            raise ValueError(msg)
        if RESERVED & self.parameters.keys():
            msg = f"The composite type {t} cannot name a parameter {sorted(RESERVED & self.parameters.keys())}. Rename it."
            raise ValueError(msg)
        members = [m for ms in self.components.values() for m in ms]
        if len(set(members)) < len(members) or not all(
            m.isidentifier() for m in members
        ):
            msg = f"The members of {t} need unique names that are Python identifiers, not {members}."
            raise ValueError(msg)
        raw = [a for ms in self.components.values() for a in ms.values()]
        if bad := [a["name"] for a in raw if a.get("name", "$name") != "$name"]:
            msg = f"A member of {t} takes the name of its instance with `name: $name`, not {bad}."
            raise ValueError(msg)
        buses = [m for m in self.named if self.members[m] == "Bus"]
        if max(len(buses), len(self.named) - len(buses)) > 1:
            msg = f"The members {self.named} of {t} cannot all take the name of their instance. Only one bus and one other member can."
            raise ValueError(msg)
        refs = {
            v
            for template in self.templates.values()
            for v in template.values()
            if _ref(v)
        }
        known = {f"${p}" for p in ["name", *self.parameters]} | {
            f"@{m}" for m in members
        }
        if refs - known:
            msg = f"The composite type {t} refers to {sorted(refs - known)}, which it does not define. Add them to `parameters` or `components`."
            raise ValueError(msg)
        if not self.math.keys() <= MATH:
            msg = f"The math of {t} may only have the sections {sorted(MATH)}, not {sorted(self.math)}."
            raise ValueError(msg)
        existing = {k for section in MATH for k in getattr(base, section)}
        for key, entry in ((k, e) for s in self.math.values() for k, e in s.items()):
            if not key.startswith(f"{t}_") or key in existing or entry is None:
                msg = f"The math of {t} cannot add {key!r}. It may only add new entries named `{t}_<name>`. It cannot change or remove entries of the formulation."
                raise ValueError(msg)
        math = set(self.math_parameters)
        templated = {v[1:] for v in refs if v.startswith("$")}
        if math & templated:
            msg = f"A member of {t} sets the parameters {sorted(math & templated)}. Read them in the math from that member, as `at(links_efficiency, by={t}[charger])`, not as `{t}_<parameter>`."
            raise ValueError(msg)
        if unused := sorted(self.parameters.keys() - math - templated):
            msg = f"The composite type {t} does not use the parameters {unused}. Use or remove them."
            raise ValueError(msg)
        anchor = self.members[self.anchor]
        used = {*component_type(anchor).defaults.index, *TAGS}
        if clash := sorted({self.column(p) for p in math} & used):
            msg = f"The math parameters of {t} take the columns {clash} of the {anchor} components, which PyPSA uses; rename them."
            raise ValueError(msg)
        if untyped := [p for p in math if self.parameters[p] is None]:
            msg = f"The math of {t} reads the parameters {untyped}, so they need a default value. The default sets their data type."
            raise ValueError(msg)


class Composite:
    """A composite type registered on a network, with its instances.

    `n.composites["<type>"]` returns it. It reads only: add instances with
    `n.add("<type>", ...)` and remove them with `n.remove("<type>", ...)`.

    Examples
    --------
    >>> n = pypsa.Network()
    >>> n.add("Bus", "north")
    >>> n.composites.register(
    ...     {
    ...         "name": "battery",
    ...         "parameters": {"bus": None, "efficiency": 0.9},
    ...         "components": {
    ...             "Bus": {"dc": {}},
    ...             "Link": {
    ...                 "charger": {"bus0": "$bus", "bus1": "@dc"},
    ...                 "discharger": {
    ...                     "bus0": "@dc",
    ...                     "bus1": "$bus",
    ...                     "efficiency": "$efficiency",
    ...                 },
    ...             },
    ...         },
    ...     }
    ... )
    >>> n.add("battery", "bat", bus="north")
    >>> n.composites["battery"]
    Composite 'battery' with 1 instances
    >>> n.composites["battery"].members
             dc      charger      discharger
    battery
    bat  bat dc  bat charger  bat discharger
    >>> n.composites["battery"].static
               bus  efficiency
    battery
    bat      north         0.9

    """

    def __init__(self, n: Network, name: str) -> None:
        """Bind the type of this name to the network."""
        self._n = n
        self._name = name

    def __repr__(self) -> str:
        """Name the type and count its instances."""
        return f"Composite '{self.name}' with {len(_instances(self._n, self.name))} instances"

    @property
    def name(self) -> str:
        """Return the name of the type.

        Returns
        -------
        str
            The name of the type, as `n.add` takes it.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.composites.register({"name": "pair", "components": {"Generator": {"up": {}, "down": {}}}})
        >>> n.composites["pair"].name
        'pair'

        """
        return self._name

    @property
    def definition(self) -> dict[str, Any]:
        """Return the definition of the type as `n.composites.register` takes it.

        Returns
        -------
        dict
            A copy of the definition, with every section filled in.

        Raises
        ------
        KeyError
            The type is no longer registered.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.composites.register({"name": "pair", "components": {"Generator": {"up": {}, "down": {}}}})
        >>> n.composites["pair"].definition["components"]
        {'Generator': {'up': {}, 'down': {}}}

        """
        return copy.deepcopy(self._n.composites._entry(self.name))

    @cached_property
    def _type(self) -> CompositeType:
        """Return the type, read from the network and checked."""
        t = self._n.composites._stored_type(self.name)
        t._check()
        return t

    def _values(self, kwargs: dict[str, Any], names: pd.Index) -> dict[str, Any]:
        """Return the value of each parameter, refusing unknown, missing or time-series parameters and taken or empty names."""
        unknown = kwargs.keys() - self._type.parameters.keys()
        values = self._type.parameters | kwargs
        missing = [p for p, v in values.items() if v is None]
        if unknown or missing:
            msg = f"{self.name} takes the parameters {sorted(self._type.parameters)}; unknown {sorted(unknown)}, missing {missing}."
            raise ValueError(msg)
        snapshots = self._n.snapshots
        timed = [p for p in self._type.math_parameters if _timed(values[p], snapshots)]
        if timed:
            msg = f"The math parameters {timed} take one value per instance, not a time series."
            raise ValueError(msg)
        taken = names.intersection(_instances(self._n))
        bad = [*taken, *names[names.duplicated() | (names == "")]]
        if bad:
            msg = f"The {self.name} instance names {bad} are taken or empty. Instance names are unique across all composite types. Use unique, non-empty names."
            raise ValueError(msg)
        return values

    def _add(
        self,
        name: str | int | Sequence[int | str],
        suffix: str | Sequence[str] = "",
        **kwargs: Any,
    ) -> pd.Index:
        """Add each member of each instance, tagged with its instance, and return the instance names.

        Nothing is added if a parameter or a name is refused.
        """
        names = _build_suffixed_names(name, suffix)
        values = self._values(kwargs, names)
        values["name"] = names
        laid = {m: self._laid(m, values, names, suffix) for m in self._type.members}
        pairs = pd.Index(
            [
                (self._type.members[m] == "Bus", label)
                for m, (labels, _) in laid.items()
                for label in labels
            ],
            tupleize_cols=False,
        )
        if pairs.has_duplicates:
            msg = f"The {self.name} instance names {list(names)} give two members the names {[label for _, label in pairs[pairs.duplicated()]]}. Use other instance names."
            raise ValueError(msg)
        columns = {c: self._n.c[c].static.columns for c in self._type.components}
        added: list[tuple[str, pd.Index]] = []
        try:
            for member, (labels, attrs) in laid.items():
                class_name = self._type.members[member]
                self._n.add(
                    class_name,
                    labels,
                    **attrs,
                    composite=names,
                    composite_type=self.name,
                    composite_member=member,
                )
                added.append((class_name, labels))
        except Exception:
            for class_name, labels in added:
                self._n.remove(class_name, labels)
            for class_name, before in columns.items():
                static = self._n.c[class_name].static
                for column in static.columns.difference(before):
                    del static[column]
            raise
        return names

    def _remove(
        self, name: str | int | Sequence[int | str], suffix: str | Sequence[str] = ""
    ) -> None:
        """Remove every member of each instance, or nothing if one is unknown."""
        names = _build_suffixed_names(name, suffix)
        tags = self._tagged()
        if len(unknown := names.difference(tags.composite)):
            msg = f"There are no {self.name} instances {list(unknown)}."
            raise ValueError(msg)
        for class_name, rows in tags[tags.composite.isin(names)].groupby("class_name"):
            self._n.remove(class_name, rows.name)

    def _tagged(self) -> pd.DataFrame:
        """Return the tags of the members of this type's instances, refusing stray tags."""
        tags = _tags(self._n, self.name)
        members = self._n.composites._stored_type(self.name).members
        stray = tags.composite_member.map(members) != tags.class_name
        if stray.any():
            found = list(tags.class_name[stray] + " " + tags.name[stray])
            msg = f"The components {found} are tagged as members of a {self.name}, but a {self.name} has only the members {members}. Correct or clear their `composite_member` tags."
            raise ValueError(msg)
        return tags

    def _laid(
        self,
        member: str,
        values: dict[str, Any],
        names: pd.Index,
        suffix: str | Sequence[str],
    ) -> tuple[pd.Index, dict[str, Any]]:
        """Return the names and the attributes of a member of the instances."""
        class_name = self._type.members[member]
        labels = self._type.labels(member, names)
        if len(exist := labels.intersection(self._n.c[class_name].names)):
            msg = f"The {class_name} components {list(exist)} exist already. Remove them or use other instance names."
            raise ValueError(msg)

        def lay(value: Any) -> Any:
            if _ref(value) == "$":
                return self._per_instance(values[value[1:]], names, labels, suffix)
            if _ref(value) == "@":
                return self._type.labels(value[1:], names).to_numpy(dtype=object)
            return value

        return labels, {a: lay(v) for a, v in self._type.layout[member].items()}

    def _per_instance(
        self,
        value: Any,
        names: pd.Index,
        labels: pd.Index,
        suffix: str | Sequence[str],
    ) -> Any:
        """Return a value laid over the members, as `n.add` takes it.

        A Series over the snapshots is one time series for all instances.
        """
        frame = isinstance(value, pd.DataFrame)
        series = isinstance(value, pd.Series)
        if series and value.index.equals(self._n.snapshots):
            return pd.DataFrame(dict.fromkeys(labels, value))
        if not (frame or series):
            return value
        if isinstance(suffix, str):
            value = value.rename(
                lambda s: str(s).removesuffix(suffix) + suffix, axis=int(frame)
            )
        index = value.columns if frame else value.index
        if not names.isin(index).all():
            msg = f"A value per instance must cover every instance. It lacks {list(names.difference(index))}."
            raise ValueError(msg)
        if frame:
            return value[names].set_axis(labels, axis=1)
        return value.reindex(names).to_numpy()

    @property
    def members(self) -> pd.DataFrame:
        """Return the component name of each member of each instance.

        Returns
        -------
        pandas.DataFrame
            One row per instance and one column per member.

        Raises
        ------
        ValueError
            An instance lacks a member, or a component carries a member the
            type does not have.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.add("Bus", "north")
        >>> pair = {"name": "pair", "parameters": {"bus": None}, "components": {"Generator": {"up": {"bus": "$bus"}, "down": {"bus": "$bus"}}}}
        >>> n.composites.register(pair)
        >>> n.add("pair", "a", bus="north")
        >>> n.composites["pair"].members
                up    down
        pair
        a     a up  a down

        """
        tags = self._tagged()
        members = (
            tags.pivot(index="composite", columns="composite_member", values="name")
            .reindex(index=tags.composite.unique(), columns=list(self._type.members))
            .rename_axis(index=self.name, columns=None)
        )
        incomplete = members.isna().any(axis=1)
        if incomplete.any():
            msg = f"The {self.name} instances {list(members.index[incomplete])} lack members; remove or add them in full."
            raise ValueError(msg)
        members.index = members.index.astype(object)
        return members.astype(object)

    @property
    def static(self) -> pd.DataFrame:
        """Return the parameters of each instance, read from the static attributes of its members.

        A parameter given as a time series shows its static value, as
        `n.c.<component>.static` does. The series is in the `dynamic` data of
        the member.

        Returns
        -------
        pandas.DataFrame
            One row per instance and one column per parameter.

        Raises
        ------
        ValueError
            An instance lacks a member, or a component carries a member the
            type does not have.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.add("Bus", "north")
        >>> pair = {"name": "pair", "parameters": {"bus": None}, "components": {"Generator": {"up": {"bus": "$bus"}, "down": {"bus": "$bus"}}}}
        >>> n.composites.register(pair)
        >>> n.add("pair", "a", bus="north")
        >>> n.composites["pair"].static
                bus
        pair
        a     north

        """
        members = self.members
        if members.empty:
            return pd.DataFrame(
                index=members.index, columns=list(self._type.parameters)
            )
        read = {}
        for p, (member, attr) in self._type.homes.items():
            static = of_scenario(self._n.c[self._type.members[member]].static, self._n)
            read[p] = static[attr].reindex(members[member]).to_numpy()
        return pd.DataFrame(read, index=members.index)[list(self._type.parameters)]

    def _providers(self) -> dict[str, Callable[[SpecSources, str], Any]]:
        """Return the data of the type's dimension, mappings and parameters for a build."""
        t = self.name
        providers: dict[str, Callable[[SpecSources, str], Any]] = {
            t: lambda s, name: self._built(s).index,
        }
        for m in self._type.members:
            providers[f"{t}.{m}"] = self._member
        for p in self._type.math_parameters:
            providers[self._type.column(p)] = self._parameter
        return providers

    def _member(self, s: SpecSources, name: str) -> pd.DataFrame:
        """Return the member the mapping `name` maps each instance in the build to."""
        return self._built(s)[[name.partition(".")[2]]].reset_index()

    def _built(self, s: SpecSources) -> pd.DataFrame:
        """Return the members of the instances in the build, refusing an instance built in part."""

        def built() -> pd.DataFrame:
            members = self.members
            inside = pd.DataFrame(
                {
                    m: members[m].isin(s.coords(_dim(c)))
                    for m, c in self._type.members.items()
                    if c != "Bus"
                },
                index=members.index,
            )
            partly = inside.any(axis=1) & ~inside.all(axis=1)
            if partly.any():
                msg = f"The {self.name} instances {list(members.index[partly])} have only some members active. Activate or deactivate all members of an instance."
                raise ValueError(msg)
            return members[inside.all(axis=1)]

        return s.memo(f"{self.name} members", built)

    def _parameter(self, s: SpecSources, name: str) -> xr.DataArray:
        """Return the math parameter `name`, the anchor column of that name, over the scenarios and the instances in the build."""
        anchors = self._built(s)[self._type.anchor]
        static = self._n.c[self._type.members[self._type.anchor]].static
        values = [
            of_scenario(static, self._n, scenario)[name].reindex(anchors).to_numpy()
            for scenario in s.scenarios
        ]
        return s.array(np.array(values, dtype=s.dtype(name)), ("scenario", self.name))


class Composites(Registry[Composite]):
    """The composite types registered on a network.

    `n.composites` reads as a mapping of each type name to its
    [Composite][pypsa.composites.Composite], in the order the types were
    registered. Change it with `register`, `unregister` and `clear`.

    Examples
    --------
    >>> n = pypsa.Network()
    >>> n.add("Bus", "north")
    >>> pair = {
    ...     "name": "pair",
    ...     "parameters": {"bus": None},
    ...     "components": {"Generator": {"up": {"bus": "$bus"}, "down": {"bus": "$bus"}}},
    ... }
    >>> n.composites.register(pair)
    >>> n.composites
    Composites ['pair']
    >>> n.add("pair", ["a", "b"], bus="north")
    >>> n.composites["pair"]
    Composite 'pair' with 2 instances
    >>> n.remove("pair", ["a", "b"])
    >>> n.composites.unregister("pair")
    >>> len(n.composites)
    0

    """

    kind = "composites"
    noun = "composite type"
    _math = "math"

    def __getitem__(self, name: str) -> Composite:
        """Return a registered composite type with its instances.

        Parameters
        ----------
        name : str
            The name of the type.

        Returns
        -------
        Composite
            The type, bound to the network.

        Raises
        ------
        KeyError
            No type of this name is registered.
        ValueError
            A component type of this name exists.

        """
        self._entry(name)
        if name in _components():
            msg = f"{name!r} names both a composite type and a component type, so `n.add` and `n.remove` cannot tell them apart. Rename the component type, or unregister the composite type with `n.composites.unregister({name!r})`."
            raise ValueError(msg)
        return Composite(self._n, name)

    def _stored_type(self, name: str) -> CompositeType:
        """Return the stored type of `name`, unchecked, so its instances remove where it no longer fits."""
        stored = copy.deepcopy(self._entry(name))
        if stored.keys() != SECTIONS:
            msg = f"The saved composite type {name!r} must have the sections {sorted(SECTIONS)}, not {sorted(stored)}. Fix or delete it in the saved file."
            raise ValueError(msg)
        return CompositeType(**stored)

    def _check_merge(self, other: Composites, classes: Collection[str]) -> None:
        """Raise if an instance name of the merged classes of the other network is taken."""
        tags = _tags(other._n)
        merged = tags.composite[tags.class_name.isin(classes)]
        if shared := sorted({*_instances(self._n)}.intersection(merged)):
            msg = f"Both networks have composite instances named {shared}, cannot merge networks. Instance names are unique across all composite types."
            raise ValueError(msg)

    def _writes(self, name: str) -> tuple[set[str], set[str]]:
        touched = set(flatten_patch(self._stored_type(name).patch()))
        return touched, touched

    def _check_droppable(self, names: Collection[str]) -> None:
        for name in names:
            if found := _instances(self._n, name):
                msg = f"The {name} instances {found} exist; remove them first with `n.remove({name!r}, ...)`."
                raise ValueError(msg)

    def register(self, definition: Override, overwrite: bool = False) -> None:
        """Register a composite type.

        PyPSA checks the definition against the formulation, the other
        composite types and the stored overrides of the network. If PyPSA
        refuses it, the network stays unchanged.

        Parameters
        ----------
        definition : str | Path | dict
            The definition of the type: a YAML file, YAML text or a mapping.
            Its `name` names the type.
        overwrite : bool, default False
            Whether to replace a registered type of this name. The new type
            takes its place in the order. Instances of the type may stay
            where the new type keeps the members and the parameters.

        Raises
        ------
        ValueError
            The definition is malformed; a type of this name is registered and
            `overwrite` is False; the type declares a name another type
            declares; its name is that of a user group or extends it with
            `_`, or the reverse; or instances exist that the new type does
            not fit.
        mathspec.errors.LanguageError
            The math does not fit the formulation, as when it reads an entry
            that does not exist, or a stored override does not fit with the
            type.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> pair = {"name": "pair", "components": {"Generator": {"up": {}, "down": {}}}}
        >>> n.composites.register(pair)
        >>> n.composites.register(pair | {"description": "two generators"}, overwrite=True)
        >>> n.composites["pair"].definition["description"]
        'two generators'

        """
        t = CompositeType.read(definition)
        content = jsonable(asdict(t), f"The composite type {t.name!r}")
        self._check_free(t.name, overwrite)
        _check_composites(self._n.groups._user_names, [t.name])
        others = {k: self._stored_type(k) for k in self}
        old = others.pop(t.name, None)
        taken = {k for other in others.values() for k in other.entries}
        if clash := sorted(t.entries & taken):
            msg = f"The composite type {t.name!r} declares {clash}, which another registered type declares already. Rename them."
            raise ValueError(msg)
        fits = old is None or (old.members, old.homes) == (t.members, t.homes)
        if not fits and (found := _instances(self._n, t.name)):
            msg = f"The {t.name} instances {found} exist, and the new type has other members or parameters. Remove them first with `n.remove({t.name!r}, ...)`."
            raise ValueError(msg)
        self._store(t.name, content)


def patches(n: Network) -> dict[str, dict[str, Any]]:
    """Return the spec patch of each registered type, by name in the order a build lays them."""
    return {k: c._type.patch() for k, c in n.composites.items()}


def providers(n: Network) -> dict[str, Callable[[SpecSources, str], Any]]:
    """Return the data of every registered type for a build.

    Raises
    ------
    ValueError
        Components are tagged with a type that is not registered.

    """
    unknown = set(_tags(n).composite_type) - set(n.composites)
    if unknown:
        msg = f"Components are tagged with the composite types {sorted(unknown)}, which are not registered; register them with `n.composites.register`."
        raise ValueError(msg)
    return {k: f for c in n.composites.values() for k, f in c._providers().items()}
