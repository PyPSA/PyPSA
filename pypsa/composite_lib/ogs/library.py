# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""`OGSchemas`: the library of composites for Open Grid Schemas."""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from pypsa.composite_lib.ogs import hooks
from pypsa.composite_lib.ogs.data import OGSData
from pypsa.composite_lib.ogs.entries import (
    HERE,
    load_entries,
    load_ignored,
    load_tables,
)
from pypsa.composite_lib.ogs.reader import Reader, open_file
from pypsa.composite_lib.ogs.translate import Translation
from pypsa.composite_lib.ogs.units import Units

if TYPE_CHECKING:
    from pypsa import Network

#: The releases the library reads, by compatibility line.
SUPPORTED = {"0.5": "0.5.0"}
#: The base URI the vendored schema sources are registered under.
BASE = "https://ogs.invalid/"
#: The JSON Schema dialect of OGS.
DRAFT = None  # set on first use: referencing.jsonschema.DRAFT202012
#: `ext` keys every entry may meet and skips: OGS requires a declared ignore list.
EXT_IGNORE = ("psse_name",)
#: Named sets of `ext` keys to skip, for `OGSchemas(ext_ignore=...)`: the PSS/E pass-through
#: keys PowerSystems.jl leaves in `ext`, none of which a linear model reads.
EXT_PRESETS = {
    "psse": (
        "ADJM",
        "ANSTAR",
        "CM",
        "COD1",
        "COD2",
        "COD3",
        "CONT1",
        "CONT2",
        "CONT3",
        "CW",
        "CZ",
        "GTAP",
        "IREG",
        "J",
        "LEN",
        "MAG1",
        "MAG2",
        "NOMV1",
        "NOMV2",
        "NOMV3",
        "NTP1",
        "NTP2",
        "NTP3",
        "R1-2",
        "R2-3",
        "R3-1",
        "RATA1",
        "RATA2",
        "RATA3",
        "RATB1",
        "RATB2",
        "RATB3",
        "RATC1",
        "RATC2",
        "RATC3",
        "RMA1",
        "RMA2",
        "RMA3",
        "RMI1",
        "RMI2",
        "RMI3",
        "RMIDNT",
        "RMPCT",
        "SBASE1-2",
        "VMA1",
        "VMA2",
        "VMA3",
        "VMI1",
        "VMI2",
        "VMI3",
        "VMSTAR",
        "WINDV1",
        "WINDV2",
        "WINDV3",
        "WMOD",
        "WPF",
        "X1-2",
        "X2-3",
        "X3-1",
        "from_multisection",
        "multisection_psse_entry",
        "r",
        "rt",
        "x",
        "xt",
    ),
}


def snake(title: str) -> str:
    """Return an OGS title in snake case, as `TwoTerminalGenericHVDCLine` -> `two_terminal_generic_hvdc_line`."""
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])|(?<=[a-z0-9])(?=[A-Z])", "_", title)
    return s.lower()


class OGSchemas:
    """A library of composites, groups and overrides for Open Grid Schemas.

    Parameters
    ----------
    version : str, optional
        The compatibility line or release to read, as `"0.5"`. Defaults to the
        latest supported. Every document opened is checked against it with the
        rule of the schema's `docs/VERSIONING.md`.
    ext_ignore : str or iterable of str, optional
        `ext` keys to skip, in addition to those the library skips, or the
        name of a preset in `EXT_PRESETS`, as `"psse"`.

    Examples
    --------
    >>> lib = OGSchemas()
    >>> lib.name("TwoTerminalGenericHVDCLine")
    'two_terminal_generic_hvdc_line'

    """

    def __init__(
        self, version: str | None = None, ext_ignore: str | tuple[str, ...] = ()
    ) -> None:
        """Load the annotation table of the release and the entries."""
        line = version or max(SUPPORTED, key=lambda v: tuple(map(int, v.split("."))))
        line = ".".join(line.split(".")[:2]) if line.count(".") == 2 else line
        if line not in SUPPORTED:
            msg = f"OGS {version} is not supported; the library reads the lines {sorted(SUPPORTED)}."
            raise ValueError(msg)
        self.version = SUPPORTED[line]
        if version and version.count(".") == 2 and version != self.version:
            msg = f"OGS {version} is not supported; the line {line} is read at {self.version}."
            raise ValueError(msg)
        table = json.loads((HERE / "schemas" / f"{self.version}.json").read_text())
        self.source_commit = table.get("source_commit")
        self.annotations: dict[str, dict] = table["types"]
        self.units = Units(table)
        self.default_units = table["default_units"]
        self.entries = load_entries()
        self.ignored = load_ignored()
        self.tables = load_tables()
        self.hooks = hooks.HOOKS
        if isinstance(ext_ignore, str):
            ext_ignore = EXT_PRESETS[ext_ignore]
        self.ext_ignore = {*EXT_IGNORE, *ext_ignore}
        self._validators: dict[str, Any] = {}
        self._registry: Any = None
        for t, e in self.entries.items():
            if e.standin:
                self.annotations[t] = e.standin
            elif t not in self.annotations:
                msg = (
                    f"The library has an entry for {t}, which OGS {self.version} lacks."
                )
                raise ValueError(msg)
            if e.hook and e.hook not in self.hooks:
                msg = (
                    f"The entry of {t} names the hook {e.hook!r}, which hooks.py lacks."
                )
                raise ValueError(msg)

    def __repr__(self) -> str:
        """Name the release and count the entries."""
        return f"OGSchemas {self.version}: {len(self.entries)} entries, {len(self.ignored)} ignored types"

    # -- the library --------------------------------------------------------------

    def name(self, t: str) -> str:
        """Return the PyPSA name of an OGS type: its title in snake case.

        Composite types and groups are lower case in PyPSA and components are
        CamelCase, so a snake-case title never meets a component class
        (`Line` -> `line`). `register` still checks it.
        """
        return snake(t)

    def __getitem__(self, t: str) -> dict[str, Any]:
        """Return the composite definition of a type, as `n.composites.register` takes it."""
        e = self.entries.get(t)
        if e is None or e.target != "composite":
            target = e.target if e else "no entry"
            msg = f"{t} is no composite type of the library ({target})."
            raise KeyError(msg)
        return {"name": self.name(t), **copy.deepcopy(e.composite or {})}

    def category(self, t: str) -> str:
        """Return the folder of a type's schema, as `Operations/Branch`."""
        return self.annotations[t]["category"]

    def fields(self, t: str) -> list[str]:
        """Return the schema fields of a type."""
        return list(self.annotations.get(t, {}).get("fields", {}))

    # -- opening ------------------------------------------------------------------

    def open(self, source: str | Path | Reader, validate: bool = True) -> OGSData:
        """Open a SystemDocument, a PortfolioDocument with its base system, or a reader.

        The schema version of each document is checked once, before anything
        else reads it.
        """
        reader = (
            open_file(source, self.version)
            if isinstance(source, (str, Path))
            else source
        )
        return OGSData(self, reader, validate=validate)

    def validator(self, t: str) -> Any:
        """Return the JSON Schema validator of a type, built from the vendored schema sources."""
        if t in self._validators:
            return self._validators[t]
        import gzip  # noqa: PLC0415

        from jsonschema import Draft202012Validator  # noqa: PLC0415
        from referencing import Registry, Resource  # noqa: PLC0415

        if self._registry is None:
            from referencing.jsonschema import DRAFT202012  # noqa: PLC0415

            global DRAFT  # noqa: PLW0603
            DRAFT = DRAFT202012
            path = HERE / "schemas" / f"{self.version}.sources.json.gz"
            self._sources = json.loads(gzip.decompress(path.read_bytes()))
            self._registry = Registry().with_resources(
                (f"{BASE}{p}", Resource.from_contents(s, default_specification=DRAFT))
                for p, s in self._sources.items()
            )
        rel = next((p for p, s in self._sources.items() if s.get("title") == t), None)
        if rel is None:
            self._validators[t] = None
            return None
        slow = Draft202012Validator({"$ref": f"{BASE}{rel}"}, registry=self._registry)
        try:  # compiled, about 20 times faster; jsonschema still words the error
            import fastjsonschema  # noqa: PLC0415

            fast = fastjsonschema.compile(
                {"$ref": f"{BASE}{rel}"},
                handlers={"https": lambda u: self._sources[u.removeprefix(BASE)]},
            )

            def first_error(row: dict) -> Any:
                try:
                    fast(row)
                except fastjsonschema.JsonSchemaException:
                    return next(slow.iter_errors(row), None)
                return None
        except ImportError:  # pragma: no cover

            def first_error(row: dict) -> Any:
                return next(slow.iter_errors(row), None)

        self._validators[t] = first_error
        return first_error

    def validate(self, data: OGSData) -> None:
        """Validate every component against its JSON Schema of the release.

        Stand-in types, which OGS lacks, are checked for their required
        fields only. (The pydantic models of power-openapi-models 0.5.0 lag
        the schemas: they still name `active_power` what the schemas call
        `active_power_setpoint`, so the library validates against the schemas.)
        """
        errors = []
        for t, rows in data.rows.items():
            if self.entries[t].standin:
                req = self.annotations[t]["required"]
                errors += [
                    f"{t} {r.get('id')}: lacks {sorted(set(req) - r.keys())}"
                    for r in rows
                    if not set(req) <= r.keys()
                ]
                continue
            v = self.validator(t)
            for r in rows:
                e = v(r)
                if e is not None:
                    where = "/".join(map(str, e.absolute_path)) or "(row)"
                    errors.append(f"{t} {r.get('id')}: {where}: {e.message[:200]}")
        attrs = {a["id"]: a for a in data.reader.attributes()}
        typed = {
            (a["attribute_id"], a["attribute_type"])
            for a in data.reader.associations("supplemental_attribute_associations")
        }
        extra = [(t, attrs[i]) for i, t in typed if i in attrs]
        extra += [
            (a.get("time_series_type", "SingleTimeSeries"), a)
            for a in data.reader.associations("time_series_associations")
        ]
        for t, r in extra:
            v = self.validator(t)
            r = {
                k: x for k, x in r.items() if not k.startswith("_")
            }  # reader bookkeeping
            if v is not None and (e := v(r)) is not None:
                errors.append(
                    f"{t} {r.get('id', r.get('association_id'))}: {e.message[:200]}"
                )
        if errors:
            msg = f"{len(errors)} components fail validation:\n  " + "\n  ".join(
                errors[:10]
            )
            raise ValueError(msg)

    # -- adding to a network ----------------------------------------------------------

    def _columns(self, data: OGSData, t: str) -> tuple[pd.Index, dict[str, list]]:
        e = self.entries[t]
        rows = data.rows[t]
        tr = Translation(
            data,
            dataclasses.replace(e, map=(e.group or {}).get("columns", {}), hook=None),
            rows,
        )
        tr.run()
        data._cache[t] = tr  # noqa: SLF001
        return pd.Index([data.names[r["id"]] for r in rows], dtype=object), tr.out

    def add_components(self, n: Network, data: OGSData) -> None:
        """Add the instances of the component types, as buses, each as one plain component.

        Call it before the composite types are added, as `build` does.
        """
        for t in data.component_types:
            kwargs = data.get(t)
            names = kwargs.pop("name")
            if names.empty:
                continue
            cls, template = self.entries[t].template
            attrs = {
                a: kwargs[v[1:]] if isinstance(v, str) and v.startswith("$") else v
                for a, v in template.items()
            }
            n.add(cls, names, **attrs)

    def add_groups(self, n: Network, data: OGSData) -> None:
        """Add regions and requirements as groups, and each requirement's members.

        A requirement applies to the members `requirements_associations` names.
        A region as member puts the requirement on everything in the region,
        through the group chain component -> bus -> region -> requirement.
        """
        groups: dict[str, dict[str, dict[str, str]]] = {}
        components: dict[tuple[str, str], dict[str, str]] = {}
        for a in data.reader.associations("requirements_associations"):
            rt, req = data.by_id[a["requirement_id"]]
            et, ent = data.by_id[a["entity_id"]]
            column, target, name = (
                self.name(rt),
                self.entries[et],
                data.names[ent["id"]],
            )
            if target.target == "group":
                cells = groups.setdefault(self.name(et), {}).setdefault(column, {})
            elif target.target in ("composite", "component") and target.named_class:
                cells = components.setdefault((target.named_class, column), {})
            else:
                msg = f"The requirement {req['name']!r} applies to {et} {ent['name']!r}, which is no region or component."
                raise ValueError(msg)
            if cells.get(name, req["name"]) != req["name"]:
                msg = f"{et} {ent['name']!r} is in two {rt}; this prototype allows one per member."
                raise ValueError(msg)
            cells[name] = req["name"]
        for t in data.override_types + data.group_types:
            names, cols = self._columns(data, t)
            for column, cells in groups.get(self.name(t), {}).items():
                cols[column] = [cells.get(x, "") for x in names]
            n.groups.add(self.name(t), names, **cols)
        for (cls, column), cells in components.items():
            static = n.c[cls].static
            static[column] = (
                pd.Series(cells).reindex(static.index).fillna("").astype(object)
            )

    def add_overrides(self, n: Network, data: OGSData) -> None:
        """Store the override of each requirement type present, so a saved network keeps it."""
        if "ogs_co2_rate" in n.c.generators.static:
            col = n.c.generators.static["ogs_co2_rate"]
            n.c.generators.static["ogs_co2_rate"] = col.astype(float).fillna(0.0)
        for t in data.override_types:
            if data.rows[t]:
                n.optimize.overrides.register(
                    copy.deepcopy(self.entries[t].override or {}),
                    name=f"ogs_{self.name(t)}",
                )

    def complete(self, n: Network, data: OGSData) -> None:
        """Add what is not a composite: weightings, carriers, regions and requirements as groups, their overrides.

        Call it once the composite types are added, as `build` does.
        """
        n.snapshot_weightings.loc[:, :] = data.weightings
        carriers = {
            x
            for c in n.components
            if not c.static.empty and "carrier" in c.static
            for x in c.static["carrier"].unique()
            if x
        }
        if missing := sorted(carriers - set(n.c.carriers.static.index)):
            n.add("Carrier", missing)
        self.add_groups(n, data)
        self.add_overrides(n, data)

    def build(
        self,
        source: str | Path | Reader | OGSData,
        validate: bool = True,
        network: Network | None = None,
    ) -> Network:
        """Return a network with everything a document holds, timing each step in `data.timings`."""
        import pypsa  # noqa: PLC0415

        data = source if isinstance(source, OGSData) else self.open(source, validate)
        n = network if network is not None else pypsa.Network()
        n.set_snapshots(data.snapshots)
        t = data.timings
        t0 = time.perf_counter()
        self.add_components(n, data)
        t["n.add components"] = time.perf_counter() - t0
        for ct in data.composite_types:
            t0 = time.perf_counter()
            n.composites.register(self[ct])
            t["register"] = t.get("register", 0.0) + time.perf_counter() - t0
            kwargs = data.get(ct)
            if kwargs["name"].empty:  # every instance absorbed by a technology
                continue
            t0 = time.perf_counter()
            n.add(self.name(ct), **kwargs)
            t[f"n.add {ct}"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.complete(n, data)
        t["groups and overrides"] = time.perf_counter() - t0
        n.ogs_data = data  # type: ignore[attr-defined]
        return n


__all__ = ["OGSchemas"]
