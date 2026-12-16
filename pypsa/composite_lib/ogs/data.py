# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The data object of one opened OGS document.

`OGSData` reads through a `Reader` and resolves what crosses types: ids, the
PyPSA name of each component, existing devices absorbed by technologies,
supplemental attributes, time series and `ext`. `get(t)` returns the
arguments of `n.add` for the instances of one type.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from functools import cached_property
from graphlib import TopologicalSorter
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pypsa.composite_lib.ogs import refs
from pypsa.composite_lib.ogs.translate import Translation, frame
from pypsa.network.names import EXEMPT_TYPES

if TYPE_CHECKING:
    from pypsa.composite_lib.ogs.entries import Entry
    from pypsa.composite_lib.ogs.library import OGSchemas
    from pypsa.composite_lib.ogs.reader import Reader

#: The order composite types are added in, by the category of their schema.
CATEGORY_ORDER = [
    "Core/Topology",
    "Operations/StaticInjection",
    "Operations/Branch",
    "Investments/Technologies",
    "StandIn",
]


class OGSData:
    """An OGS document opened through a library."""

    def __init__(self, lib: OGSchemas, reader: Reader, validate: bool = True) -> None:
        """Check the types, validate, index ids and attributes, absorb existing devices and name everything."""
        self.lib = lib
        self.reader = reader
        self.units = lib.units
        self.timings: dict[str, float] = dict(reader.timings)
        self.used: defaultdict[str, set[str]] = defaultdict(set)
        self.skipped: dict[str, list[tuple[int, str]]] = defaultdict(list)
        self._cache: dict[str, Translation] = {}
        present = reader.types()
        unknown = [t for t in present if t not in lib.entries and t not in lib.ignored]
        if unknown:
            not_ogs = [t for t in unknown if t not in lib.annotations]
            msg = (
                f"The document holds the types {unknown}, which the library neither "
                f"translates nor ignores on purpose. Of these, {not_ogs} are not OGS "
                f"{lib.version} types at all. Add entries or list them in ignore.yaml."
            )
            raise ValueError(msg)
        self.ignored_types = [t for t in present if t in lib.ignored]
        self.rows = {t: reader.rows(t) for t in present if t in lib.entries}
        t0 = time.perf_counter()
        if validate:
            lib.validate(self)
        self.timings["validate"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        self._index()
        self.timings["index"] = time.perf_counter() - t0

    # -- indexing -----------------------------------------------------------

    def _index(self) -> None:
        self.by_id: dict[int, tuple[str, dict]] = {}
        for t, rows in self.rows.items():
            for r in rows:
                if r["id"] in self.by_id:
                    msg = f"The id {r['id']} is used by {self.by_id[r['id']][0]} and {t}; ids must be unique across the documents."
                    raise ValueError(msg)
                self.by_id[r["id"]] = (t, r)
        self.attrs = {a["id"]: a for a in self.reader.attributes()}
        self.attr_links: defaultdict[int, list[tuple[str, dict]]] = defaultdict(list)
        for a in self.reader.associations("supplemental_attribute_associations"):
            self.attr_links[a["component_id"]].append(
                (a["attribute_type"], self.attrs[a["attribute_id"]])
            )
        self._series: dict[tuple[int, str], dict] = {}
        for a in self.reader.associations("time_series_associations"):
            if a.get("time_series_type", "SingleTimeSeries") != "SingleTimeSeries":
                msg = f"Only SingleTimeSeries are read; {a.get('name')!r} is a {a['time_series_type']}."
                raise ValueError(msg)
            self._series[a["owner_id"], a.get("component_field") or a["name"]] = a
        self._ext = self.reader.ext()
        known = self.by_id.keys() | {
            r["id"] for t in self.ignored_types for r in self.reader.rows(t)
        }
        stray = [
            k
            for k in self._ext
            if not (k.lstrip("-").isdigit() and int(k) in known)
            and k not in self.lib.ext_ignore
        ]
        if stray:
            msg = f"The `ext` keys {stray} name no component and are not on the ignore list."
            raise ValueError(msg)
        for (
            t,
            rows,
        ) in (
            self.rows.items()
        ):  # absorbed types are never translated: check their ext here
            if self.lib.entries[t].target == "absorbed":
                for r in rows:
                    self.ext_of(r, self.lib.entries[t])
        self._absorb()
        self._name()

    def _absorb(self) -> None:
        """Link technologies to the devices `ExistingDevices` names; those devices join their technology."""
        self.existing: defaultdict[int, list[tuple[str, dict]]] = defaultdict(list)
        self.absorbed: dict[int, int] = {}
        by_name = {
            (t, r["name"]): r
            for t, rows in self.rows.items()
            for r in rows
            if "name" in r
        }
        for tech_id, links in self.attr_links.items():
            for attribute_type, attr in links:
                if attribute_type != "ExistingDevices":
                    continue
                tt, tech = self.by_id[tech_id]
                dtype: str = tech.get("power_systems_type") or ""
                self.used[tt].add("power_systems_type")
                for name in attr.get("existing_devices", []):
                    device = by_name.get((dtype, name))
                    if device is None:
                        msg = f"ExistingDevices {attr['id']} of {tt} {tech['name']!r} names the {dtype} {name!r}, which the documents lack."
                        raise ValueError(msg)
                    self.existing[tech_id].append((dtype, device))
                    self.absorbed[device["id"]] = tech_id
                    self.skipped[dtype].append(
                        (device["id"], f"absorbed by its {tt} via ExistingDevices")
                    )

    def _name(self) -> None:
        """Name each component and instance; a taken name gets `-<OGS type>`, as PyPSA deduplicates.

        A name is taken in the PyPSA namespace of the member named like the
        instance, and for a composite also among all composite instances.
        """
        self.names: dict[int, str] = {}
        taken: defaultdict[str, set[str]] = defaultdict(set)
        for t in self.component_types + self.composite_types:
            cls = self.lib.entries[t].named_class
            spaces = [cls if cls in EXEMPT_TYPES else "entity"]
            if self.lib.entries[t].target == "composite":
                spaces.append("composite")
            self.used[t].add("name")
            for r in self.rows[t]:
                if r["id"] in self.absorbed:
                    continue
                name, k = str(r["name"]), 1
                while any(name in taken[s] for s in spaces):
                    k += 1
                    name = f"{r['name']}-{t}" + (f"-{k - 1}" if k > 2 else "")
                for s in spaces:
                    taken[s].add(name)
                self.names[r["id"]] = name
        for t in self.group_types + self.override_types:
            self.used[t].add("name")
            for r in self.rows[t]:
                self.names[r["id"]] = str(r["name"])
        for device, tech in self.absorbed.items():
            self.names[device] = self.names[tech]

    # -- what the document holds ----------------------------------------------

    @property
    def types(self) -> list[str]:
        """Return the types the library translates, in document order."""
        return list(self.rows)

    def _of(self, target: str) -> list[str]:
        return [t for t in self.rows if self.lib.entries[t].target == target]

    @property
    def component_types(self) -> list[str]:
        """Return the types added as plain components, as buses; add them before the composites."""
        return self._of("component")

    @cached_property
    def composite_types(self) -> list[str]:
        """Return the types added as composites, each after the types it refers to."""
        types = self._of("composite")
        graph = {t: self._deps(t) & set(types) for t in types}
        order = {
            t: (CATEGORY_ORDER.index(self.lib.category(t)), i)
            for i, t in enumerate(types)
        }
        ts = TopologicalSorter(graph)
        ts.prepare()
        out = []
        while ts.is_active():
            ready = sorted(ts.get_ready(), key=order.__getitem__)
            out += ready
            ts.done(*ready)
        return out

    def _deps(self, t: str, seen: frozenset = frozenset()) -> set[str]:
        deps = set()
        for f in self.lib.fields(t):
            for target in refs.target_types(t, f) or ():
                if (
                    target in self.lib.entries
                    and self.lib.entries[target].target == "absorbed"
                ):
                    if target not in seen:
                        deps |= self._deps(target, seen | {t})
                else:
                    deps.add(target)
        for dtype in {d for ds in self.existing.values() for d, _ in ds}:
            if self.lib.entries[t].inherit:
                deps.add(dtype)
        deps.discard(t)
        return deps

    @property
    def group_types(self) -> list[str]:
        """Return the types added as groups."""
        return self._of("group")

    @property
    def override_types(self) -> list[str]:
        """Return the types added as a group and a stored override."""
        return self._of("override")

    @cached_property
    def snapshots(self) -> pd.DatetimeIndex:
        """Return the grid of the time series; one snapshot `now` without any."""
        grids = {
            (a["initial_timestamp"], a["resolution"], a["length"])
            for a in self._series.values()
        }
        if not grids:
            return pd.Index(["now"], name="snapshot")
        if len(grids) > 1:
            msg = f"The time series lie on {len(grids)} grids; this prototype reads one grid only."
            raise ValueError(msg)
        start, resolution, length = grids.pop()
        start = pd.Timestamp(start)
        if start.tz is not None:
            start = start.tz_convert("UTC").tz_localize(None)
        return pd.date_range(
            start, periods=length, freq=pd.Timedelta(resolution), name="snapshot"
        )

    @cached_property
    def weightings(self) -> float:
        """Return the hours one snapshot stands for: the resolution of the series grid."""
        grids = {a["resolution"] for a in self._series.values()}
        return pd.Timedelta(grids.pop()) / pd.Timedelta("1h") if grids else 1.0

    # -- lookups for the translators --------------------------------------------

    def target(self, t: str, row: dict, field: str) -> tuple[str, dict]:
        """Return the type and row a reference field points to."""
        rid = row.get(field)
        allowed = refs.target_types(t, field) or ()
        if isinstance(rid, list):
            rid = rid[0] if rid else None
        if rid not in self.by_id:
            msg = f"{t} {row.get('id')} refers with `{field}` to the id {rid}, which no component of the documents has."
            raise ValueError(msg)
        tt, target = self.by_id[rid]
        if tt not in allowed:
            msg = f"{t} {row.get('id')} refers with `{field}` to a {tt}; it may refer to {list(allowed)}."
            raise ValueError(msg)
        return tt, target

    def name_of(self, rid: int, t: str, field: str) -> str:
        """Return the PyPSA name of the component an id refers to."""
        if rid not in self.names:
            tt = self.by_id.get(rid, ("nothing",))[0]
            msg = f"{t}.{field} refers to the id {rid} ({tt}), which has no PyPSA name."
            raise ValueError(msg)
        return self.names[rid]

    def annotation(self, t: str, field: str) -> dict:
        """Return the annotation of a field."""
        return self.lib.annotations.get(t, {}).get("fields", {}).get(field, {})

    def disc_default(self, t: str, ann: dict) -> dict:
        """Return an annotation with the default of its unit discriminator."""
        disc = ann.get("unit-discriminator")
        if disc and "_disc_default" not in ann:
            ann["_disc_default"] = self.annotation(t, disc).get("default")
        return ann

    def ext_of(self, row: dict, entry: Entry) -> dict:
        """Return the `ext` keys of a row the entry reads; an undeclared key is an error."""
        ext = self._ext.get(str(row["id"]))
        if not ext:
            return {}
        if bad := sorted(ext.keys() - set(entry.ext) - set(self.lib.ext_ignore)):
            msg = (
                f"The `ext` keys {bad} of {entry.type} {row['id']} are neither read by "
                f"its entry nor on the ignore list."
            )
            raise ValueError(msg)
        return {k: v for k, v in ext.items() if k in entry.ext}

    def series_of(self, owner_id: int, component_field: str) -> dict | None:
        """Return the time series association of a component's field."""
        return self._series.get((owner_id, component_field))

    def attributes_of(self, component_id: int, attribute_type: str) -> list[dict]:
        """Return the supplemental attributes of one type attached to a component."""
        return [
            a for at, a in self.attr_links.get(component_id, []) if at == attribute_type
        ]

    # -- translation ------------------------------------------------------------

    def translation(self, t: str) -> Translation:
        """Return the finished translation of one type."""
        if t not in self._cache:
            t0 = time.perf_counter()
            rows = [r for r in self.rows[t] if r["id"] not in self.absorbed]
            tr = Translation(self, self.lib.entries[t], rows)
            tr.run()
            if self.lib.entries[t].inherit:
                self._inherit(tr)
            self._cache[t] = tr
            self.timings[f"translate {t}"] = time.perf_counter() - t0
        return self._cache[t]

    def _inherit(self, tr: Translation) -> None:
        """Lay the translated parameters of each technology's existing devices under its own."""
        e = tr.entry
        by_type: defaultdict[str, list[dict]] = defaultdict(list)
        for row in tr.rows:
            for dtype, device in self.existing.get(row["id"], []):
                by_type[dtype].append(device)
        if not by_type:
            return
        devices: dict[int, tuple[Translation, int]] = {}
        for dtype, rows in by_type.items():
            dt = Translation(self, self.lib.entries[dtype], rows)
            dt.run()
            for j, r in enumerate(rows):
                devices[r["id"]] = (dt, j)
        for i, row in enumerate(tr.rows):
            found = [devices[d["id"]] for _, d in self.existing.get(row["id"], [])]
            if not found:
                continue
            for param in e.inherit + e.sum_existing:
                dvals: list[Any] = [dt.out.get(param) for dt, _ in found]
                if any(v is None for v in dvals):
                    continue
                if param in e.sum_existing:
                    total = float(
                        sum(v[j] for v, (_, j) in zip(dvals, found, strict=True))
                    )
                    tr.out[param][i] = total
                    if (
                        f"{param}_min" in tr.out
                    ):  # existing capacity stays: it is a floor
                        tr.out[f"{param}_min"][i] = max(
                            tr.out[f"{param}_min"][i] or 0.0, total
                        )
                    continue
                dv, (_, j) = dvals[0], found[0]
                mine: Any = tr.out.get(param)
                if isinstance(dv, np.ndarray):
                    if not isinstance(mine, np.ndarray):
                        mine = np.tile(
                            np.asarray(mine, dtype=float), (len(self.snapshots), 1)
                        )
                    mine[:, i] = dv[:, j]
                    tr.out[param] = mine
                elif dv[j] is not None:
                    mine[i] = dv[j]

    def get(self, t: str) -> dict[str, Any]:
        """Return the arguments of `n.add(lib.name(t), ...)` for the instances of a type."""
        tr = self.translation(t)
        names = pd.Index([self.names[r["id"]] for r in tr.rows], dtype=object)
        out: dict[str, Any] = {"name": names}
        for param, v in tr.out.items():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                out[param] = frame(v, self.snapshots, names)
            else:
                out[param] = v
        return out

    # -- the report ---------------------------------------------------------------

    def report(self) -> pd.DataFrame:
        """Return per type and field what happened: derived, default applied, component skipped or not mapped."""
        for t in self.component_types + self.composite_types:
            self.translation(t)
        records = []
        for t, rows in self.rows.items():
            present: Counter[str] = Counter(k for r in rows for k in r)
            fields = dict.fromkeys([*self.lib.fields(t), *present])
            defaults: Counter[str] = Counter()
            for tr in [self._cache[t]] if t in self._cache else []:
                defaults = tr.defaults
            for f in fields:
                if f in self.used[t]:
                    status = "derived"
                else:
                    status = "not mapped"
                records.append((t, f, status, present.get(f, 0), ""))
                if defaults.get(f):
                    records.append((t, f, "default applied", defaults[f], ""))
            records.extend(
                (t, f, "derived", len(rows), "time series")
                for f in sorted(x for x in self.used[t] if x.startswith("series:"))
            )
            records.extend(
                (t, "*", "component skipped", count, reason)
                for reason, count in Counter(
                    r for _, r in self.skipped.get(t, [])
                ).items()
            )
        records.extend(
            (t, "*", "component skipped", len(self.reader.rows(t)), self.lib.ignored[t])
            for t in self.ignored_types
        )
        return pd.DataFrame(
            records, columns=["type", "field", "status", "rows", "note"]
        )
