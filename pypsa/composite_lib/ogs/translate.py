# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The translator of one type: the shared loading steps, the field map and the hook.

`Translation` runs the three layers over the rows of one type:

1. the shared steps, the same for every type: follow references, also over
   several hops (`arc.from_id`); convert units from the annotations; flatten
   nested fields (`active_power_limits.max`, `b.from`); attach time series;
   read and check `ext`;
2. the entry's field map, a parameter -> directive table with no arithmetic;
3. the entry's optional hook, for what the map cannot express.

Every field read is recorded, so `report` says per field what happened.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pypsa.composite_lib.ogs import refs
from pypsa.composite_lib.ogs.units import convert, natural, source_unit

if TYPE_CHECKING:
    from pypsa.composite_lib.ogs.data import OGSData
    from pypsa.composite_lib.ogs.entries import Entry

MISSING = object()
#: Directive keys of the field map.
DIRECTIVES = {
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
}


class Translation:
    """The parameters of one type's instances, and how each field was used."""

    def __init__(self, data: OGSData, entry: Entry, rows: list[dict]) -> None:
        """Bind the rows of a type to its entry."""
        self.data = data
        self.entry = entry
        self.t = entry.type
        self.rows = rows
        self.out: dict[str, Any] = {}
        self.defaults: Counter[str] = Counter()
        self.ext = [data.ext_of(r, entry) for r in rows]

    # -- shared steps -----------------------------------------------------

    def walk(
        self, row: dict, path: str, t: str | None = None
    ) -> tuple[Any, dict, str, dict, bool]:
        """Follow a dotted path: references hop to their target row, other segments read nested fields.

        Returns the value, the row and type that hold the field, its
        annotation and whether its schema default was applied.
        """
        t = t or self.t
        segs = path.split(".")
        for i, f in enumerate(segs):
            last = i == len(segs) - 1
            if not last and refs.target_types(t, f):
                t, row = self.data.target(t, row, f)
                self.data.used[t]  # noqa: B018
                continue
            ann = self.data.annotation(t, f)
            self.data.used[t].add(f)
            v = row.get(f, MISSING)
            defaulted = False
            if v is MISSING or v is None:
                v, defaulted = (
                    (ann["default"], True) if "default" in ann else (None, False)
                )
            for sub in segs[i + 1 :]:
                v = v.get(sub) if isinstance(v, dict) else None
            return v, row, t, ann, defaulted
        msg = f"The path {path!r} of {self.t} ends in a reference; use `ref:` for its target's name."
        raise ValueError(msg)

    def value(
        self,
        row: dict,
        path: str,
        unit: str | None = None,
        base_voltage: str | None = None,
        to_default: bool = False,
    ) -> Any:
        """Return a field in the unit asked for, per-unit values brought to their natural unit."""
        v, owner, t, ann, defaulted = self.walk(row, path)
        if defaulted and t == self.t:
            self.defaults[path.split(".", maxsplit=1)[0]] += 1
        if v is None or not isinstance(v, (int, float)) or isinstance(v, bool):
            return v
        src = source_unit(self.data.disc_default(t, ann), owner)
        if src is None:
            return v
        bv = self.value(row, base_voltage) if base_voltage else None
        v, src = natural(v, src, ann.get("quantity"), owner, ann, bv)
        if to_default:
            kind = self.data.units.kind(src, ann.get("quantity"))
            unit = self.data.lib.default_units.get(kind, src)
        return convert(self.data.units, v, src, unit, ann.get("quantity"))

    def ref(self, row: dict, path: str) -> Any:
        """Return the PyPSA name of the component a reference path ends at."""
        segs = path.split(".")
        t = self.t
        for f in segs[:-1]:
            t, row = self.data.target(t, row, f)
        self.data.used[t].add(segs[-1])
        rid = row.get(segs[-1])
        if rid is None or rid == []:
            return None
        _, target = self.data.target(t, row, segs[-1])  # checks the id and its type
        return self.data.name_of(target["id"], t, segs[-1])

    # -- the field map ----------------------------------------------------

    def directive(self, row: dict, ext: dict, d: Any) -> Any:
        """Evaluate one directive of the field map for one row."""
        if not isinstance(d, dict):
            d = {"field": d}
        v: Any = None
        if "const" in d:
            return d["const"]
        if "ref" in d:
            v = self.ref(row, d["ref"])
        elif "table" in d:
            key = tuple(
                str(v[0] if isinstance(v, list) and v else v)
                for v in (self.walk(row, k)[0] for k in d["key"])
            )
            table = self.data.lib.tables[d["table"]]
            v = table.get(key, table.get((key[0], "*")) if len(key) > 1 else None)
        elif "ext" in d:
            v = ext.get(d["ext"])
        elif "field" in d:
            if "per_unit_of" in d:
                a = self.value(
                    row, d["field"], base_voltage=d.get("base_voltage"), to_default=True
                )
                b = self.value(row, d["per_unit_of"], to_default=True)
                v = None if a is None or not b else a / b
            else:
                v = self.value(row, d["field"], d.get("unit"), d.get("base_voltage"))
        if v is None and "fallback" in d:
            v = d["fallback"]
            self.defaults[
                str(d.get("field", d.get("ext", d.get("ref", d.get("series", "")))))
            ] += 1
        return v

    def series(self, param: str, d: dict, static: list) -> Any:
        """Return a parameter that may vary in time: one frame of one block, or the static values."""
        snapshots = self.data.snapshots
        found = []
        for i, row in enumerate(self.rows):
            a = self.data.series_of(row["id"], d["series"])
            if a is not None:
                found.append((i, a))
        if not found:
            return static
        frame = np.empty((len(snapshots), len(self.rows)))
        frame[:] = np.asarray(static, dtype=float)
        for i, a in found:
            row = self.rows[i]
            values = self.data.reader.series(a)
            if len(values) != len(snapshots):
                msg = f"The series {a['name']!r} of {self.t} {row['id']} has {len(values)} steps, the snapshots {len(snapshots)}."
                raise ValueError(msg)
            if a.get("unit_system") == "COMPONENT_BASE":
                values = values * self.value(
                    row, a.get("per_unit_of", "base_power"), to_default=True
                )
            if "per_unit_of" in d:
                values = values / self.value(row, d["per_unit_of"], to_default=True)
            elif d.get("unit") and a.get("units"):
                values = convert(
                    self.data.units,
                    values,
                    a["units"],
                    d["unit"],
                    a.get("quantity_kind"),
                )
            frame[:, i] = values
        self.data.used[self.t].add(f"series:{d['series']}")
        return frame

    def run(self) -> dict[str, Any]:
        """Run the map and the hook; return the parameters, laid over the rows."""
        e = self.entry
        for param, d in e.map.items():
            static = [
                self.directive(r, x, d)
                for r, x in zip(self.rows, self.ext, strict=True)
            ]
            if isinstance(d, dict) and "series" in d:
                self.out[param] = self.series(param, d, static)
            else:
                self.out[param] = static
        for f in e.reads:
            self.data.used[self.t].add(f)
        if e.hook:
            self.data.lib.hooks[e.hook](self)
        return self.out

    # -- for hooks --------------------------------------------------------

    def attributes(self, row: dict, attribute_type: str) -> list[dict]:
        """Return the supplemental attributes of one type attached to a row."""
        return self.data.attributes_of(row["id"], attribute_type)


def frame(values: np.ndarray, snapshots: pd.Index, names: pd.Index) -> pd.DataFrame:
    """Return a frame of one block, as `n.add` takes it fast."""
    return pd.DataFrame(values, index=snapshots, columns=names, copy=False)
