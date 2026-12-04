# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Project a datarecord record onto the tables a flat spec reads.

Each spec key is the record name it reads: a dimension is a record axis, a
parameter a record attribute or an `entity` property, and a relation
`<key>_<role>` the `role` column of the key's property table or a field of the
key's struct. The record leaves out a row at its type's default; this layer
fills it, for the types that own the attribute, so the spec reads a missing
row as "not applicable" only.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from functools import cache
from typing import TYPE_CHECKING, Any

import pandas as pd

from pypsa.components import types

if TYPE_CHECKING:
    import pyarrow as pa
    from datarecord.protocols import RecordLike
    from duckdb import DuckDBPyRelation
    from mathspec import program as ms

SEP = ":"
BROADCAST = ("scenario", "snapshot")
STRUCTS = {"connection": ("entity", "port")}
DERIVED_AXES = {"ctype": "entity"}
SQL_TYPES = {"float": "DOUBLE", "int": "BIGINT", "bool": "BOOLEAN", "str": "VARCHAR"}


def label(column: str) -> str:
    """Return SQL that writes the struct *column* as its flat label `<entity>:<port>`."""
    return f"concat({column}.entity, '{SEP}', CAST({column}.port AS VARCHAR))"


@cache
def owned(ctype: str) -> frozenset[str]:
    """Return the attributes the component type *ctype* has."""
    return frozenset(types.get(ctype).defaults.index)


class RecordSources(Mapping[str, Any]):
    """The sources `linopy.Model.from_spec` reads, each projected off *record* when looked up."""

    def __init__(self, record: RecordLike, program: ms.Program) -> None:
        """Read the keys of *program* off *record*."""
        self.record = record
        self.program = program
        self.con = record.con
        self.names = {*program.dimensions, *program.parameters, *program.relations}

    def __getitem__(self, key: str) -> Any:
        """Project *key* off the record."""
        if key in self.program.dimensions:
            return self.axis(key)
        if key in self.program.relations:
            return self.relation(key)
        if key in self.program.parameters:
            return self.parameter(key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the keys the program declares."""
        return iter(sorted(self.names))

    def __len__(self) -> int:
        """Count the keys the program declares."""
        return len(self.names)

    def axis(self, dim: str) -> pd.Index:
        """Return the labels of *dim* in record order, a struct axis as flat labels."""
        if dim in DERIVED_AXES:
            column = self.record.properties[DERIVED_AXES[dim]].select(dim).df()[dim]
            return pd.Index(column.unique(), name=dim)
        axis = self.record.dimensions[dim]  # noqa: F841
        column = label(dim) if dim in STRUCTS else dim
        frame = self.con.sql(f"SELECT {column} AS {dim} FROM axis").df()  # noqa: S608
        return pd.Index(frame[dim], name=dim)

    def relation(self, name: str) -> pa.Table:
        """Return the relation `<key>_<role>` as the columns `[key, role]`."""
        rel = self.program.relations[name]
        (key,) = rel.key
        (role,) = (r for r in rel.roles if r != key)
        subject = self.record.properties[key]  # noqa: F841
        value = f"{key}.{role}" if role in STRUCTS.get(key, ()) else role
        own = label(key) if key in STRUCTS else key
        sql = (
            f"SELECT {own} AS {key}, {value} AS {role} FROM subject "  # noqa: S608
            f"WHERE {value} IS NOT NULL AND CAST({value} AS VARCHAR) != ''"
        )
        return self.con.sql(sql).to_arrow_table()

    def parameter(self, name: str) -> pa.Table:
        """Return the parameter *name* as the columns `[*dims, name]`, NULL axis rows broadcast and defaults filled."""
        dims = self.program.parameters[name].dims
        if name in self.record.properties["entity"].columns:
            return self._property(name, dims)
        return self._attribute(name, dims)

    def _property(self, name: str, dims: tuple[str, ...]) -> pa.Table:
        if dims != ("entity",):
            msg = f"the entity property {name!r} is over ['entity'], not {list(dims)}"
            raise ValueError(msg)
        subject = self.record.properties["entity"]  # noqa: F841
        sql = f"SELECT entity, {name} FROM subject WHERE {name} IS NOT NULL AND NOT isnan({name})"  # noqa: S608
        return self.con.sql(sql).to_arrow_table()

    def _attribute(self, name: str, dims: tuple[str, ...]) -> pa.Table:
        given = self.record.attributes[name]
        self._refuse_breakpoints(name, given)
        keyed = [d for d in given.columns if d in (*BROADCAST, *STRUCTS, "entity")]
        self._refuse_unbroadcast(name, given, [d for d in keyed if d not in dims])
        layered = self._layered(name, given, keyed)  # noqa: F841
        axes = self.record.dimensions
        a_scenario = axes["scenario"] if "scenario" in dims else None  # noqa: F841
        a_snapshot = axes["snapshot"] if "snapshot" in dims else None  # noqa: F841
        joins, keys, order = [], [], ["prio"]
        for d in dims:
            if d in BROADCAST:
                joins.append(f"JOIN a_{d} ON t.{d} IS NULL OR t.{d} = a_{d}.{d}")
                keys.append(f"a_{d}.{d}")
                order.append(f"t.{d} IS NULL")
            else:
                keys.append(f"t.{d}")
        picks = ", ".join(f"{k} AS {d}" for k, d in zip(keys, dims, strict=True))
        sql = (
            f"SELECT {picks}, t.value AS {name} FROM layered t {' '.join(joins)} "  # noqa: S608
            f"QUALIFY row_number() OVER (PARTITION BY {', '.join(keys)} ORDER BY {', '.join(order)}) = 1"
        )
        return self.con.sql(sql).to_arrow_table()

    def _layered(
        self, name: str, given: DuckDBPyRelation, keyed: list[str]
    ) -> DuckDBPyRelation:
        """Return the given rows over the default rows, ranked by `prio` 0 and 1, a struct key as its flat label."""
        picks = [label(k) + f" AS {k}" if k in STRUCTS else k for k in keyed]
        typed = SQL_TYPES[self.record.schema.attributes[name].dtype]
        rows = self.con.sql(
            f"SELECT {', '.join(picks)}, CAST(value AS {typed}) AS value, 0 AS prio "  # noqa: S608
            "FROM given WHERE value IS NOT NULL"
        )
        if "entity" not in keyed or (defaults := self.defaults(name)) is None:  # noqa: F841
            return rows
        entities = self.record.properties["entity"]  # noqa: F841
        nulls = ", ".join(f"NULL AS {k}" for k in keyed if k in BROADCAST)
        nulls = f"{nulls}, " if nulls else ""
        fill = self.con.sql(
            f"SELECT e.entity, {nulls}CAST(d.value AS {typed}) AS value, "  # noqa: S608
            "1 AS prio FROM entities e JOIN defaults d USING (ctype)"
        )
        return rows.union(fill.select(*rows.columns))

    def defaults(self, name: str) -> pd.DataFrame | None:
        """Return the record schema's default of attribute *name* per type that owns it, `None` where none has one."""
        schema = self.record.schema
        rows = [
            (ctype, value)
            for ctype in self.axis("ctype")
            if name in owned(ctype)
            and (value := schema.default_for(name, ctype=ctype)) is not None
            and not (isinstance(value, float) and math.isnan(value))
        ]
        return pd.DataFrame(rows, columns=["ctype", "value"]) if rows else None

    def _refuse_breakpoints(self, name: str, given: DuckDBPyRelation) -> None:
        if "breakpoint" not in given.columns:
            return
        if given.filter("breakpoint IS NOT NULL").limit(1).fetchall():
            msg = f"the attribute {name!r} holds a piecewise curve, which the flat spec does not read"
            raise NotImplementedError(msg)

    def _refuse_unbroadcast(
        self, name: str, given: DuckDBPyRelation, extra: list[str]
    ) -> None:
        for d in extra:
            if given.filter(f"{d} IS NOT NULL").limit(1).fetchall():
                msg = f"the attribute {name!r} varies over {d!r}, which the spec does not declare for it"
                raise ValueError(msg)
