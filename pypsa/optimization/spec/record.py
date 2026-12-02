# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The plain keys of a spec build, read off the record a network was opened from.

Inside `direct()`, the build hands linopy a `RecordSources`: each plain key
of a record-backed component is a DuckDB relation with one column per
declared dim, named as the spec names it, and every other key is what
`NetworkSources` derives through pandas. `RecordSources.refusal` says why a
key stays on pandas. `direct(expand=False)` leaves out the column of a
scenario or snapshot dim the key's rows do not vary along, and linopy
holds each row at every label of it.

Experimental, for the spec-on-record experiment.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import reduce
from typing import TYPE_CHECKING, Any, cast

from datarecord import Flags, settle
from duckdb import ColumnExpression as col
from duckdb import ConstantExpression as lit
from duckdb import FunctionExpression, sqltypes

from pypsa.network.io.datarecord.lazy import RecordSource
from pypsa.network.io.datarecord.schema import (
    CTYPE,
    ENTITY,
    SCENARIO,
    SNAPSHOT,
    record_input,
)
from pypsa.network.io.datarecord.shape import Index
from pypsa.optimization.spec import build
from pypsa.optimization.spec.sources import has_attribute

if TYPE_CHECKING:
    import pandas as pd
    from duckdb import DuckDBPyConnection, DuckDBPyRelation, DuckDBPyType

    from pypsa.components import Components
    from pypsa.optimization.spec.sources import NetworkSources

PROVIDER = "@source: a provider derives it through pandas"
DIMENSION = "dimension: linopy takes its labels as an index, not a table"
UNKNOWN = "no plain derivation: PyPSA has no data for it"
IN_MEMORY = "component not read from a record"
REWRITTEN = "rewritten in memory before the build (calculate_dependent_values)"
FILLED = "filled: the component lacks the attribute"
OTHER_DIM = "declares a dim the record does not key it by"
NO_UNIT_DIM = "declares no unit dim"
RELABELLED = "model snapshots are relabelled (multi-period), and linopy reads no tuple label from a table"
UNDECLARED = "not in the record's schema"
STATIC_SERIES = "varies by snapshot in the record, the spec holds it static"
NOT_UNIT_KEYED = "relation not keyed by the units with one value column"
NO_COLUMN = "relation column not in the record's members"
BY_SCENARIO = "relation column per scenario: invariance is checked on pandas"

#: The flags of an attribute without rows.
NO_ROWS = Flags(varies=frozenset(), broadcast=frozenset())

#: The attributes `Network.calculate_dependent_values` writes into memory, by type.
WRITTEN = {
    "Line": {"v_nom", "carrier", "x_pu", "r_pu", "b_pu", "g_pu", "x_pu_eff"}
    | {"r_pu_eff", "r", "x", "b"},
    "Transformer": {"x_pu", "r_pu", "b_pu", "g_pu", "x_pu_eff", "r_pu_eff", "r", "x"}
    | {"g", "b", "phase_shift", "s_nom", "tap_side", "tap_ratio"},
    "ShuntImpedance": {"v_nom", "b_pu", "g_pu"},
    "Link": {"carrier"},
    "Store": {"carrier"},
}

VALUE_TYPES = {
    "bool": sqltypes.BOOLEAN,
    "int": sqltypes.BIGINT,
    "str": sqltypes.VARCHAR,
}


@dataclass
class Reads:
    """What the builds inside `direct()` read: keys off the record, keys on pandas with why."""

    expand: bool = True
    direct: set[str] = field(default_factory=set)
    pandas: dict[str, str] = field(default_factory=dict)
    attributes: set[str] = field(default_factory=set)
    served: list[NetworkSources] = field(default_factory=list, repr=False)

    def serve(self, sources: NetworkSources) -> RecordSources:
        """Return `sources` with its plain keys read off the record, logged here."""
        self.served.append(sources)
        da = sources.da

        def logged(c: Components, attr: str) -> Any:
            self.attributes.add(f"{c.name}_{attr}")
            return da(c, attr)

        # Wraps `NetworkSources.da` on this instance to log what pandas reads.
        sources.da = logged  # type: ignore[method-assign]
        return RecordSources(sources, self)

    @property
    def both(self) -> set[str]:
        """The keys served off the record that a pandas derivation read too."""
        # Reaches into `NetworkSources._derived`, the keys it derived.
        derived = {k for s in self.served for k in s._derived}
        return self.direct & (derived | self.attributes)


@contextmanager
def direct(*, expand: bool = True) -> Iterator[Reads]:
    """Build with the plain keys read off the record, yielding the log of what was read where.

    `expand=False` hands a key without the scenario or snapshot dims its rows
    do not vary along, for linopy to broadcast.
    """
    reads = Reads(expand=expand)
    token = build.DIRECT.set(reads)
    try:
        yield reads
    finally:
        build.DIRECT.reset(token)


class RecordSources(Mapping[str, Any]):
    """`NetworkSources` with each plain key of a record-backed component as a DuckDB relation."""

    def __init__(self, sources: NetworkSources, reads: Reads) -> None:
        """Wrap `sources`, logging each read into `reads`."""
        self.sources = sources
        self.reads = reads
        self._labels: dict[tuple[str, int], DuckDBPyRelation] = {}
        self._flags: dict[str, dict[str, Flags]] = {}

    def __iter__(self) -> Iterator[str]:
        """Iterate the declared names."""
        return iter(self.sources)

    def __len__(self) -> int:
        """Count the declared names."""
        return len(self.sources)

    def __contains__(self, name: object) -> bool:
        """Whether the spec declares `name`."""
        return name in self.sources

    def __getitem__(self, name: str) -> Any:
        """Return `name` as a relation off the record, else as `NetworkSources` derives it."""
        reason = self.refusal(name)
        if reason is not None:
            self.reads.pandas[name] = reason
            return self.sources[name]
        self.reads.direct.add(name)
        c = cast("Components", self.sources._component(name))
        if name in self.sources.spec.relations:
            return self._relation(c, name)
        return self._parameter(c, name)

    def refusal(self, name: str) -> str | None:
        """Why `name` stays on pandas, None for a key served off the record."""
        s = self.sources
        # Reaches into `NetworkSources._providers` and `_component`.
        if name in s._providers:
            return PROVIDER
        if name in s.spec.dimensions:
            return DIMENSION
        c = s._component(name)
        if c is None or name not in {*s.spec.parameters, *s.spec.relations}:
            return UNKNOWN
        # Reaches into `Components._source`.
        if not isinstance(c._source, RecordSource):
            return IN_MEMORY
        column = name.removeprefix(f"{c.name}_")
        if column in WRITTEN.get(c.name, ()):
            return REWRITTEN
        if name in s.spec.relations:
            return self._relation_refusal(c, name, column)
        return self._parameter_refusal(c, name, column)

    def _relation_refusal(self, c: Components, name: str, column: str) -> str | None:
        (_, key), *values = self.sources.spec.relations[name].pairs
        if key != c.name or len(values) != 1:
            return NOT_UNIT_KEYED
        members, _ = _record(c)
        if column not in members.columns:
            return NO_COLUMN
        if SCENARIO in members.columns:
            return BY_SCENARIO
        return None

    def _parameter_refusal(self, c: Components, name: str, attr: str) -> str | None:
        s = self.sources
        if not has_attribute(c, attr):
            return FILLED
        dims = s.declared(name)
        if c.name not in dims:
            return NO_UNIT_DIM
        if set(dims) - {c.name, SCENARIO, SNAPSHOT}:
            return OTHER_DIM
        relabelled = s.multi_invest or not s.model_index.equals(s.network_index)
        if SNAPSHOT in dims and relabelled:
            return RELABELLED
        members, attributes = _record(c)
        if attr not in attributes and attr not in members.columns:
            schema = _source(c).record.schema
            if record_input(c.name, attr) not in schema.attributes:
                return UNDECLARED
        flags = attributes[attr][1] if attr in attributes else None
        if flags is not None and SNAPSHOT in flags.varies and SNAPSHOT not in dims:
            return STATIC_SERIES
        return None

    def _relation(self, c: Components, name: str) -> DuckDBPyRelation:
        """Return relation `<Component>_<column>`: each unit and its label in the column, blanks dropped."""
        column = name.removeprefix(f"{c.name}_")
        (key, _), (role, _) = self.sources.spec.relations[name].pairs
        members, _ = _record(c)
        units = self._units(c).set_alias("u")
        rows = (
            members.set_alias("m")
            .join(units, col("m", ENTITY) == col("u", ENTITY))
            .project(
                col("m", ENTITY).alias(key),
                col("m", column).alias(role),
                col("u", "_pos").alias("_pos"),
            )
        )
        held = col(role).isnotnull() & (col(role) != lit(""))
        return rows.filter(held).order("_pos").project(col(key), col(role))

    def _parameter(self, c: Components, name: str) -> DuckDBPyRelation:
        """Parameter `<Component>_<attr>` over its declared dims, its default a row broadcast over them all.

        Unless `Reads.expand`, a scenario or snapshot dim the stored rows do
        not vary along is left out, and linopy broadcasts over it.
        """
        s = self.sources
        attr = name.removeprefix(f"{c.name}_")
        dims = s.declared(name)
        source = _source(c)
        schema = source.record.schema
        members, attributes = _record(c)
        varies = self._varies(c, members, attributes, attr)
        kept = {d for d in (SCENARIO, SNAPSHOT) if self.reads.expand or d in varies}
        labels = {ENTITY: self._units(c)}
        if SCENARIO in kept:
            labels[SCENARIO] = self._scenarios(source, every=SCENARIO in dims)
        if SNAPSHOT in dims and SNAPSHOT in kept:
            labels[SNAPSHOT] = self._snapshots(source)
        if attr in attributes:
            rows = attributes[attr][0]
            default = schema.default_for(record_input(c.name, attr), ctype=c.name)
        elif attr in members.columns:
            rows = members.project(
                *(col(d) for d in (ENTITY, SCENARIO) if d in members.columns),
                col(attr).alias("value"),
            )
            default = schema.default_for(f"{ENTITY}.{attr}", ctype=c.name)
        else:
            rows = None
            default = schema.default_for(record_input(c.name, attr), ctype=c.name)
        value_type = (
            _value_type(s, name)
            if rows is None
            else rows.project(col("value")).types[0]
        )
        typed = {d: rel.types[0] for d, rel in labels.items()}
        parts = [_broadcast(rows, typed, value_type)] if rows is not None else []
        parts.append(_default_row(_connection(source), typed, default, value_type))
        flags = Flags(varies=frozenset(labels), broadcast=frozenset(labels))
        settled = settle(reduce(lambda a, b: a.union(b), parts), labels, flags)
        held = col("value").isnotnull()
        if value_type in (sqltypes.DOUBLE, sqltypes.FLOAT):
            held &= ~FunctionExpression("isnan", col("value"))
        spec_dims = {ENTITY: c.name, SCENARIO: SCENARIO, SNAPSHOT: SNAPSHOT}
        return settled.filter(held).project(
            *(col(d).alias(spec_dims[d]) for d in labels if spec_dims[d] in dims),
            col("value").cast(_value_type(s, name)).alias(name),
        )

    def _varies(
        self, c: Components, members: DuckDBPyRelation, attributes: dict, attr: str
    ) -> frozenset[str]:
        """Return the dims some row of `c`'s `attr` names: a stored row, or every row once the backend settled it over the dim."""
        if attr in members.columns and attr not in attributes:
            return frozenset({SCENARIO} & set(members.columns))
        if attr not in attributes:
            return frozenset()
        source = _source(c)
        if c.name not in self._flags:
            self._flags[c.name] = source.record.flags(**{CTYPE: c.name})
        # `_attributes` carries the record-wide `Flags` of each attribute, which
        # another type's rows widen. Per type, an attribute without rows of `c`
        # has no entry; a port column is no record attribute and keeps the
        # record-wide flags, which overstate and so stay correct.
        name = record_input(c.name, attr)
        if name in source.record.schema.attributes:
            flags = self._flags[c.name].get(name, NO_ROWS)
        else:
            flags = attributes[attr][1]
        # Reaches into `RecordSource._settled`: the backend's long rows are
        # settled over these dims, a stochastic network's scenarios among them,
        # whatever the stored rows' `Flags` say.
        return flags.varies | frozenset(source._settled)

    def _units(self, c: Components) -> DuckDBPyRelation:
        """Return the build's units of `c` with their position, in an `entity` column."""
        names = self.sources.coords(c.name)
        return self._index(c.name, _connection(_source(c)), names.rename(ENTITY))

    def _scenarios(self, source: RecordSource, *, every: bool) -> DuckDBPyRelation:
        """Return the build's scenarios, or only the first, which a parameter without `scenario` takes."""
        scenarios = self.sources.scenarios
        if every:
            return self._index(
                SCENARIO, _connection(source), scenarios.rename(SCENARIO)
            )
        return self._index("first", _connection(source), scenarios[:1].rename(SCENARIO))

    def _snapshots(self, source: RecordSource) -> DuckDBPyRelation:
        """Return the build's snapshots in the network's labelling, which the model keeps."""
        snapshots = self.sources.network_index.rename(SNAPSHOT)
        return self._index(SNAPSHOT, _connection(source), snapshots)

    def _index(
        self, key: str, con: DuckDBPyConnection, index: pd.Index
    ) -> DuckDBPyRelation:
        if (key, id(con)) not in self._labels:
            self._labels[key, id(con)] = Index.of(index, con).rel
        return self._labels[key, id(con)]


def _source(c: Components) -> RecordSource:
    # Reaches into `Components._source`.
    return cast("RecordSource", c._source)


def _connection(source: RecordSource) -> DuckDBPyConnection:
    # Reaches into `RecordSource._con`.
    return source._con


def _record(c: Components) -> tuple[DuckDBPyRelation, dict]:
    """`c`'s members relation and its `{attribute: (long rows, Flags)}`."""
    # Reaches into `RecordSource._attributes`, the backend's settled rows.
    return _source(c)._attributes(c.name)


def _value_type(s: NetworkSources, name: str) -> DuckDBPyType:
    return VALUE_TYPES.get(s.spec.parameters[name].dtype, sqltypes.DOUBLE)


def _broadcast(
    rows: DuckDBPyRelation, typed: Mapping[str, DuckDBPyType], value: DuckDBPyType
) -> DuckDBPyRelation:
    """`rows` over the dims in `typed`, a dim they lack NULL: every label of it."""
    return rows.project(
        *(
            (col(d) if d in rows.columns else lit(None)).cast(t).alias(d)
            for d, t in typed.items()
        ),
        col("value").cast(value).alias("value"),
    )


def _default_row(
    con: DuckDBPyConnection,
    typed: Mapping[str, DuckDBPyType],
    default: Any,
    value: DuckDBPyType,
) -> DuckDBPyRelation:
    """One row NULL in every dim of `typed`, holding `default`: the default at every coordinate no stored row names."""
    # Workaround: datarecord has no public read of an attribute densified with its default.
    unset = default is None or (isinstance(default, float) and math.isnan(default))
    return con.values([0]).project(
        *(lit(None).cast(t).alias(d) for d, t in typed.items()),
        lit(None if unset else default).cast(value).alias("value"),
    )
