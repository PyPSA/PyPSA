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
holds each row at every label of it. `direct(dense=True)` hands a float or
bool parameter as an array instead: DuckDB places each stored row by the
positions of its labels, one query per component type for the keys the
record holds static and one per key it holds a series of, and numpy lays
the rows out by the broadcast rule.

Experimental, for the spec-on-record experiment.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import reduce
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from datarecord import Flags, settle
from duckdb import CaseExpression, FunctionExpression, sqltypes
from duckdb import ColumnExpression as col
from duckdb import ConstantExpression as lit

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
    import xarray as xr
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

#: The declared dtypes `direct(dense=True)` lays out as an array, each exact as a float.
DENSE_DTYPES = ("float", "bool")
#: The record's value types that cast to a float.
DENSE_TYPES = (sqltypes.DOUBLE, sqltypes.FLOAT, sqltypes.BOOLEAN)
#: The dims a parameter's rows are placed along, in the order they are laid out.
AXES = (ENTITY, SCENARIO, SNAPSHOT)

#: A parameter's rows placed on its axes: per dim the position of each row's
#: label from 1, 0 for a row holding at every label, and the values as floats.
Placed = dict[str, np.ndarray]


@dataclass
class Reads:
    """What the builds inside `direct()` read: keys off the record, keys on pandas with why."""

    expand: bool = True
    dense: bool = False
    default: str = "row"
    #: Answers the build's checks off the record, None to read pandas.
    probe: Callable[[Components, str, pd.Index, pd.Index], bool | None] | None = None
    direct: set[str] = field(default_factory=set)
    #: The keys of `direct` handed as an array or a frame, not as a relation.
    fetched: set[str] = field(default_factory=set)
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
def direct(
    *,
    expand: bool = True,
    dense: bool = False,
    default: str = "row",
    probe: bool = False,
) -> Iterator[Reads]:
    """Build with the plain keys read off the record, yielding the log of what was read where.

    `expand=False` hands a key without the scenario or snapshot dims its rows
    do not vary along, for linopy to broadcast. `dense=True` hands a float or
    bool parameter as an array laid out from the positions DuckDB places its
    rows at, and a relation as a frame, each type's static keys in one query.
    `default="grid"` settles the stored rows by their own flags and joins them
    onto the grid of the labels, the default where no row holds; `"row"`
    settles them with a row holding the default at every label. `probe=True`
    lets the build's checks ask the record whether an attribute is non-zero,
    where they would read its series into pandas.
    """
    if default not in ("row", "grid"):
        msg = f"default is 'row' or 'grid', got {default!r}"
        raise ValueError(msg)
    reads = Reads(
        expand=expand,
        dense=dense,
        default=default,
        probe=nonzero if probe else None,
    )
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
        self._static: dict[str, dict[str, Placed]] = {}
        self._members: dict[str, dict[str, np.ndarray] | None] = {}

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
            fetched = self._mapped(c, name) if self.reads.dense else None
        else:
            fetched = self._dense(c, name) if self.reads.dense else None
        if fetched is not None:
            self.reads.fetched.add(name)
            return fetched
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
        stored = None if rows is None else _broadcast(rows, typed, value_type)
        if self.reads.default == "grid":
            flags = self._stored(c, members, attributes, attr)
            lacked = () if rows is None else set(labels) - set(rows.columns)
            flags = Flags(
                varies=(flags.varies | {ENTITY}) & labels.keys(),
                broadcast=(flags.broadcast | frozenset(lacked)) & labels.keys(),
            )
            settled = _on_grid(stored, labels, flags, default, value_type)
        else:
            parts = [] if stored is None else [stored]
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

    def _mapped(self, c: Components, name: str) -> pd.DataFrame | None:
        """Return relation `<Component>_<column>` as `_relation` holds it, off the type's one members read."""
        column = name.removeprefix(f"{c.name}_")
        (key, _), (role, _) = self.sources.spec.relations[name].pairs
        members = self._member_columns(c)
        if members is None:
            return None
        labels = pd.Series(members[column], dtype=object)
        held = (labels.notna() & (labels != "")).to_numpy()
        units = self.sources.coords(c.name)[members["_pos"][held] - 1]
        return pd.DataFrame({key: units, role: labels[held].to_numpy()})

    def _dense(self, c: Components, name: str) -> xr.DataArray | None:
        """Parameter `<Component>_<attr>` as an array over its declared dims, None for one only `_parameter` reads.

        The array holds what `_parameter` hands as rows: the stored row naming
        the most dims at each coordinate, the default where none is, and NaN
        for no value.
        """
        s = self.sources
        attr = name.removeprefix(f"{c.name}_")
        dims = s.declared(name)
        if s.spec.parameters[name].dtype not in DENSE_DTYPES:
            return None
        schema = _source(c).record.schema
        members, attributes = _record(c)
        default_of = record_input(c.name, attr)
        if attr in attributes and SNAPSHOT in attributes[attr][1].varies:
            placed = self._series(c, attr)
        elif attr in attributes:
            placed = self._statics(c).get(attr)
        elif attr in members.columns:
            placed = self._member(c, attr)
            default_of = f"{ENTITY}.{attr}"
        else:
            placed = {"value": np.empty(0)}
        if placed is None:
            return None
        default = schema.default_for(default_of, ctype=c.name)
        sizes = {
            ENTITY: len(s.coords(c.name)),
            SCENARIO: len(s.scenarios) if SCENARIO in dims else 1,
            SNAPSHOT: len(s.network_index),
        }
        laid = _laid(placed, sizes, np.nan if default is None else float(default))
        if laid is None:
            return None
        grid, axes = laid
        if SCENARIO in axes and SCENARIO not in dims:
            grid = grid.take(0, axis=axes.index(SCENARIO))
            axes.remove(SCENARIO)
        if s.spec.parameters[name].dtype == "bool":
            holes = np.isnan(grid)
            grid = np.where(holes, np.nan, grid != 0) if holes.any() else grid != 0
        spec_dims = {ENTITY: c.name, SCENARIO: SCENARIO, SNAPSHOT: SNAPSHOT}
        return s.frame(name, s.array(grid, [spec_dims[d] for d in axes], name))

    def _wanted(self, c: Components) -> list[str]:
        """Return the attributes of `c` that `_dense` reads: of its float and bool parameters served off the record."""
        spec = self.sources.spec
        return [
            name.removeprefix(f"{c.name}_")
            for name, declared in spec.parameters.items()
            if name.startswith(f"{c.name}_")
            and declared.dtype in DENSE_DTYPES
            and self.refusal(name) is None
        ]

    def _statics(self, c: Components) -> dict[str, Placed]:
        """Return the placed rows of every attribute of `c` the record holds no series of, read in one query."""
        if c.name in self._static:
            return self._static[c.name]
        _, attributes = _record(c)
        rows = {
            attr: attributes[attr]
            for attr in self._wanted(c)
            if attr in attributes
            and SNAPSHOT not in attributes[attr][1].varies
            and attributes[attr][0].project(col("value")).types[0] in DENSE_TYPES
        }
        static: dict[str, Placed] = {}
        if rows:
            dims = (ENTITY, SCENARIO)
            axes = self._axes(c, dims)
            typed = {d: axis.types[0] for d, axis in axes.items()}
            parts = [
                _broadcast(rel, typed, sqltypes.DOUBLE).project("*", lit(k).alias("_k"))
                for k, (rel, _) in enumerate(rows.values())
            ]
            broadcast = frozenset().union(*(f.broadcast for _, f in rows.values()))
            every = {d for d in dims if d in broadcast} | {
                d for d in dims if any(d not in rel.columns for rel, _ in rows.values())
            }
            placed = _fetched(
                _placed(reduce(lambda a, b: a.union(b), parts), axes, every)
            )
            order = np.argsort(placed["_k"], kind="stable")
            bounds = np.searchsorted(placed["_k"][order], np.arange(len(rows) + 1))
            for k, attr in enumerate(rows):
                at = order[bounds[k] : bounds[k + 1]]
                static[attr] = {
                    d: column[at] for d, column in placed.items() if d != "_k"
                }
        self._static[c.name] = static
        return static

    def _series(self, c: Components, attr: str) -> Placed | None:
        """Return the placed rows of an attribute of `c` the record holds a series of, None for values no float holds."""
        rows, flags = _record(c)[1][attr]
        if rows.project(col("value")).types[0] not in DENSE_TYPES:
            return None
        dims = tuple(d for d in AXES if d in rows.columns)
        keyed = rows.project(
            *map(col, dims), col("value").cast(sqltypes.DOUBLE).alias("value")
        )
        return _fetched(_placed(keyed, self._axes(c, dims), set(flags.broadcast)))

    def _member(self, c: Components, attr: str) -> Placed | None:
        """Return the placed rows of a members column of `c`, None for one only `_parameter` reads."""
        members = self._member_columns(c)
        if members is None or members[attr].dtype.kind not in "biuf":
            return None
        values = np.ma.filled(members[attr].astype(float), np.nan)
        return {ENTITY: members["_pos"], "value": values}

    def _member_columns(self, c: Components) -> dict[str, np.ndarray] | None:
        """Return the members of `c` among the build's units, each with its unit's position, None where they differ by scenario."""
        if c.name not in self._members:
            members, _ = _record(c)
            units = self._units(c).set_alias("u")
            columns = [x for x in members.columns if x not in (ENTITY, "_pos")]
            rows = members.set_alias("m").join(
                units, col("m", ENTITY) == col("u", ENTITY)
            )
            self._members[c.name] = (
                None
                if SCENARIO in members.columns
                else rows.project(
                    col("u", "_pos").alias("_pos"), *(col("m", x) for x in columns)
                )
                .order("_pos")
                .fetchnumpy()
            )
        return self._members[c.name]

    def _axes(
        self, c: Components, dims: tuple[str, ...]
    ) -> dict[str, DuckDBPyRelation]:
        """Return the build's labels of `dims` for `c`, each with its position."""
        source = _source(c)
        axes = {
            ENTITY: lambda: self._units(c),
            SCENARIO: lambda: self._scenarios(source, every=True),
            SNAPSHOT: lambda: self._snapshots(source),
        }
        return {d: axes[d]() for d in dims}

    def _varies(
        self, c: Components, members: DuckDBPyRelation, attributes: dict, attr: str
    ) -> frozenset[str]:
        """Return the dims some row of `c`'s `attr` names: a stored row, or every row once the backend settled it over the dim."""
        return self._stored(c, members, attributes, attr).varies

    def _stored(
        self, c: Components, members: DuckDBPyRelation, attributes: dict, attr: str
    ) -> Flags:
        """Return the flags of `c`'s rows of `attr`, a dim the backend settled them over among the varied."""
        if attr in members.columns and attr not in attributes:
            varies = frozenset({SCENARIO} & set(members.columns))
            return Flags(varies=varies, broadcast=frozenset())
        if attr not in attributes:
            return NO_ROWS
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
        varies = flags.varies | frozenset(source._settled)
        return Flags(varies=varies, broadcast=flags.broadcast)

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


def _placed(
    rows: DuckDBPyRelation, axes: Mapping[str, DuckDBPyRelation], every: set[str]
) -> DuckDBPyRelation:
    """`rows` with the position of each row's label in place of the label, per dim of `axes`.

    A row naming a label outside `axes` is dropped. In a dim of `every` a row
    may hold NULL, every label of it, and its position there is 0.
    """
    held = [d for d in axes if d in rows.columns]
    for d in held:
        axis = axes[d].project(
            col(d).alias(f"_{d}"), col("_pos").cast(sqltypes.INTEGER).alias(f"_at_{d}")
        )
        how = "left" if d in every else "inner"
        rows = rows.join(axis, col(d) == col(f"_{d}"), how=how)
    at = {
        d: CaseExpression(col(d).isnull(), lit(0)).otherwise(col(f"_at_{d}"))
        if d in every
        else col(f"_at_{d}")
        for d in held
    }
    rest = [x for x in rows.columns if x not in held and not x.startswith("_at_")]
    rest = [x for x in rest if x.removeprefix("_") not in held]
    placed = rows.project(*(e.alias(d) for d, e in at.items()), *map(col, rest))
    named = [col(d).isnotnull() for d in held if d in every]
    return reduce(lambda rel, e: rel.filter(e), named, placed)


def nonzero(c: Components, attr: str, names: pd.Index, sns: pd.Index) -> bool | None:
    """Whether `c`'s `attr` is non-zero for any of `names` in any of `sns`, off the record; None where only pandas can say.

    True for a non-zero stored row that names every dim other rows name: no
    row is more specific there. False where no stored row is non-zero and the
    default is 0.
    """
    source = c._source
    tupled = isinstance(names, pd.MultiIndex) or isinstance(sns, pd.MultiIndex)
    if not isinstance(source, RecordSource) or tupled or SCENARIO in source._settled:
        return None
    if attr in WRITTEN.get(c.name, ()):
        return None
    members, attributes = _record(c)
    if attr in members.columns:
        return None
    default = source.record.schema.default_for(record_input(c.name, attr), ctype=c.name)
    if attr not in attributes:
        return False if default == 0 else None
    rows, flags = attributes[attr]
    if rows.project(col("value")).types[0] not in DENSE_TYPES:
        return None
    con = _connection(source)
    axes = {
        ENTITY: Index.of(names.rename(ENTITY), con).rel,
        SNAPSHOT: Index.of(sns.rename(SNAPSHOT), con).rel,
    }
    dims = [d for d in axes if d in rows.columns]
    keyed = rows.project(
        *map(col, dims), col("value").cast(sqltypes.DOUBLE).alias("value")
    )
    held = _placed(keyed, axes, set(flags.broadcast)).filter(col("value") != lit(0))
    mixed = [d for d in dims if d in flags.varies and d in flags.broadcast]
    specific = reduce(lambda rel, d: rel.filter(col(d) > lit(0)), mixed, held)
    if specific.limit(1).fetchall():
        return True
    if mixed and held.limit(1).fetchall():
        return None
    return False if default == 0 else None


def _on_grid(
    stored: DuckDBPyRelation | None,
    labels: Mapping[str, DuckDBPyRelation],
    flags: Flags,
    default: Any,
    value: DuckDBPyType,
) -> DuckDBPyRelation:
    """One row per coordinate of `labels`: the settled row of `stored` there, `default` where none is.

    Without a default, only the settled rows: the grid is never built.
    """
    unset = default is None or (isinstance(default, float) and math.isnan(default))
    fill = lit(None if unset else default).cast(value)
    axes = (rel.project(col(d)) for d, rel in labels.items())
    grid = reduce(lambda a, b: a.cross(b), axes)
    if stored is None:
        filled = grid.project("*", fill.alias("value"))
        return filled.limit(0) if unset else filled
    if unset:
        return settle(stored, labels, flags)
    on = [col("g", d) == col("s", d) for d in labels]
    held = CaseExpression(col("s", ENTITY).isnull(), fill).otherwise(col("s", "value"))
    return (
        grid.set_alias("g")
        .join(
            settle(stored, labels, flags).set_alias("s"),
            reduce(lambda a, b: a & b, on),
            how="left",
        )
        .project(*(col("g", d) for d in labels), held.alias("value"))
    )


def _fetched(placed: DuckDBPyRelation) -> Placed:
    """Fetch the rows of `placed` into numpy, NaN for no value."""
    columns = placed.fetchnumpy()
    return {**columns, "value": np.ma.filled(columns["value"], np.nan)}


def _laid(
    placed: Placed, sizes: Mapping[str, int], default: float
) -> tuple[np.ndarray, list[str]] | None:
    """Lay placed rows over the dims some row names, `default` where no row holds, None where two rows cross.

    Returns the grid and its dims, `entity` among them. At each coordinate the
    row naming the most dims holds. Rows of two patterns neither of which
    names every dim of the other cross: which holds is for `settle` to say.

    Raises
    ------
    ValueError
        Two rows of one pattern name the same coordinate.

    """
    values = placed["value"]
    dims = [d for d in sizes if d in placed]
    if SCENARIO in dims and sizes[SCENARIO] < placed[SCENARIO].max(initial=0):
        first = placed[SCENARIO] <= sizes[SCENARIO]
        placed = {d: column[first] for d, column in placed.items()}
        values = placed["value"]
    named = {d: placed[d] > 0 for d in dims}
    axes = [d for d in sizes if d == ENTITY or (d in named and named[d].any())]
    grid = np.full([sizes[d] for d in axes], default)
    code = np.zeros(len(values), dtype=np.int8)
    for i, d in enumerate(axes):
        if d in named:
            code |= named[d].astype(np.int8) << i
    patterns = sorted(map(int, np.flatnonzero(np.bincount(code))), key=int.bit_count)
    if any(a & ~b for a, b in pairwise(patterns)):
        return None
    for pattern in patterns:
        rows = slice(None) if len(patterns) == 1 else code == pattern
        on = [i for i in range(len(axes)) if pattern >> i & 1]
        at = tuple(placed[axes[i]][rows] - 1 for i in on)
        view = np.moveaxis(grid, on, range(len(on)))
        shape = view.shape[: len(on)]
        held = values[rows]
        flat = np.ravel_multi_index(at, shape) if on else np.zeros(len(held), int)
        seen = np.zeros(int(np.prod(shape)), dtype=bool)
        seen[flat] = True
        twice = len(held) - int(seen.sum())
        if twice:
            msg = f"{twice} rows name a coordinate over {[axes[i] for i in on]} another row names"
            raise ValueError(msg)
        if len(on) == grid.ndim:
            grid.reshape(-1)[flat] = held
        else:
            view[at] = held.reshape(-1, *[1] * (grid.ndim - len(on)))
    return grid, axes
