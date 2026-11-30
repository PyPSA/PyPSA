# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Experiment: hand plain attribute reads of a record-backed network to linopy as DuckDB relations."""

from __future__ import annotations

import contextlib
import itertools
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa

from pypsa import consistency
from pypsa._options import options
from pypsa.components.components import _UNREAD
from pypsa.network.io.datarecord.lazy import RecordSource
from pypsa.optimization.spec import build
from pypsa.optimization.spec.sources import BASE_SCENARIO, has_attribute

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection, DuckDBPyRelation

    from pypsa import Network
    from pypsa.components.components import Components
    from pypsa.optimization.spec.sources import NetworkSources

DEPENDENT = frozenset({"x_pu", "r_pu", "g_pu", "b_pu", "x_pu_eff", "r_pu_eff"})
SQL_TYPES = {"bool": "BOOLEAN", "float": "DOUBLE", "int": "BIGINT", "str": "VARCHAR"}
_names = itertools.count()


@dataclass(frozen=True)
class Axis:
    """A dim of the build registered in DuckDB: its labels beside the record's label of each, and how a record row joins it."""

    dim: str
    table: str
    on: str


def axis(
    con: DuckDBPyConnection,
    dim: str,
    labels: pd.Index,
    record: Mapping[str, Any],
    on: str,
) -> Axis:
    """Register `labels` of `dim` with the record's label columns `record`; `on` joins a record row `r` to the table `a`."""
    table = f"axis_{next(_names)}"
    columns = {dim: _arrow(labels).dictionary_encode()}
    columns |= {k: _arrow(v) for k, v in record.items()}
    con.register(table, pa.table(columns))
    return Axis(dim, table, on)


def _arrow(values: Any) -> pa.Array:
    """Return `values` as a plain Arrow array, strings unencoded."""
    index = pd.Index(values)
    if index.dtype == object and pd.api.types.infer_dtype(index) == "string":
        return pa.array(index.to_numpy(), type=pa.string())
    return pa.array(index.to_numpy())


def unit_axis(con: DuckDBPyConnection, unit: str, names: pd.Index) -> Axis:
    """Return the units of a type as an axis, matched by entity name."""
    return axis(con, unit, names, {"_entity": names}, "r._entity = a._entity")


def scenario_axis(con: DuckDBPyConnection, n: Network) -> Axis:
    """Return the build's scenarios as an axis; a network without them has one, `BASE_SCENARIO`."""
    labels = scenario_labels(n)
    return axis(
        con, "scenario", labels, {"_scenario": labels}, "r._scenario = a._scenario"
    )


def snapshot_axis(
    con: DuckDBPyConnection, labels: pd.Index, network_index: pd.Index
) -> Axis:
    """Return the build's snapshots as an axis, matched by timestamp, or by period and timestep."""
    if isinstance(network_index, pd.MultiIndex):
        record = {
            "_period": network_index.get_level_values(0),
            "_timestep": network_index.get_level_values(-1),
        }
        on = "r._snapshot.period = a._period AND r._snapshot.timestep = a._timestep"
    else:
        record = {"_snapshot": network_index}
        on = "r._snapshot = a._snapshot"
    return axis(con, "snapshot", labels, record, on)


def scenario_labels(n: Network) -> pd.Index:
    """Return the scenario labels of the build, `BASE_SCENARIO` for a network without scenarios."""
    return pd.Index(n.scenarios) if n.has_scenarios else pd.Index([BASE_SCENARIO])


def settled(
    con: DuckDBPyConnection,
    rows: DuckDBPyRelation | None,
    axes: list[Axis],
    first_scenario: Any,
) -> DuckDBPyRelation:
    """Return the stored rows over `axes`, the most specific row per cell: a NULL scenario or snapshot holds for all.

    A row of an entity outside the first axis, the units, is dropped. Without a
    scenario axis it keeps the first scenario's rows; without a snapshot axis,
    the static rows. Each axis joins by equality, a NULL row by a cross join.
    """
    keys = ", ".join(_quote(a.dim) for a in axes)
    if rows is None:
        cells = " CROSS JOIN ".join(a.table for a in axes)
        return con.sql(f"SELECT {keys}, NULL::DOUBLE AS value FROM {cells} LIMIT 0")  # noqa: S608
    table = f"rows_{next(_names)}"
    con.register(table, rows)
    have = set(rows.columns)
    dims = {a.dim for a in axes}
    held = [d for d in ("scenario", "snapshot") if d in have]
    where = ["TRUE"]
    if "breakpoint" in have:
        where.append("breakpoint IS NULL")
    if "scenario" in held and "scenario" not in dims:
        where.append(f"(scenario IS NULL OR scenario = {_literal(first_scenario)})")
    if "snapshot" in held and "snapshot" not in dims:
        where.append("snapshot IS NULL")
    columns = ", ".join(f"{d} AS _{d}" for d in ["entity", *held])
    rel = f"SELECT {columns}, value AS _value, 0 AS _spec FROM {table} WHERE {' AND '.join(where)}"  # noqa: S608
    for a in axes:
        label = f"a.{_quote(a.dim)}"
        on = a.on.replace("r.", "c.").replace("a.", "a.")
        if a.dim in held:
            rel = (
                f"SELECT c.* REPLACE (c._spec + 1 AS _spec), {label} FROM ({rel}) c JOIN {a.table} a ON {on} "  # noqa: S608
                f"UNION ALL SELECT c.*, {label} FROM ({rel}) c CROSS JOIN {a.table} a WHERE c._{a.dim} IS NULL"
            )
        elif a.dim in ("scenario", "snapshot"):
            rel = f"SELECT c.*, {label} FROM ({rel}) c CROSS JOIN {a.table} a"  # noqa: S608
        else:
            rel = f"SELECT c.*, {label} FROM ({rel}) c JOIN {a.table} a ON {on}"  # noqa: S608
    query = (
        f"SELECT {keys}, _value AS value FROM (SELECT *, row_number() OVER "  # noqa: S608
        f"(PARTITION BY {keys} ORDER BY _spec DESC) AS _rank FROM ({rel})) WHERE _rank = 1"
    )
    return con.sql(query)


def dense(
    con: DuckDBPyConnection,
    picked: DuckDBPyRelation,
    axes: list[Axis],
    default: Any,
    value_type: str,
    name: str,
) -> DuckDBPyRelation:
    """Return `picked` over every cell of `axes`, `default` where no row holds one; a row with a NULL value is a stored NaN."""
    keys = ", ".join(_quote(a.dim) for a in axes)
    cells = " CROSS JOIN ".join(a.table for a in axes)
    table = f"picked_{next(_names)}"
    con.register(table, picked)
    value = (
        f"CASE WHEN p._held IS NULL THEN CAST({_literal(default)} AS {value_type}) "
        f"ELSE {_stored_value('p.value', value_type)} END"
    )
    return con.sql(
        f"SELECT {keys}, {value} AS {_quote(name)} "  # noqa: S608
        f"FROM (SELECT {keys} FROM {cells}) g "
        f"LEFT JOIN (SELECT *, TRUE AS _held FROM {table}) p USING ({keys})"
    )


def _stored_value(column: str, value_type: str) -> str:
    """Return SQL for a stored value in `value_type`, a NULL float as NaN."""
    if value_type == "DOUBLE":
        return f"coalesce(CAST({column} AS DOUBLE), 'NaN'::DOUBLE)"
    return f"CAST({column} AS {value_type})"


def _series(c: Components, attr: str) -> bool:
    """Whether the record holds rows of `attr` of `c` that vary over snapshots."""
    carried = cast("RecordSource", c._source)._attributes(c.name)[1].get(attr)
    return carried is not None and "snapshot" in carried[1].varies


def stored(c: Components, attr: str) -> DuckDBPyRelation | None:
    """Return the record's long rows of `attr` of `c`, None where it holds none."""
    carried = cast("RecordSource", c._source)._attributes(c.name)[1].get(attr)
    return None if carried is None else carried[0]


@dataclass
class Reads:
    """What a build read: keys handed over as relations, keys read through pandas and why."""

    relations: list[str] = field(default_factory=list)
    pandas: dict[str, str] = field(default_factory=dict)
    sources: list[NetworkSources] = field(default_factory=list)

    def reasons(self) -> Counter[str]:
        """Count the keys read through pandas by reason."""
        return Counter(self.pandas.values())

    def shadowed(self) -> list[str]:
        """Return the keys handed over as relations that the build also derived through pandas."""
        derived = {k for s in self.sources for k in s._derived}
        return [k for k in self.relations if k in derived]


class DirectSources(Mapping[str, Any]):
    """`NetworkSources` with each plain attribute read of a record-backed component as a DuckDB relation.

    A relation has one column per declared dim, named after it, and a value
    column named after the parameter. Every other key is read off `inner`.
    """

    def __init__(
        self, inner: NetworkSources, reads: Reads, *, relations: bool = True
    ) -> None:
        """Wrap `inner`, logging each read into `reads`; with `relations` off, hand every key over as `inner` derives it."""
        self.inner = inner
        self.reads = reads
        self.relations = relations
        reads.sources.append(inner)
        self._axes: dict[str, Axis] = {}

    def __iter__(self) -> Iterator[str]:
        """Iterate the declared names."""
        return iter(self.inner)

    def __len__(self) -> int:
        """Count the declared names."""
        return len(self.inner)

    def __contains__(self, name: object) -> bool:
        """Whether the spec declares `name`."""
        return name in self.inner

    def __getitem__(self, name: str) -> Any:
        """Return `name` as a relation where the record serves it, else as `inner` derives it."""
        reason = self.refusal(name)
        if reason is not None:
            self.reads.pandas.setdefault(name, reason)
            return self.inner[name]
        self.reads.relations.append(name)
        return self.relation(name)

    def refusal(self, name: str) -> str | None:
        """Why `name` is read through pandas, None for a plain read the record serves."""
        s = self.inner
        if not self.relations:
            return "relations off"
        if name not in s.spec.parameters:
            return "dimension or relation"
        if name in s._providers:
            return "@source"
        c = s._component(name)
        if c is None:
            return "no component"
        attr = name.removeprefix(f"{c.name}_")
        if not has_attribute(c, attr):
            return "filled: component lacks the attribute"
        if s._unpopulated(name):
            return "filled: a dim has no label"
        if not isinstance(c._source, RecordSource):
            return "component not read from a record"
        if attr in DEPENDENT:
            return "computed by calculate_dependent_values"
        if attr not in c.defaults.index:
            return "attribute outside the registry"
        if "snapshot" in s.declared(name) and not _series(c, attr):
            return "no series in the record: a broadcast array is cheaper"
        return None

    def relation(self, name: str) -> DuckDBPyRelation:
        """Return parameter `name` as a relation over its declared dims."""
        s = self.inner
        c = cast("Components", s._component(name))
        attr = name.removeprefix(f"{c.name}_")
        con = cast("RecordSource", c._source)._con
        declared = s.spec.parameters[name]
        axes = [self._axis(con, d) for d in s.declared(name)]
        picked = settled(con, stored(c, attr), axes, scenario_labels(s.n)[0])
        value_type = SQL_TYPES.get(declared.dtype, "DOUBLE")
        default = _default(c, attr)
        if declared.missing == "refused" or not _isnan(default):
            rel = dense(con, picked, axes, default, value_type, name)
        else:
            keys = ", ".join(_quote(a.dim) for a in axes)
            value = _stored_value("value", value_type)
            rel = picked.project(f"{keys}, {value} AS {_quote(name)}")
        if declared.missing != "absent":
            return rel
        held = f"{_quote(name)} IS NOT NULL"
        if value_type == "DOUBLE":
            held += f" AND NOT isnan({_quote(name)})"
        return rel.filter(held)

    def _axis(self, con: DuckDBPyConnection, dim: str) -> Axis:
        if dim not in self._axes:
            s = self.inner
            if dim == "scenario":
                self._axes[dim] = scenario_axis(con, s.n)
            elif dim == "snapshot":
                self._axes[dim] = snapshot_axis(con, s.snapshots, s.network_index)
            else:
                self._axes[dim] = unit_axis(con, dim, s.coords(dim))
        return self._axes[dim]


def _unread(c: Components) -> bool:
    """Whether `c` is read from a record and none of its series is loaded yet."""
    if not isinstance(c._source, RecordSource):
        return False
    return c._dynamic is _UNREAD or not dict.keys(c._dynamic)


def _check_time_series(
    original: Callable[..., None], n: Network, c: Components, strict: bool = False
) -> None:
    """Skip the alignment check of series still in the record: `RecordSource.dynamic` lays them over the static index and the snapshots."""
    if not _unread(c):
        original(n, c, strict)


def _check_time_series_power_attributes(
    original: Callable[..., None], n: Network, c: Components, strict: bool = False
) -> None:
    """Check the operational limits of series still in the record in DuckDB, as the original does in pandas."""
    if not _unread(c):
        original(n, c, strict)
        return
    if c.name not in n.all_components - {"TransformerType"}:
        return
    varying = c.defaults.query("varying").index.intersection(["p_max_pu", "e_max_pu"])
    if not len(varying):
        return
    stem = varying[0][0]
    con = cast("RecordSource", c._source)._con
    labels = pd.Index(np.arange(len(n.snapshots)).astype(str), dtype=object)
    axes = [
        unit_axis(con, "name", c._static_names()),
        snapshot_axis(con, labels, n.snapshots),
    ]
    if n.has_scenarios:
        axes.insert(0, scenario_axis(con, n))
    first = scenario_labels(n)[0]
    limits = {
        bound: dense(
            con,
            settled(con, stored(c, f"{stem}_{bound}_pu"), axes, first),
            axes,
            _default(c, f"{stem}_{bound}_pu"),
            "DOUBLE",
            "value",
        )
        for bound in ("max", "min")
    }
    element = "(scenario, name)" if n.has_scenarios else "name"
    for bound, rel in limits.items():
        for test, what in (("isnan", "NaN"), ("isinf", "infinite")):
            for col, snapshots in _flagged(rel, f"{test}(value)", element):
                consistency._log_or_raise(
                    strict,
                    f"The attribute %s_{bound}_pu of element %s of %s has {what}"
                    " values for the following snapshots:\n%s",
                    stem,
                    col,
                    c.list_name,
                    n.snapshots[snapshots],
                )
    keys = ", ".join(_quote(a.dim) for a in axes)
    tol = options.params.consistency.numerical_tolerance
    hi, lo = (f"limits_{next(_names)}" for _ in range(2))
    con.register(hi, limits["max"])
    con.register(lo, limits["min"])
    both = con.sql(
        f"SELECT {keys}, hi.value - lo.value AS value FROM {hi} hi JOIN {lo} lo USING ({keys})"  # noqa: S608
    )
    for col, snapshots in _flagged(both, f"value < {-tol!r}", element):
        consistency._log_or_raise(
            strict,
            "The element %s of %s has a smaller maximum than minimum operational"
            " limit which can lead to infeasibility for the following snapshots:\n%s",
            col,
            c.list_name,
            n.snapshots[snapshots],
        )


def _check_nans_for_component_default_attrs(
    original: Callable[..., None], n: Network, c: Components, strict: bool = False
) -> None:
    """Check the static data in pandas and the series still in the record in DuckDB for NaN where the default is not."""
    if not _unread(c):
        original(n, c, strict)
        return
    default = c.defaults["default"]
    attrs = c.defaults[default.notna() & default.ne("")].index
    static = c.static[list(set(c.static.columns).intersection(attrs))]
    if (isna := static.isna().any()).any():
        consistency._log_or_raise(
            strict,
            "Encountered nan's in static data for columns %s of component '%s'.",
            static.columns[isna].to_list(),
            c.name,
        )
    names = c._static_names()
    for attr in c.defaults.index[c.defaults.varying].intersection(attrs):
        rows = stored(c, attr)
        if rows is None or "snapshot" not in rows.columns:
            continue
        bad = (
            rows.filter("snapshot IS NOT NULL AND (value IS NULL OR isnan(value))")
            .project("entity")
            .distinct()
            .fetchnumpy()["entity"]
        )
        bad = [e for e in names if e in set(bad)]
        if bad:
            consistency._log_or_raise(
                strict,
                "Encountered nan's in varying data '%s' for columns %s of component '%s'.",
                attr,
                bad,
                c.name,
            )


class _MaxOfSeries:
    """Stand-in for `c.dynamic` in `check_generators`: `p_min_pu` as one row, each unit's maximum over its stored series."""

    def __init__(self, c: Components) -> None:
        names = c._static_names()
        rows = stored(c, "p_min_pu")
        if rows is None or "snapshot" not in rows.columns:
            self.p_min_pu = pd.DataFrame(columns=names[:0], dtype=float)
            return
        found = (
            rows.filter("snapshot IS NOT NULL")
            .aggregate("entity, max(value) AS value", "entity")
            .fetchdf()
            .set_index("entity")["value"]
        )
        found = found.reindex(names[names.isin(found.index)])
        self.p_min_pu = found.to_frame().T


class _Proxy:
    """A component whose `dynamic` is replaced, everything else read off the component."""

    def __init__(self, c: Components, dynamic: Any) -> None:
        self._c = c
        self.dynamic = dynamic

    def __getattr__(self, name: str) -> Any:
        return getattr(self._c, name)


def _check_generators(
    original: Callable[..., None], c: Components, strict: bool = False
) -> None:
    """Run the original check with the series maximum of `p_min_pu` read in DuckDB."""
    if c.name != "Generator" or not _unread(c):
        original(c, strict)
        return
    original(_Proxy(c, _MaxOfSeries(c)), strict)


def _flagged(
    rel: DuckDBPyRelation, condition: str, element: str
) -> list[tuple[Any, np.ndarray]]:
    """Return each element with a cell where `condition` holds, with the positions of those snapshots."""
    found = rel.filter(condition).fetchdf()
    if found.empty:
        return []
    found["position"] = found["snapshot"].astype(int)
    keys = ["scenario", "name"] if element.startswith("(") else ["name"]
    return [
        (key[0] if len(key) == 1 else key, np.sort(group["position"].to_numpy()))
        for key, group in found.groupby(keys, sort=False)
    ]


def positions(n_snapshots: int) -> pd.Index:
    """Return the snapshot labels of a build that numbers its snapshots, as strings so linopy matches them."""
    return pd.Index(np.arange(n_snapshots).astype(str), dtype=object)


def _default(c: Components, attr: str) -> Any:
    value = c.defaults.at[attr, "default"]
    dtype = c.defaults.at[attr, "dtype"]
    if dtype is bool or str(dtype) == "bool":
        return bool(value)
    if isinstance(value, str):
        return value
    return float(value)


def _isnan(value: Any) -> bool:
    return isinstance(value, float) and np.isnan(value)


def _literal(value: Any) -> str:
    if isinstance(value, bool | np.bool_):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if np.isnan(value):
        return "NULL"
    if np.isinf(value):
        return "'inf'::DOUBLE" if value > 0 else "'-inf'::DOUBLE"
    return repr(float(value))


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


CHECKS = {
    "check_time_series": _check_time_series,
    "check_time_series_power_attributes": _check_time_series_power_attributes,
    "check_nans_for_component_default_attrs": _check_nans_for_component_default_attrs,
    "check_generators": _check_generators,
}


@contextlib.contextmanager
def direct_reads(*, relations: bool = True, checks: bool = True) -> Iterator[Reads]:
    """Within the block, every spec build numbers its snapshots and hands its plain attribute reads of record-backed components to linopy as relations.

    The build labels its snapshots by position; `relabel` gives the model the
    network's labels afterwards. With `relations` off, it only numbers them.
    With `checks`, the consistency check reads series still in a record in
    DuckDB, not through pandas.
    """
    model = build.Model
    reads = Reads()

    class _Model:
        @staticmethod
        def from_spec(spec: Any, sources: NetworkSources, **kwargs: Any) -> Any:
            sources.__dict__["snapshots"] = positions(len(sources.model_index))
            direct = DirectSources(sources, reads, relations=relations)
            return model.from_spec(spec, direct, **kwargs)

    originals = {k: getattr(consistency, k) for k in CHECKS}
    build.Model = _Model
    if checks:
        for k, check in CHECKS.items():
            setattr(consistency, k, _bound(check, originals[k]))
    try:
        yield reads
    finally:
        build.Model = model
        for k, original in originals.items():
            setattr(consistency, k, original)


def _bound(
    check: Callable[..., None], original: Callable[..., None]
) -> Callable[..., None]:
    def run(*args: Any) -> None:
        check(original, *args)

    return run
