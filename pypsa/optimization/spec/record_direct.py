# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Experiment: hand plain attribute reads of a record-backed network to linopy as DuckDB relations."""

from __future__ import annotations

import contextlib
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd

from pypsa.network.io.datarecord.lazy import RecordSource
from pypsa.optimization.spec import build
from pypsa.optimization.spec.sources import BASE_SCENARIO, has_attribute

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection, DuckDBPyRelation

    from pypsa.components.components import Components
    from pypsa.optimization.spec.sources import NetworkSources

DEPENDENT = frozenset({"x_pu", "r_pu", "g_pu", "b_pu", "x_pu_eff", "r_pu_eff"})
SQL_TYPES = {"bool": "BOOLEAN", "float": "DOUBLE", "int": "BIGINT", "str": "VARCHAR"}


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
        self._tables: dict[str, str] = {}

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
        return None

    def relation(self, name: str) -> DuckDBPyRelation:
        """Return parameter `name` as a relation over its declared dims."""
        s = self.inner
        c = cast("Components", s._component(name))
        attr = name.removeprefix(f"{c.name}_")
        source: RecordSource = c._source
        con = source._con
        dims = s.declared(name)
        declared = s.spec.parameters[name]
        stored = source._attributes(c.name)[1].get(attr)
        value_type = SQL_TYPES.get(declared.dtype, "DOUBLE")

        grid = {
            c.name: self._table(con, c.name, s.coords(c.name), entity=s.coords(c.name))
        }
        if "scenario" in dims:
            scenarios = self._scenarios()
            grid["scenario"] = self._table(con, "scenario", scenarios, _rsc=scenarios)
        if "snapshot" in dims:
            grid["snapshot"] = self._table(
                con, "snapshot", s.snapshots, **_record_snapshots(s.network_index)
            )

        default = _default(c, attr)
        dense = declared.missing == "refused" or not _isnan(default)
        picked = self._picked(con, c.name, dims, stored, grid)
        keys = ", ".join(_quote(d) for d in dims)
        if not dense:
            return picked.project(
                f"{keys}, CAST(value AS {value_type}) AS {_quote(name)}"
            )
        literal = _literal(default)
        cells = " CROSS JOIN ".join(grid.values())
        picked_table = f"picked_{id(picked)}"
        con.register(picked_table, picked)
        query = (
            f"SELECT {keys}, coalesce(CAST(p.value AS {value_type}), CAST({literal} AS {value_type})) AS {_quote(name)} "  # noqa: S608
            f"FROM (SELECT {keys} FROM {cells}) g LEFT JOIN {picked_table} p USING ({keys})"
        )
        return con.sql(query)

    def _scenarios(self) -> pd.Index:
        s = self.inner
        return s.scenarios if s.n.has_scenarios else pd.Index([BASE_SCENARIO])

    def _table(
        self,
        con: DuckDBPyConnection,
        dim: str,
        labels: pd.Index,
        **record: Any,
    ) -> str:
        """Register the build's labels of `dim`, each beside the record's label of it, and return the table name."""
        if dim not in self._tables:
            table = f"labels_{len(self._tables)}_{id(self)}"
            columns = {k: np.asarray(v) for k, v in record.items()}
            con.register(table, pd.DataFrame({dim: np.asarray(labels), **columns}))
            self._tables[dim] = table
        return self._tables[dim]

    def _picked(
        self,
        con: DuckDBPyConnection,
        unit: str,
        dims: tuple[str, ...],
        stored: tuple[DuckDBPyRelation, Any] | None,
        grid: dict[str, str],
    ) -> DuckDBPyRelation:
        """Return the stored rows of the build's units over the build's labels, the most specific row per cell."""
        keys = ", ".join(_quote(d) for d in dims)
        if stored is None:
            cells = " CROSS JOIN ".join(grid.values())
            return con.sql(f"SELECT {keys}, NULL::DOUBLE AS value FROM {cells} LIMIT 0")  # noqa: S608
        rows = stored[0]
        have = set(rows.columns)
        table = f"stored_{id(rows)}"
        con.register(table, rows)
        scenario = "r.scenario" if "scenario" in have else "NULL"
        snapshot = "r.snapshot" if "snapshot" in have else "NULL"
        joins = [f"JOIN {grid[unit]} u ON r.entity = u.entity"]
        where = ["r.value IS NOT NULL"]
        if "breakpoint" in have:
            where.append("r.breakpoint IS NULL")
        select = [f"u.{_quote(unit)}"]
        if "scenario" in grid:
            joins.append(
                f"JOIN {grid['scenario']} sc ON {scenario} IS NULL OR {scenario} = sc._rsc"
            )
            select.append("sc.scenario")
        else:
            first = self._scenarios()[0]
            where.append(f"({scenario} IS NULL OR {scenario} = {_literal(first)})")
        if "snapshot" in grid:
            same = (
                f"{snapshot}.period = t._rp AND {snapshot}.timestep = t._rt"
                if isinstance(self.inner.network_index, pd.MultiIndex)
                else f"{snapshot} = t._rs"
            )
            joins.append(f"JOIN {grid['snapshot']} t ON {snapshot} IS NULL OR ({same})")
            select.append("t.snapshot")
        else:
            where.append(f"{snapshot} IS NULL")
        specific = f"(({scenario}) IS NOT NULL)::INT + (({snapshot}) IS NOT NULL)::INT"
        query = (
            f"SELECT * EXCLUDE (_rank) FROM (SELECT {', '.join(select)}, r.value, "  # noqa: S608
            f"row_number() OVER (PARTITION BY {', '.join(select)} ORDER BY {specific} DESC) AS _rank "
            f"FROM {table} r {' '.join(joins)} WHERE {' AND '.join(where)}) WHERE _rank = 1"
        )
        return con.sql(query).project(f"{keys}, value")


def _record_snapshots(index: pd.Index) -> dict[str, Any]:
    """Return the record's label of each build snapshot: its timestamp, or its period and timestep."""
    if isinstance(index, pd.MultiIndex):
        return {"_rp": index.get_level_values(0), "_rt": index.get_level_values(-1)}
    return {"_rs": index}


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


@contextlib.contextmanager
def direct_reads(*, relations: bool = True) -> Iterator[Reads]:
    """Within the block, every spec build numbers its snapshots and hands its plain attribute reads of record-backed components to linopy as relations.

    The build labels its snapshots by position; `relabel` gives the model the
    network's labels afterwards. With `relations` off, it only numbers them.
    """
    model = build.Model
    reads = Reads()

    class _Model:
        @staticmethod
        def from_spec(spec: Any, sources: NetworkSources, **kwargs: Any) -> Any:
            sources.__dict__["snapshots"] = positions(len(sources.model_index))
            direct = DirectSources(sources, reads, relations=relations)
            return model.from_spec(spec, direct, **kwargs)

    build.Model = _Model
    try:
        yield reads
    finally:
        build.Model = model
