# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Read the flat spec's data off a datarecord `WorkingRecord`, and set its results back.

The record's fragment (`datarecord.tools.mathspec.fragment`) is merged with
the flat spec, so a name the spec reads over other dimensions or another
dtype than the record holds is refused before any data moves. The data then
comes as Arrow tables (`datarecord.tools.mathspec.tables`). The record is
written under a schema that also declares the spec's subset dimensions and
results (`datarecord.tools.mathspec.widened`).
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import mathspec
from datarecord import WorkingRecord, Workspace
from datarecord.protocols import Flags
from datarecord.settle import settle
from datarecord.tools.mathspec import fragment, tables, widened
from duckdb import ColumnExpression as col
from mathspec.program import MissingBy

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pyarrow as pa
    import xarray as xr
    from datarecord.protocols import RecordLike
    from datarecord.schema import Schema
    from linopy import Model
    from mathspec.program import ParameterMissing, ParameterReading, Program
    from mathspec.spec import Spec

SPEC = Path(__file__).with_name("flat.yaml")
#: The scenario a network without scenarios is run as, as `n.optimize()` runs it.
BASE_SCENARIO = "base"
#: The subset dimensions of `entity`, each named after the flag attribute that selects it.
SUBSETS = ("committable",)


@cache
def flat() -> Spec:
    """Return the flat spec, unmerged."""
    return mathspec.to_spec(SPEC)


def contract(schema: Schema, spec: Spec | Path | Mapping[str, Any] = SPEC) -> Spec:
    """Return *spec* merged with the fragment of a record of *schema*, restricted to the names *spec* reads."""
    loaded = mathspec.to_spec(spec)
    reads = {*loaded.given.parameters, *loaded.relations}
    return mathspec.merge([fragment(schema, reads), loaded])


def working_record(source: RecordLike, program: Program, uri: str) -> WorkingRecord:
    """Write *source* at *uri* under a schema that also declares what *program* adds, and stage edits over it."""
    return WorkingRecord(Workspace.process().write(widened(source, program), uri))


def as_one_scenario(record: WorkingRecord) -> None:
    """Stage the one scenario `BASE_SCENARIO`, weighted 1, on a *record* that has none."""
    if record.dimensions["scenario"].limit(1).fetchall():
        return
    record.add("scenario", [BASE_SCENARIO])
    record.set("scenario_weight", 1.0, scenario=BASE_SCENARIO)


def as_subsets(record: WorkingRecord) -> None:
    """Stage each subset dimension the record declares: the entities whose flag of its name is true."""
    for dim in SUBSETS:
        if dim not in record.schema.dimensions:
            continue
        labels = _flagged(record, dim)
        if not labels:
            continue
        if record.schema.over(dim):
            record.add(dim, [{"entity": e} for e in labels])
            continue
        record.add(dim, labels, entity=labels)
        record.set(f"entity.{dim}", dict(zip(labels, labels, strict=True)))


def _flagged(record: WorkingRecord, flag: str) -> list[str]:
    """Return the entities whose bool attribute *flag* settles to true."""
    labels = {"entity": record.dimensions["entity"]}
    held = record.flags().get(flag, Flags(frozenset(), frozenset()))
    rows = settle(record.attributes[flag], labels, held).filter(col("value"))
    return [e for (e,) in rows.project(col("entity")).fetchall()]


def sources(
    record: WorkingRecord, spec: Spec, committable_big_m: float | None = None
) -> dict[str, pa.Table]:
    """Return the Arrow tables *spec*, merged by `contract`, reads off *record*.

    *committable_big_m* is `n.optimize()`'s keyword of that name.
    """
    as_one_scenario(record)
    as_subsets(record)
    read = tables(record, spec.program)
    if "committable_big_m" in spec.program.parameters:
        read |= committed(read, spec.program, committable_big_m)
    return read


def committed(
    read: Mapping[str, pa.Table], program: Program, big_m: float | None = None
) -> dict[str, pa.Table]:
    """Return `committable_big_m` and `p_min_pu_nonneg` of the committable entities, as `n.optimize()` derives them.

    The big M of an entity is `p_nom_max` times its largest `p_max_pu` where
    `p_nom_max` is finite and positive, else *big_m* times that `p_max_pu`.
    Without *big_m*, it is ten times the largest of the peak total `p_set`
    of the Loads and the finite positive `p_nom` and `p_nom_max` of the
    entities of the same type, or 1e6 where that is not positive.

    Raises
    ------
    ValueError
        Where *big_m* is not finite and positive.

    """
    if big_m is not None and not 0 < big_m < math.inf:
        msg = f"committable_big_m must be finite and positive, got {big_m}"
        raise ValueError(msg)
    con = duckdb.connect()
    for name, table in read.items():
        con.register(name, table)
    key = read["committable"].column_names[0]
    con.execute(
        "CREATE TABLE unit AS SELECT entity AS key, entity FROM committable"
        if key == "entity"
        else "CREATE TABLE unit AS SELECT committable AS key, entity FROM committable_entity"
    )
    hi, lo, nom_max = (
        _reading(program.parameters[n].missing)
        for n in ("p_max_pu", "p_min_pu", "p_nom_max")
    )
    con.execute(
        f"""
        CREATE TABLE pu AS
        SELECT s.scenario, u.key, u.entity, t.ctype,
            coalesce(max(coalesce(hi.p_max_pu, {hi})), 1) AS hi,
            bool_and(coalesce(lo.p_min_pu, {lo}) >= 0) AS nonneg,
            any_value(coalesce(m.p_nom_max, {nom_max})) AS nom_max
        FROM unit u JOIN entity_ctype t USING (entity)
        CROSS JOIN scenario s CROSS JOIN snapshot n
        LEFT JOIN p_max_pu hi
            ON hi.scenario = s.scenario AND hi.snapshot = n.snapshot AND hi.entity = u.entity
        LEFT JOIN p_min_pu lo
            ON lo.scenario = s.scenario AND lo.snapshot = n.snapshot AND lo.entity = u.entity
        LEFT JOIN p_nom_max m ON m.scenario = s.scenario AND m.entity = u.entity
        GROUP BY ALL
        """  # noqa: S608
    )
    con.execute(
        """
        CREATE TABLE scale AS
        WITH load AS (
            SELECT n.snapshot, coalesce(sum(p.p_set), 0) AS total
            FROM snapshot n LEFT JOIN (
                SELECT p_set.* FROM p_set JOIN entity_ctype USING (entity) WHERE ctype = 'Load'
            ) p USING (snapshot)
            GROUP BY n.snapshot
        ), rated AS (
            SELECT t.ctype,
                max(n.p_nom) FILTER (isfinite(n.p_nom) AND n.p_nom > 0) AS nom,
                max(m.p_nom_max) FILTER (isfinite(m.p_nom_max) AND m.p_nom_max > 0) AS nom_max
            FROM entity_ctype t
            LEFT JOIN p_nom n USING (entity) LEFT JOIN p_nom_max m USING (entity)
            GROUP BY t.ctype
        ), fallback AS (
            SELECT r.ctype, 10 * greatest(
                (SELECT coalesce(max(abs(total)), 0) FROM load),
                coalesce(r.nom, 0), coalesce(r.nom_max, 0)
            ) AS f
            FROM rated r
        )
        SELECT ctype, coalesce($big_m, CASE WHEN isfinite(f) AND f > 0 THEN f ELSE 1e6 END) AS v
        FROM fallback
        """,
        {"big_m": big_m},
    )
    big = con.sql(
        """
        SELECT pu.scenario, pu.key, pu.hi * CASE
            WHEN isfinite(pu.nom_max) AND pu.nom_max > 0 THEN pu.nom_max ELSE c.v
        END AS committable_big_m
        FROM pu JOIN scale c USING (ctype)
        """
    ).to_arrow_table()
    nonneg = con.sql(
        "SELECT key, bool_and(nonneg) AS p_min_pu_nonneg FROM pu GROUP BY key"
    ).to_arrow_table()
    return {
        "committable_big_m": big.rename_columns(["scenario", key, "committable_big_m"]),
        "p_min_pu_nonneg": nonneg.rename_columns([key, "p_min_pu_nonneg"]),
    }


def _reading(missing: ParameterMissing) -> str:
    """Return the SQL value a missing row reads as, by `t.ctype` where *missing* reads per component type.

    Raises
    ------
    ValueError
        Where *missing* reads per label of another relation than `entity_ctype`.

    """
    if not isinstance(missing, MissingBy):
        return _number(missing)
    if missing.by != "entity_ctype":
        msg = f"a missing row read by {missing.by!r} is not supported, only by 'entity_ctype'"
        raise ValueError(msg)
    arms = " ".join(
        f"WHEN '{label}' THEN {_number(value)}" for label, value in missing.fill.items()
    )
    return f"CASE t.ctype {arms} ELSE {_number(missing.otherwise)} END"


def _number(reading: ParameterReading) -> str:
    """Return *reading* as a SQL double, NULL where it is no number."""
    if isinstance(reading, str):
        return "NULL"
    return f"CAST('{float(reading)}' AS DOUBLE)"


def set_results(record: WorkingRecord, model: Model) -> None:
    """Set each variable's solution and each constraint's dual into *record*, under its name and over its dims."""
    for name, variable in model.variables.items():
        _set(record, name, variable.solution)
    duals = model.constraints.dual
    for name in duals.data_vars.keys() & record.schema.attributes.keys():
        if duals[name].notnull().any():
            _set(record, name, duals[name])


def _set(record: WorkingRecord, name: str, values: xr.DataArray) -> None:
    frame = values.rename("value").to_dataframe().reset_index().dropna()
    for dim in record.schema.dimensions_of(name):
        over = record.schema.over(dim)
        if over:
            frame[dim] = [dict(zip(over, t, strict=True)) for t in frame[dim]]
    record.set(name, frame[[*values.dims, "value"]])
