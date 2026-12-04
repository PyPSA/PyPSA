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

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mathspec
from datarecord import WorkingRecord, Workspace
from datarecord.protocols import Flags
from datarecord.settle import settle
from datarecord.tools.mathspec import fragment, tables, widened
from duckdb import ColumnExpression as col

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pyarrow as pa
    import xarray as xr
    from datarecord.protocols import RecordLike
    from datarecord.schema import Schema
    from linopy import Model
    from mathspec.program import Program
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
    """Stage each subset dimension the record declares: the entities whose flag of its name is true.

    Raises
    ------
    NotImplementedError
        For an entity that is committable and has an extendable `p_nom`,
        whose status times its capacity needs a big-M formulation.

    """
    for dim in SUBSETS:
        if dim not in record.schema.dimensions:
            continue
        labels = _flagged(record, dim)
        extendable = sorted(set(labels) & set(_flagged(record, "p_nom_extendable")))
        if dim == "committable" and extendable:
            msg = f"{extendable} are committable and extendable, which needs a big-M formulation"
            raise NotImplementedError(msg)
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


def sources(record: WorkingRecord, spec: Spec) -> dict[str, pa.Table]:
    """Return the Arrow tables *spec*, merged by `contract`, reads off *record*."""
    as_one_scenario(record)
    as_subsets(record)
    return tables(record, spec.program)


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
