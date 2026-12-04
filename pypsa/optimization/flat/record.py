# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Read the flat spec's data off a datarecord `WorkingRecord`.

The record's fragment (`datarecord.tools.mathspec.fragment`) is merged with
the flat spec, so a name the spec reads over other dimensions or another
dtype than the record holds is refused before any data moves. The data then
comes as Arrow tables (`datarecord.tools.mathspec.tables`).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mathspec
from datarecord.tools.mathspec import fragment, tables

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pyarrow as pa
    from datarecord import WorkingRecord
    from datarecord.schema import Schema
    from mathspec.spec import Spec

SPEC = Path(__file__).with_name("flat.yaml")
#: The scenario a network without scenarios is run as, as `n.optimize()` runs it.
BASE_SCENARIO = "base"


@cache
def flat() -> Spec:
    """Return the flat spec, unmerged."""
    return mathspec.to_spec(SPEC)


def contract(schema: Schema, spec: Spec | Path | Mapping[str, Any] = SPEC) -> Spec:
    """Return *spec* merged with the fragment of a record of *schema*, restricted to the names *spec* reads."""
    loaded = mathspec.to_spec(spec)
    reads = {*loaded.given.parameters, *loaded.relations}
    return mathspec.merge([fragment(schema, reads), loaded])


def as_one_scenario(record: WorkingRecord) -> None:
    """Stage the one scenario `BASE_SCENARIO`, weighted 1, on a *record* that has none."""
    if record.dimensions["scenario"].limit(1).fetchall():
        return
    record.add("scenario", [BASE_SCENARIO])
    record.set("scenario_weight", 1.0, scenario=BASE_SCENARIO)


def sources(record: WorkingRecord, spec: Spec) -> dict[str, pa.Table]:
    """Return the Arrow tables *spec*, merged by `contract`, reads off *record*."""
    as_one_scenario(record)
    return tables(record, spec.program)
