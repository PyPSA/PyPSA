# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build the flat spec into a linopy model, its data read off a record."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mathspec
from linopy import Model

from pypsa.optimization.flat.record import SPEC, contract, sources, working_record

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from datarecord import WorkingRecord
    from mathspec.spec import Spec

    from pypsa import Network


def open_network(
    n: Network, uri: str, spec: Spec | Path | Mapping[str, Any] = SPEC
) -> WorkingRecord:
    """Write *n* as a record at *uri*, its schema widened by *spec*, and stage edits over it."""
    return working_record(n.to_datarecord(), mathspec.to_spec(spec).program, uri)


def build_model(
    record: WorkingRecord,
    spec: Spec | Path | Mapping[str, Any] = SPEC,
    committable_big_m: float | None = None,
    **model_kwargs: Any,
) -> Model:
    """Build the flat spec's model of *record*; *committable_big_m* as `n.optimize()` takes it."""
    merged = contract(record.schema, spec)
    read = sources(record, merged, committable_big_m)
    return Model.from_spec(merged, read, **model_kwargs)
