# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build the flat spec into a linopy model, its data read off a record."""

from __future__ import annotations

import tempfile
from typing import TYPE_CHECKING, Any

from datarecord import WorkingRecord, Workspace
from linopy import Model

from pypsa.optimization.flat.record import SPEC, contract, sources

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mathspec.spec import Spec

    from pypsa import Network


def build_model(
    source: Network | WorkingRecord,
    spec: Spec | Path | Mapping[str, Any] = SPEC,
    **model_kwargs: Any,
) -> Model:
    """Build the flat spec's model of *source*: a network, written as a record and staged over, or a `WorkingRecord`."""
    if isinstance(source, WorkingRecord):
        return _build(source, spec, model_kwargs)
    with tempfile.TemporaryDirectory() as root:
        record = Workspace.process().write(source.to_datarecord(), f"{root}/record")
        return _build(WorkingRecord(record), spec, model_kwargs)


def _build(
    record: WorkingRecord,
    spec: Spec | Path | Mapping[str, Any],
    model_kwargs: dict[str, Any],
) -> Model:
    merged = contract(record.schema, spec)
    return Model.from_spec(merged, sources(record, merged), **model_kwargs)
