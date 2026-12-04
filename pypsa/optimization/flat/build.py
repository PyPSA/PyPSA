# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build the flat spec into a linopy model, its data read off a record."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mathspec
from linopy import Model

from pypsa.optimization.flat.record import RecordSources

if TYPE_CHECKING:
    from datarecord.protocols import RecordLike
    from mathspec import program as ms

    from pypsa import Network

SPEC = Path(__file__).with_name("flat.yaml")


@cache
def program() -> ms.Program:
    """Return the flat spec, lowered."""
    return mathspec.to_spec(SPEC).program


def build_model(source: Network | RecordLike, **model_kwargs: Any) -> Model:
    """Build the flat spec's model of *source*, a network read through its record or a record."""
    record = source.to_datarecord() if hasattr(source, "to_datarecord") else source
    return Model.from_spec(SPEC, RecordSources(record, program()), **model_kwargs)
