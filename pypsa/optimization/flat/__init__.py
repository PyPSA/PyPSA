# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""A prototype build over one flat `entity` dimension, fed by a datarecord `WorkingRecord`."""

from pypsa.optimization.flat.build import build_model, open_network
from pypsa.optimization.flat.record import (
    SPEC,
    contract,
    flat,
    set_results,
    sources,
)

__all__ = [
    "SPEC",
    "build_model",
    "contract",
    "flat",
    "open_network",
    "set_results",
    "sources",
]
