# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""A prototype build over one flat `entity` dimension, fed by a datarecord `WorkingRecord`."""

from pypsa.optimization.flat.build import build_model
from pypsa.optimization.flat.record import SPEC, contract, flat, sources

__all__ = ["SPEC", "build_model", "contract", "flat", "sources"]
