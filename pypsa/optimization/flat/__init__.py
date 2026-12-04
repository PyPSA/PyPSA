# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""A prototype build over one flat `entity` dimension, fed by a datarecord record."""

from pypsa.optimization.flat.build import SPEC, build_model, program
from pypsa.optimization.flat.record import RecordSources

__all__ = ["SPEC", "RecordSources", "build_model", "program"]
