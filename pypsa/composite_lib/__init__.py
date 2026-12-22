# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Libraries of composite types that read external data formats.

A library binds each type of a format to a target, a composite type, a group
or an override, and to a translator that reads the format's rows into the
parameters of that target. `OGSchemas` reads Open Grid Schemas documents.

This is a prototype; see `pypsa/composite_lib/ogs/README.md`.
"""

from pypsa.composite_lib.ogs import OGSchemas

__all__ = ["OGSchemas"]
