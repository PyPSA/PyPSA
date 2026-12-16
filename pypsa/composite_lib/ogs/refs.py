# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The reference fields of OGS.

A reference in OGS is a bare integer id; the schema names its target type only
in the field's description. This table lists them: by (type, field) where a
field name means different targets, and by field name otherwise. Ids are
unique across a document, so a reference resolves by id alone; the table says
which fields are references and which target types are allowed.
"""

from __future__ import annotations

BUSES = ("ACBus", "DCBus")
REGIONS = ("Area", "LoadZone")

#: Field name -> allowed target types, for every type.
BY_FIELD: dict[str, tuple[str, ...]] = {
    "bus": BUSES,
    "arc": ("Arc",),
    "from_id": BUSES,
    "to_id": BUSES,
    "area": ("Area",),
    "load_zone": ("LoadZone",),
    "circuit": ("TransformerCircuit",),
    "remote_regulated_bus": BUSES,
    "regulated_bus": BUSES,
    "dynamic_injector": ("DynamicGenerator", "DynamicInverter"),
    "start_node": BUSES,
    "end_node": BUSES,
    "start_region": REGIONS,
    "end_region": REGIONS,
    "region": (*BUSES, *REGIONS),
    "out_of_area_load_ids": ("PowerLoad", "StandardLoad", "InterruptiblePowerLoad"),
}

#: (type, field) -> allowed target types, where they differ from `BY_FIELD`.
BY_TYPE_FIELD: dict[tuple[str, str], tuple[str, ...]] = {}


def target_types(t: str, field: str) -> tuple[str, ...] | None:
    """Return the types a field of a type refers to, or None if it is no reference."""
    return BY_TYPE_FIELD.get((t, field), BY_FIELD.get(field))
