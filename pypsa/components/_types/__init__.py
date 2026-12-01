# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Components types package.

Contains all classes for specific component types. They all inherit from the Components
base class and might add additional functionality or override existing methods.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from pypsa.components._types.buses import Buses
from pypsa.components._types.carriers import Carriers
from pypsa.components._types.generators import Generators
from pypsa.components._types.global_constraints import GlobalConstraints
from pypsa.components._types.line_types import LineTypes
from pypsa.components._types.lines import Lines
from pypsa.components._types.links import Links
from pypsa.components._types.loads import Loads
from pypsa.components._types.processes import Processes
from pypsa.components._types.shapes import Shapes
from pypsa.components._types.shunt_impedances import ShuntImpedances
from pypsa.components._types.storage_units import StorageUnits
from pypsa.components._types.stores import Stores
from pypsa.components._types.sub_networks import SubNetworks
from pypsa.components._types.transformer_types import TransformerTypes
from pypsa.components._types.transformers import Transformers

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pypsa.components.components import Components

__all__ = [
    "COMPONENT_CLASSES",
    "Buses",
    "Carriers",
    "Generators",
    "GlobalConstraints",
    "LineTypes",
    "Lines",
    "Links",
    "Loads",
    "Processes",
    "Shapes",
    "ShuntImpedances",
    "StorageUnits",
    "SubNetworks",
    "Stores",
    "TransformerTypes",
    "Transformers",
]

COMPONENT_CLASSES: Mapping[str, type[Components]] = MappingProxyType(
    {
        "Bus": Buses,
        "Carrier": Carriers,
        "Generator": Generators,
        "GlobalConstraint": GlobalConstraints,
        "Line": Lines,
        "LineType": LineTypes,
        "Link": Links,
        "Load": Loads,
        "Process": Processes,
        "Shape": Shapes,
        "ShuntImpedance": ShuntImpedances,
        "StorageUnit": StorageUnits,
        "Store": Stores,
        "SubNetwork": SubNetworks,
        "Transformer": Transformers,
        "TransformerType": TransformerTypes,
    }
)
"""The class of each default component type, keyed by its name, e.g. `"Link"`.

Read-only. A custom component type has no entry.

Examples
--------
>>> pypsa.components.COMPONENT_CLASSES["Link"]
<class 'pypsa.components._types.links.Links'>
"""
