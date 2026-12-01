# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Components types package.

Contains all classes for specific component types. They all inherit from the Components
base class and might add additional functionality or override existing methods.
"""

from __future__ import annotations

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
from pypsa.components.types import get as get_component_type

if TYPE_CHECKING:
    from pypsa.components.components import Components

__all__ = [
    "component_class",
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

_CLASSES: dict[str, type[Components]] = {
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


def component_class(name: str) -> type[Components]:
    """Return the class of a component type.

    Parameters
    ----------
    name : str
        Name or list name of the component type, e.g. `"Link"` or `"links"`.

    Returns
    -------
    type[pypsa.Components]
        The class that `n.components` uses for this type.

    Raises
    ------
    ValueError
        If the component type has no class of its own, as a custom component type.

    Examples
    --------
    >>> pypsa.components.component_class("Link")
    <class 'pypsa.components._types.links.Links'>

    """
    ctype = get_component_type(name)
    if ctype.name not in _CLASSES:
        msg = f"Component type '{ctype.name}' has no component class."
        raise ValueError(msg)
    return _CLASSES[ctype.name]
