# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Legacy functionality which is kept for backwards compatibility."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pypsa.common import UnexpectedError
from pypsa.components._types import COMPONENT_CLASSES
from pypsa.components.types import get as get_component_type

if TYPE_CHECKING:
    import pandas as pd

    from pypsa import Network
    from pypsa.definitions.components import ComponentType
    from pypsa.definitions.structures import Dict

# Legacy Component Class
# -----------------------------------


class Component:
    """Legacy component class.

    Allows to keep functionallity of previous dataclass/ named tuple and wraps
    around new structure.

    !!! warning
        This class is deprecated and should not be used anymore.
    """

    # ruff: noqa: D102
    def __new__(
        cls,
        name: str | None = None,
        ctype: ComponentType | None = None,
        *,
        n: Network,
        static: pd.DataFrame | None = None,
        dynamic: Dict | None = None,
        piecewise: Dict | None = None,
    ) -> Any:
        # Deprecation warnings
        if (name and ctype is not None) or (not name and ctype is None):
            msg = "One out of 'name' or 'ct' must be given."
            raise ValueError(msg)

        if name:
            ctype_ = get_component_type(name)
        else:
            ctype_ = ctype  # type: ignore

        component_class = COMPONENT_CLASSES.get(ctype_.name)
        if component_class is None:
            msg = f"Component type '{ctype_.name}' not found."
            raise UnexpectedError(msg)
        instance = component_class(ctype=ctype_, n=n)

        if static is not None:
            instance.static = static
        if dynamic is not None:
            instance.dynamic = dynamic
        if piecewise is not None:
            instance.piecewise = piecewise

        return instance
