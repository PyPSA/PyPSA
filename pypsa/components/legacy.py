# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Legacy functionality which is kept for backwards compatibility."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pypsa.common import UnexpectedError
from pypsa.components import _types
from pypsa.components.types import default_components
from pypsa.components.types import get as get_component_type

if TYPE_CHECKING:
    import pandas as pd

    from pypsa import Network
    from pypsa.components.components import Components
    from pypsa.definitions.components import ComponentType
    from pypsa.definitions.structures import Dict

# Legacy Component Class
# -----------------------------------


def _component_class(ctype: ComponentType) -> type[Components] | None:
    class_name = "".join(map(str.capitalize, ctype.list_name.split("_")))
    return getattr(_types, class_name, None)


_CLASS_MAPPING = {
    name: cls
    for name in default_components
    if (cls := _component_class(get_component_type(name))) is not None
}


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

        component_class = _component_class(ctype_)
        instance: Components
        if component_class is not None:
            instance = component_class(ctype=ctype_, n=n)
        else:
            msg = f"Component type '{ctype_.name}' not found."
            raise UnexpectedError(msg)

        if static is not None:
            instance.static = static
        if dynamic is not None:
            instance.dynamic = dynamic
        if piecewise is not None:
            instance.piecewise = piecewise

        return instance
