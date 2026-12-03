# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Components table module.

Contains the table layer of [pypsa.Components][]: static and dynamic data indexed by
names, scenarios and snapshots, without any assumption on the attributes.
Should not be used directly.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import xarray

from pypsa.common import equals
from pypsa.components.array import ComponentsArrayMixin
from pypsa.components.index import ComponentsIndexMixin
from pypsa.components.transform import ComponentsTransformMixin
from pypsa.definitions.structures import Dict

if TYPE_CHECKING:
    from pypsa import Network


class Table(
    ComponentsTransformMixin,
    ComponentsIndexMixin,
    ComponentsArrayMixin,
):
    """Table layer of components.

    Class inherits to [pypsa.Components][]. All attributes and methods can be used
    within any Components instance. Instantiated directly, it is a table without
    an attribute schema.

    """

    def __init__(self, n: Network, name: str) -> None:
        """Initialize an empty table without an attribute schema.

        Parameters
        ----------
        n : Network
            Network the table belongs to.
        name : str
            Name of the table.

        """
        self.n = n
        self._name = name
        index = pd.Index([], dtype=object, name="name")
        if self.has_scenarios:
            index = pd.MultiIndex.from_product(
                [self.scenarios, index], names=["scenario", "name"]
            )
        self.static = pd.DataFrame(index=index)
        self.dynamic = Dict()
        super().__init__()

    @property
    def name(self) -> str:
        """Name of the table."""
        return self._name

    def __str__(self) -> str:
        """Get string representation of component.

        <!-- md:badge-version v0.33.0 -->

        Examples
        --------
        >>> str(n.components.generators)
        "'Generator' Components"

        """
        return f"'{self.name}' Components"

    def __repr__(self) -> str:
        """Get representation of component.

        <!-- md:badge-version v0.33.0 -->

        Examples
        --------
        >>> c = n.components.generators
        >>> c
        'Generator' Components
        ----------------------
        Attached to PyPSA Network 'AC-DC-Meshed'
        Components: 6

        """
        if self.empty:
            return f"Empty {self}"
        text = f"{self}\n" + "-" * len(str(self)) + "\n"

        # Add attachment status
        text += f"Attached to {str(self.n)}\n"

        text += f"Components: {len(self)}"

        return text

    def __getitem__(self, key: str) -> Any:
        """Get attribute of component.

        <!-- md:badge-version v0.33.0 -->

        Parameters
        ----------
        key : str
            Attribute name to get.

        Returns
        -------
        Any
            Attribute value of component.

        """
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        """Set attribute of component.

        <!-- md:badge-version v0.33.0 -->

        Parameters
        ----------
        key : str
            Attribute name to set.
        value : Any
            Attribute value to set.

        Raises
        ------
        KeyError
            If the attribute is not found in component.

        """
        prop = getattr(type(self), key, None)
        if key in vars(self) or isinstance(prop, property) and prop.fset is not None:
            setattr(self, key, value)
        else:
            msg = f"'{key}' not found in Component"
            raise KeyError(msg)

    def __eq__(self, other: object) -> bool:
        """Check if two Components are equal.

        <!-- md:badge-version v0.33.0 -->

        Does not check the attached Network, but only component specific data. Therefore
        two components can be equal even if they are attached to different networks.

        Parameters
        ----------
        other : Any
            Other object to compare with.

        Returns
        -------
        bool
            True if components are equal, otherwise False.

        See Also
        --------
        [pypsa.Components.equals][]

        """
        return self.equals(other)

    def __len__(self) -> int:
        """Get the number of components.

        <!-- md:badge-version v1.0.0 -->

        Returns
        -------
        int
            Number of components.

        Examples
        --------
        >>> len(n.components.generators)
        6

        Which is the same as:
        >>> n.components.generators.static.shape[0]
        6

        """
        return len(self.names) * max(len(self.scenarios), 1)

    def equals(self, other: Any, log_mode: str = "silent") -> bool:
        """Check if name, static and dynamic data of two tables are equal."""
        return (
            equals(self.name, other.name, log_mode=log_mode, path="c.name")
            and equals(self.static, other.static, log_mode=log_mode, path="c.static")
            and equals(self.dynamic, other.dynamic, log_mode=log_mode, path="c.dynamic")
        )

    @property
    def empty(self) -> bool:
        """Check if component is empty.

        <!-- md:badge-version v1.0.0 -->

        Returns
        -------
        bool
            True if component is empty, otherwise False.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.add('Generator', 'g1')
        >>> n.components.generators.empty
        False

        >>> n.components.buses.empty
        True

        """
        return self.names.empty

    @property
    def ds(self) -> xarray.Dataset:
        """Create a xarray data array view of the component.

        <!-- md:badge-version v1.0.0 -->

        !!! note

            Note that this will create a full copy of the component data. For large networks
            this may be a bottleneck. Use the [pypsa.Components.da][] accessor instead to
            access a specific attribute of the component.

        Returns
        -------
        xarray.Dataset
            Dataset with component attributes as variables and snapshots as coordinates.

        See Also
        --------
        [pypsa.Components.da][]

        Examples
        --------
        >>> c = n.components.generators
        >>> c.ds  # doctest: +ELLIPSIS
        <xarray.Dataset> Size: 9kB
        Dimensions:                     (name: 6, snapshot: 10)
        Coordinates:
          * name                        (name) object 48B 'Manchester Wind' ... 'Fran...
          * snapshot                    (snapshot) datetime64[ns] 80B 2015-01-01 ... ...
        Data variables: (12/50)
            bus                         (name) object 48B 'Manchester' ... 'Frankfurt'
            control                     (name) object 48B 'Slack' 'PQ' ... 'Slack' 'PQ'
            type                        (name) object 48B '' '' '' '' '' ''
            p_nom                       (name) float64 48B 80.0 5e+04 ... 110.0 8e+04
            p_nom_mod                   (name) float64 48B 0.0 0.0 0.0 0.0 0.0 0.0
            p_nom_extendable            (name) bool 6B True True True True True True
            ...                          ...
            ramp_up_cost                (snapshot, name) float64 480B 0.0 0.0 ... 0.0
            ramp_down_cost              (snapshot, name) float64 480B 0.0 0.0 ... 0.0
            weight                      (name) float64 48B 1.0 1.0 1.0 1.0 1.0 1.0
            p_nom_opt                   (name) float64 48B 4.091e+03 0.0 ... 982.0
            capital_cost_piecewise_opt  (name) float64 48B 0.0 0.0 0.0 0.0 0.0 0.0
            p                           (snapshot, name) float64 480B 742.0 ... 483.2

        """
        data = {}

        for attr in self.static.columns:
            data[attr] = self._as_xarray(attr)

        for attr, df in self.dynamic.items():
            if not df.empty:
                data[attr] = self._as_xarray(attr)

        return xarray.Dataset(data)
