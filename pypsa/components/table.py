# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Components table module.

Contains the table layer of [pypsa.Components][]: static and dynamic data indexed by
names, scenarios and snapshots, without any assumption on the attributes.
Should not be used directly.

"""

from __future__ import annotations

from typing import Any

import pandas as pd
import xarray

from pypsa.common import equals
from pypsa.components.array import ComponentsArrayMixin
from pypsa.components.index import ComponentsIndexMixin
from pypsa.components.transform import ComponentsTransformMixin


class NetworkTable(
    ComponentsTransformMixin,
    ComponentsIndexMixin,
    ComponentsArrayMixin,
):
    """Table layer of components.

    Class inherits to [pypsa.Components][]. All attributes and methods can be used
    within any Components instance.

    """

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
        num_components = len(self)
        if not num_components:
            return f"Empty {self}"
        text = f"{self}\n" + "-" * len(str(self)) + "\n"
        text += f"Attached to {str(self.n)}\n"
        text += f"Components: {num_components}"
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
        if key in self.__dict__ or key in ("static", "dynamic", "piecewise"):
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

    def _static_names(self) -> pd.Index:
        """Return the names `static` is indexed by, without the scenario level."""
        index = self.static.index
        if isinstance(index, pd.MultiIndex):
            return index.get_level_values(-1).drop_duplicates()
        return index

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
        n_scenarios = len(self.n.scenarios) if self.n.has_scenarios else 1
        return len(self._static_names()) * n_scenarios

    def equals(self, other: Any, log_mode: str = "silent") -> bool:
        """Check if static and dynamic data of two tables are equal."""
        return equals(
            self.static, other.static, log_mode=log_mode, path="c.static"
        ) and equals(self.dynamic, other.dynamic, log_mode=log_mode, path="c.dynamic")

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
        return len(self._static_names()) == 0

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
        <xarray.Dataset> Size: 8kB
        Dimensions:                     (name: 6, snapshot: 10)
        Coordinates:
          * name                        (name) object 48B 'Manchester Wind' ... 'Fran...
          * snapshot                    (snapshot) datetime64[ns] 80B 2015-01-01 ... ...
        Data variables: (12/48)
            bus                         (name) object 48B 'Manchester' ... 'Frankfurt'
            control                     (name) object 48B 'Slack' 'PQ' ... 'Slack' 'PQ'
            type                        (name) object 48B '' '' '' '' '' ''
            p_nom                       (name) float64 48B 80.0 5e+04 ... 110.0 8e+04
            p_nom_mod                   (name) float64 48B 0.0 0.0 0.0 0.0 0.0 0.0
            p_nom_extendable            (name) bool 6B True True True True True True
            ...                          ...
            ramp_limit_start_up         (name) float64 48B nan nan nan nan nan nan
            ramp_limit_shut_down        (name) float64 48B nan nan nan nan nan nan
            weight                      (name) float64 48B 1.0 1.0 1.0 1.0 1.0 1.0
            p_nom_opt                   (name) float64 48B 4.091e+03 0.0 ... 982.0
            capital_cost_piecewise_opt  (name) float64 48B 0.0 0.0 0.0 0.0 0.0 0.0
            p                           (snapshot, name) float64 480B 742.0 ... 483.2

        """
        data = {attr: self._as_xarray(attr) for attr in self.static.columns}
        dynamic = [attr for attr, df in self.dynamic.items() if not df.empty]
        data |= {attr: self._as_xarray(attr) for attr in dynamic}
        return xarray.Dataset(data)
