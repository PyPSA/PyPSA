# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Groupers for PyPSA statistics.

Use them via the groupers instance via `pypsa.statistics.groupers`. Do not use the
grouping module directly.
"""

from __future__ import annotations

import logging
from inspect import signature
from typing import TYPE_CHECKING, cast

import pandas as pd

from pypsa._resolve import group_static, nice_labels, resolve
from pypsa.components.table import Table

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pypsa import Network, NetworkCollection

logger = logging.getLogger(__name__)


class Groupers:
    """Container for all the get_ methods."""

    def _map_with_multiindex(
        self, component_series: pd.Series, mapping_series: pd.Series
    ) -> pd.Series:
        """Map values across MultiIndex DataFrames.

        This handles the case where both series have MultiIndex (NetworkCollection case)
        by dropping scenario levels from the mapping series and removing duplicates.

        Parameters
        ----------
        component_series : pd.Series
            Series from component (e.g., generator buses)
        mapping_series : pd.Series
            Series to map to (e.g., bus carriers)

        Returns
        -------
        pd.Series
            Mapped series with same index as component_series

        """
        # Handle MultiIndex case (NetworkCollection)
        if isinstance(component_series.index, pd.MultiIndex) and isinstance(
            mapping_series.index, pd.MultiIndex
        ):
            # Drop all levels except the last one from mapping series
            n_levels_to_drop = len(mapping_series.index.names) - 1
            if n_levels_to_drop > 0:
                simplified_mapping = mapping_series.droplevel(
                    list(range(n_levels_to_drop))
                )
                # Remove duplicates (keep first occurrence)
                simplified_mapping = simplified_mapping[
                    ~simplified_mapping.index.duplicated(keep="first")
                ]
            else:
                simplified_mapping = mapping_series
            # Do the mapping
            return component_series.map(simplified_mapping)
        else:
            # Original behavior for single networks
            return component_series.map(mapping_series)

    def __repr__(self) -> str:
        """Get representation of the grouper container.

        Examples
        --------
        >>> pypsa.statistics.groupers # doctest: +ELLIPSIS
        Grouper container with the following groupers: bus, bus_carrier, ...

        """
        return (
            f"Grouper container with the following groupers: "
            f"{', '.join(self.list_groupers())}"
        )

    def __getitem__(self, keys: str | Callable | Sequence[str | Callable]) -> Callable:
        """Get a single or multi-indexed grouper method.

        Parameters
        ----------
        keys : str | Callable | Sequence[str | Callable]
            Single or multiple keys to get the grouper method.

        Returns
        -------
        Callable
            Grouper method.

        Examples
        --------
        Single indexed grouper

        >>> pypsa.statistics.groupers["carrier"] # doctest: +ELLIPSIS
        <function Groupers._multi_grouper.<locals>.multi_grouper at 0x...>

        Multi-indexed grouper

        >>> pypsa.statistics.groupers[["carrier", "bus"]] # doctest: +ELLIPSIS
        <function Groupers._multi_grouper.<locals>.multi_grouper at 0x...>

        """
        return self._multi_grouper(keys)

    def __setitem__(self, key: str, value: Callable) -> None:
        """Set a custom grouper method.

        Parameters
        ----------
        key : str
            Name of the custom grouper.

        value : Callable
            Custom grouper function.



        """
        raise NotImplementedError()

    def _get_generic_grouper(
        self,
        n: Network | NetworkCollection,
        c: str,
        key: str,
        port: str = "",
        nice_names: bool = False,
    ) -> pd.Series:
        static = n.c[c].static
        if group_static(n, key.partition(".")[0]) is None:
            if key not in static:
                msg = f"Unknown grouper {key}."
                raise KeyError(msg)
            return static[key].rename(key)
        return self._resolve(n, c, key, port, key if nice_names else None).fillna("")

    def _resolve(
        self,
        n: Network | NetworkCollection,
        c: str,
        target: str,
        port: str,
        nice: str | None = None,
    ) -> pd.Series:
        """Resolve a group target for each component, per network of a collection.

        With `nice`, labels take the nice names of the group `nice`.
        """

        def labels(m: Network) -> pd.Series:
            resolved = resolve(m.c[c], target, port)
            return self._nice_names(m, resolved, nice) if nice else resolved

        return self._per_network(n, c, labels)

    def _per_network(
        self,
        n: Network | NetworkCollection,
        c: str,
        func: Callable[[Network], pd.Series],
    ) -> pd.Series:
        """Apply `func` to the network, or to each network of a collection."""
        table = n.c[c]
        if isinstance(table, Table):
            return func(cast("Network", n))
        members = [func(m) for m in cast("NetworkCollection", n).networks]
        return pd.concat(members).set_axis(table.static.index)

    def list_groupers(self) -> dict:
        """List all available groupers which are avaliable on the module level.

        Returns
        -------
        dict
            Dictionary with all available groupers. The keys are the grouper names and
            the values are the grouper methods. The keys can be used to directly
            access the grouper in any `groupby` argument.

        Examples
        --------
        >>> pypsa.statistics.groupers.list_groupers().keys() # doctest: +ELLIPSIS
        dict_keys(['bus', 'bus_carrier', ...

        """
        no_groupers = ["add_grouper", "list_groupers"]
        return {
            key: getattr(self, key)
            for key in dir(self)
            if not key.startswith("_") and key not in no_groupers
        }

    def _multi_grouper(
        self, keys: str | Callable | Sequence[str | Callable]
    ) -> Callable:
        """Get a single or multi-indexed grouper method.

        Should be used via groupers __getitem__ method and not directly.

        Parameters
        ----------
        keys : str | Callable | Sequence[str | Callable]
            Single or multiple keys to get the grouper method.

        Returns
        -------
        Callable
            Grouper method.

        Examples
        --------
        Single indexed grouper

        >>> pypsa.statistics.groupers["carrier"] # doctest: +ELLIPSIS
        <function Groupers._multi_grouper.<locals>.multi_grouper at 0x...>

        Multi-indexed grouper

        >>> pypsa.statistics.groupers[["carrier", "bus"]] # doctest: +ELLIPSIS
        <function Groupers._multi_grouper.<locals>.multi_grouper at 0x...>

        """
        keys_: Sequence[str | Callable]
        if scalar_passed := isinstance(keys, str) or callable(keys):
            keys_ = (keys,)
        else:
            keys_ = keys

        def multi_grouper(
            n: Network, c: str, port: str = "", nice_names: bool = False
        ) -> list:
            grouped_data = []
            for key in keys_:
                if isinstance(key, str):
                    if key not in self.list_groupers():
                        grouped_data.append(
                            self._get_generic_grouper(n, c, key, port, nice_names)
                        )
                        continue
                    method = self.list_groupers()[key]
                else:
                    method = key

                kwargs: dict[str, str | bool] = {}
                if "port" in signature(method).parameters:
                    kwargs["port"] = port
                if "nice_names" in signature(method).parameters:
                    kwargs["nice_names"] = nice_names
                grouped_data.append(method(n, c, **kwargs))

            return grouped_data[0] if scalar_passed else grouped_data

        return multi_grouper

    def add_grouper(self, name: str, func: Callable) -> None:
        """Add a custom grouper to groupers on module level.

        After registering a custom grouper, it can be accessed via the groupers module
        level object and used in the statistics methods or as a groupers method.

        Parameters
        ----------
        name : str
            Name of the custom grouper. This will be used as the key in the groupby
            argument.
        func : Callable
            Custom grouper function, which must return a pandas Series with the same
            length as the component index and accept as arguments:
            * n (Network): The PyPSA network instance
            * c (str): Component name
            * port (str): Component port as integer string
            * nice_names (bool, optional): Whether to use nice carrier names


        """
        setattr(self, name, func)

    def carrier(self, n: Network, c: str, nice_names: bool = True) -> pd.Series:
        """Grouper method to group by the carrier of the components.

        Parameters
        ----------
        n : Network
            PyPSA network instance.
        c : str
            Components type name. E.g. "Generator", "StorageUnit", etc.
        nice_names : bool, optional
            Whether to use nice carrier names.

        Returns
        -------
        pd.Series
            Series with the carrier of the components.

        """
        if nice_names:
            carriers = self._per_network(
                n,
                c,
                lambda m: self._nice_names(m, self.carrier(m, c, False), "carrier"),
            )
            return carriers.replace("", "-")
        static = n.c[c].static
        fall_back = pd.Series("", index=static.index)
        return static.get("carrier", fall_back).rename("carrier")

    def _nice_names(self, n: Network, labels: pd.Series, group: str) -> pd.Series:
        """Replace labels by the nice names of their group rows where set.

        Labels stay as they are if `group` is no group or has no `nice_name` column.
        """
        static = group_static(n, group)
        if static is None or "nice_name" not in static:
            return labels
        return nice_labels(labels, static.nice_name)

    def composite(self, n: Network, c: str) -> pd.Series:
        """Grouper method to group by the composite instance of the components.

        Parameters
        ----------
        n : Network
            PyPSA network instance.
        c : str
            Components type name. E.g. "Generator", "StorageUnit", etc.

        Returns
        -------
        pd.Series
            Series with the composite instance of the components, `""` for
            none. See [composites](../../user-guide/optimization/composites.md).

        """
        static = n.c[c].static
        fall_back = pd.Series("", index=static.index)
        return static.get("composite", fall_back).rename("composite")

    def bus_carrier(
        self, n: Network, c: str, port: str = "", nice_names: bool = True
    ) -> pd.Series:
        """Grouper method to group by the carrier of the attached bus of a component.

        Parameters
        ----------
        n : Network
            PyPSA network instance.
        c : str
            Components type name. E.g. "Generator", "StorageUnit", etc.
        port : str, optional
            Port of corresponding bus, which should be used.
        nice_names : bool, optional
            Whether to use nice carrier names.

        Returns
        -------
        pd.Series
            Series with the bus and carrier of the components.

        """
        nice = "carrier" if nice_names else None
        carriers = self._resolve(n, c, "bus.carrier", port, nice).rename("bus_carrier")
        return carriers.replace("", "-") if nice_names else carriers

    def bus(self, n: Network, c: str, port: str = "") -> pd.Series:
        """Grouper method to group by the attached bus of the components.

        Parameters
        ----------
        n : Network
            PyPSA network instance.
        c : str
            Components type name. E.g. "Generator", "StorageUnit", etc.
        port : str, optional
            Port of corresponding bus, which should be used.

        Returns
        -------
        pd.Series
            Series with the bus of the components.

        """
        bus = f"bus{port}"
        return n.c[c].static[bus].rename("bus")

    def country(
        self, n: Network, c: str, port: str = "", nice_names: bool = True
    ) -> pd.Series:
        """Grouper method to group by the country of the components corresponding bus.

        It always takes the column `country` of the bus, also if the network has a
        group `country` and the components have a column `country`.

        Parameters
        ----------
        n : Network
            PyPSA network instance.
        c : str
            Components type name. E.g. "Generator", "StorageUnit", etc.
        port : str, optional
            Port of corresponding bus, which should be used.
        nice_names : bool, optional
            Whether to use the nice names of a group `country`, if it has them.

        Returns
        -------
        pd.Series
            Series with the country of the components corresponding bus.

        """
        nice = "country" if nice_names else None
        return self._resolve(n, c, "bus.country", port, nice).rename("country")

    def location(
        self, n: Network, c: str, port: str = "", nice_names: bool = True
    ) -> pd.Series:
        """Grouper method to group by the location of the components corresponding bus.

        It always takes the column `location` of the bus, also if the network has a
        group `location` and the components have a column `location`.

        Parameters
        ----------
        n : Network
            PyPSA network instance.
        c : str
            Components type name. E.g. "Generator", "StorageUnit", etc.
        port : str, optional
            Port of corresponding bus, which should be used.
        nice_names : bool, optional
            Whether to use the nice names of a group `location`, if it has them.

        Returns
        -------
        pd.Series
            Series with the location of the components corresponding bus.

        """
        nice = "location" if nice_names else None
        return self._resolve(n, c, "bus.location", port, nice).rename("location")

    def unit(self, n: Network, c: str, port: str = "") -> pd.Series:
        """Grouper method to group by the unit of the components corresponding bus.

        Parameters
        ----------
        n : Network
            PyPSA network instance.
        c : str
            Components type name. E.g. "Generator", "StorageUnit", etc.
        port : str, optional
            Port of corresponding bus, which should be used.

        Returns
        -------
        pd.Series
            Series with the unit of the components corresponding bus.

        """
        bus = f"bus{port}"
        component_buses = n.c[c].static[bus]
        buses_unit = n.c.buses.static.unit
        return self._map_with_multiindex(component_buses, buses_unit).rename("unit")

    def name(self, n: Network, c: str) -> pd.Series:
        """Grouper method to group by the name of components.

        Parameters
        ----------
        n : Network
            PyPSA network instance.
        c : str
            Components type name. E.g. "Generator", "StorageUnit", etc.

        Returns
        -------
        pd.Series
            Series with the component names.

        """
        idx = n.c[c].static.index
        # Handle MultiIndex in NetworkCollection
        values = idx.get_level_values("name") if isinstance(idx, pd.MultiIndex) else idx
        return pd.Series(values, index=idx, name="name")


groupers = Groupers()

new_grouper_access = {
    "get_carrier": ".carrier",
    "get_bus_carrier": ".bus_carrier",
    "get_bus": ".bus",
    "get_country": ".country",
    "get_location": ".location",
    "get_unit": ".unit",
    "get_name": ".name",
    "get_bus_and_carrier": '["bus", "carrier"]',
    "get_bus_unit_and_carrier": '["bus", "unit", "carrier"]',
    "get_name_bus_and_carrier": '["name", "bus", "carrier"]',
    "get_country_and_carrier": '["country", "carrier"]',
    "get_location_and_carrier": '["location", "carrier"]',
    "get_bus_and_carrier_and_bus_carrier": '["bus", "carrier", "bus_carrier"]',
    "get_carrier_and_bus_carrier": '["carrier", "bus_carrier"]',
}
