# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Components transform module.

Contains single mixin class which is used to inherit to [pypsa.Components][] class.
Should not be used directly.

Transform methods are methods which modify and restructure data.

"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from pypsa._pointers import find_pointers
from pypsa.components.abstract import _TableABC
from pypsa.network.names import check_names_free
from pypsa.type_utils import is_1d_list_like

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)


def _build_suffixed_names(
    name: str | int | Sequence[int | str],
    suffix: str | Sequence[str],
) -> pd.Index:
    """Build the component index after appending `suffix`, for `n.add`/`n.remove`."""
    single_name = np.isscalar(name)
    if not isinstance(suffix, str) and is_1d_list_like(suffix):
        if not single_name:
            msg = (
                "Cannot pass list to both `name` and `suffix`. "
                "Pass a scalar `name` with a list `suffix`."
            )
            raise ValueError(msg)
        if len(suffix) == 0:
            msg = "Empty list `suffix` passed."
            raise ValueError(msg)
        return pd.Index([str(name) + s for s in suffix])
    names = pd.Index([name]) if single_name else pd.Index(name)
    return names.astype(str) + suffix


def _split_attr(
    k: str,
    v: Any,
    names: pd.Index,
    snapshots: pd.Index,
    *,
    single: bool,
    suffix: str | Sequence[str],
) -> tuple[bool, Any]:
    """Validate the value `v` of attribute `k` passed to `add` and classify it.

    Returns
    -------
    tuple[bool, Any]
        Whether the value is time-varying, and the value to store: a DataFrame
        indexed by snapshots if time-varying, otherwise a scalar or an array
        aligned with `names`.

    """
    if isinstance(v, dict):
        msg = (
            "Dictionaries are not supported as dynamic attribute values. "
            "Please use pandas.Series or pandas.DataFrame instead."
        )
        raise TypeError(msg)

    def add_suffix(s: Any) -> str:
        s = str(s)
        if s.endswith(suffix):
            return s
        return s + suffix

    names_str = "name" if single else "names"
    msg = "{} has an index which does not align with the passed {}."
    if isinstance(v, pd.Series) and single:
        if not v.index.equals(snapshots):
            raise ValueError(msg.format(f"Series {k}", "network snapshots"))
    elif isinstance(v, pd.Series):
        if isinstance(suffix, str):
            v = v.rename(index=add_suffix)
        if not v.index.equals(names):
            raise ValueError(msg.format(f"Series {k}", names_str))
    if isinstance(v, pd.DataFrame):
        if isinstance(suffix, str):
            v = v.rename(columns=add_suffix)
        if not v.index.equals(snapshots):
            raise ValueError(msg.format(f"DataFrame {k}", "network snapshots"))
        if not v.columns.equals(names):
            col_msg = "DataFrame {} has columns which do not align with the passed {}."
            raise ValueError(col_msg.format(k, names_str))

    if is_1d_list_like(v):
        try:
            if single:
                v = pd.Series(v, index=snapshots)
            else:
                v = pd.Series(v)
                if len(v) == 1:
                    v = v.iloc[0]
                    logger.debug(
                        "Single value sequence for %s is treated as a scalar "
                        "and broadcasted to all components. It is recommended "
                        "to explicitly pass a scalar instead.",
                        k,
                    )
                else:
                    v.index = names
        except ValueError as e:
            expec_str = (
                f"{len(snapshots)} for each snapshot."
                if single
                else f"{len(names)} for each component name."
            )
            msg = f"Data for {k} has length {len(v)} but expected {expec_str}"
            raise ValueError(msg) from e
    if isinstance(v, np.ndarray):
        if v.shape != (len(snapshots), len(names)):
            msg = (
                f"Array {k} has shape {v.shape} but expected "
                f"({len(snapshots)}, {len(names)})."
            )
            raise ValueError(msg)
        v = pd.DataFrame(v, index=snapshots, columns=names)

    if single:
        if isinstance(v, pd.Series):
            return True, pd.DataFrame(v.values, index=snapshots, columns=names)
        return False, v
    if isinstance(v, pd.DataFrame):
        return True, v
    if isinstance(v, pd.Series):
        return False, v.values
    return False, v


def _broadcast_scenarios(
    static: pd.DataFrame, dynamic: dict[str, pd.DataFrame], scenarios: pd.Index
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Repeat static rows and dynamic columns for each scenario."""
    static = pd.concat(dict.fromkeys(scenarios, static), names=["scenario"])
    dynamic = {
        k: pd.concat(dict.fromkeys(scenarios, v), names=["scenario"], axis=1)
        for k, v in dynamic.items()
    }
    return static, dynamic


class ComponentsTransformMixin(_TableABC):
    """Mixin class for components transform methods.

    Class inherits to [pypsa.Components][]. All attributes and methods can be used
    within any Components instance.
    """

    @property
    def _varying_defaults(self) -> pd.Series:
        """Default values of the time-varying attributes declared by a schema."""
        return pd.Series(dtype=object)

    _materialize: Callable[[], None]

    def add(
        self,
        name: str | int | Sequence[int | str],
        suffix: str | Sequence[str] = "",
        overwrite: bool = False,
        return_names: bool | None = None,
        **kwargs: Any,
    ) -> pd.Index | None:
        """Add new components.

        <!-- md:badge-version v0.33.0 -->

        Handles addition of single and multiple components along with their attributes.
        Pass a list of names to add multiple components at once or pass a single name
        to add a single component.

        When a single component is added, all non-scalar attributes are assumed to be
        time-varying and indexed by snapshots.
        When multiple components are added, all non-scalar attributes are assumed to be
        static and indexed by names. A single value sequence is treated as scalar and
        broadcasted to all components. It is recommended to explicitly pass a scalar
        instead.
        If you want to add time-varying attributes to multiple components, you can pass
        a 2D array/ DataFrame where the first dimension is snapshots and the second
        dimension is names.

        Any attributes which are not specified will be given the default
        value from <!-- md:guide components.md -->.

        Parameters
        ----------
        name : str or int or list of str or list of int
            Component name(s)
        suffix : str or list of str, default ""
            Suffix added to each name. Pass a list together with a single `name`
            to add one component per suffix.
        overwrite : bool, default False
            If True, existing components with the same names as in `name` will be
            overwritten. Otherwise only new components will be added and others will be
            ignored.
        return_names : bool | None, default=None
            Whether to return the names of the new components. Defaults to module wide
            option (default: False). See `https://go.pypsa.org/options-params` for more
            information.
        kwargs : Any
            Component attributes, e.g. x=[0.1, 0.2], can be list, pandas.Series
            of pandas.DataFrame for time-varying

        Returns
        -------
        new_names : pandas.index or None
            Names of new components (including suffix) if return_names is `True`,
            otherwise `None`.

        Examples
        --------
        The example is shown for Generator component, but the same applies to all
        component types.

        >>> n = pypsa.Network()
        >>> c = n.components.generators
        >>> c
        Empty 'Generator' Components

        Add a single component:

        >>> c.add("my-generator-1", carrier="AC")

        A new generator is added to the components instance:
        >>> c
        'Generator' Components
        ----------------------
        Attached to PyPSA Network 'Unnamed Network'
        Components: 1

        With static data (and default values for all attributes):
        >>> c.static[["carrier", "p_nom"]]
                       carrier  p_nom
        name
        my-generator-1      AC    0.0

        Add multiple components with static attributes:

        >>> c.add(["my-generator-2", "my-generator-3"],
        ...       carrier=["AC", "DC"],
        ...       p_nom=10)

        A new generator is added to the components instance:
        >>> c
        'Generator' Components
        ----------------------
        Attached to PyPSA Network 'Unnamed Network'
        Components: 3

        With static data:
        >>> c.static[["carrier", "p_nom"]]
                   carrier  p_nom
        name
        my-generator-1      AC    0.0
        my-generator-2      AC   10.0
        my-generator-3      DC   10.0

        The single value for `p_nom` is broadcasted to all components. So you could also
        pass `[10, 10]` instead of `10`.

        See Also
        --------
        [pypsa.Network.add][]

        """
        return self.n.add(
            self.name,
            name,
            suffix=suffix,
            overwrite=overwrite,
            return_names=return_names,
            **kwargs,
        )

    def remove(
        self, name: str | int | Sequence[int | str], suffix: str | Sequence[str] = ""
    ) -> None:
        """Remove rows from static and dynamic data.

        Parameters
        ----------
        name : str or int or list of str or list of int
            Name(s) of the rows to remove.
        suffix : str or list of str, default ""
            Suffix added to each name.

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.add("Bus", ["bus0", "bus1"])
        >>> n.c.buses.remove("bus1")
        >>> n.c.buses.names
        Index(['bus0'], dtype='object', name='name')

        See Also
        --------
        [pypsa.Network.remove][]

        """
        self._drop(_build_suffixed_names(name, suffix))

    def _drop(self, names: pd.Index) -> None:
        """Drop rows by name in all scenarios."""
        labels = names
        if self.static.index.nlevels > 1:
            labels = pd.MultiIndex.from_product([self.scenarios, names])
        self.static = self.static.drop(labels)
        for attr, df in self.dynamic.items():
            self.dynamic[attr] = df.drop(df.columns.intersection(labels), axis=1)

    def rename_component_names(self, **kwargs: str) -> None:
        """Rename component names.

        Rename components and also update all cross-references of the component in
        the network.

        Parameters
        ----------
        **kwargs
            Mapping of old names to new names.

        Raises
        ------
        ValueError
            If a new name is not a string or the names would repeat after renaming.

        Examples
        --------
        Define some network
        >>> n = pypsa.Network()
        >>> n.add("Bus", ["bus1"])
        >>> n.add("Generator", ["gen1"], bus="bus1")
        >>> c = n.c.buses

        Now rename the bus

        >>> c.rename_component_names(bus1="bus2")

        Which updates the bus components

        >>> c.static.index
        Index(['bus2'], dtype='str', name='name')

        and all references in the network

        >>> n.generators.bus
        name
        gen1    bus2
        Name: bus, dtype: object

        """
        if not all(isinstance(v, str) for v in kwargs.values()):
            msg = "New names must be strings."
            raise ValueError(msg)
        renamed = self.names.map(lambda name: kwargs.get(name, name))
        if not renamed.is_unique:
            clash = renamed[renamed.duplicated()].tolist()
            msg = f"Renaming would repeat the names {clash} of {self.name}. Pick new names which do not exist yet."
            raise ValueError(msg)

        check_names_free(self.n, self.name, pd.Index(list(kwargs.values())))

        # Pending source data is keyed by the old names, so read it first.
        self._materialize()

        self.static = self.static.rename(index=kwargs)
        for k, v in self.dynamic.items():
            self.dynamic[k] = v.rename(columns=kwargs)

        groups = self.n.groups
        for table in [*self.n.components, *groups._user_groups()]:
            pointers = find_pointers(
                table.name, table.static, self.name, groups=groups._user_names
            )
            cols = list(pointers)
            if cols and not table.empty:
                table.static[cols] = table.static[cols].replace(kwargs)

    def _reindex_snapshots(self) -> None:
        """Reindex dynamic data to the snapshots of the network.

        Attributes with a schema default are filled with it, others with NaN.
        """
        filled = any(not df.empty for df in self.dynamic.values())
        defaults = self._varying_defaults if filled else pd.Series(dtype=object)
        for k, df in self.dynamic.items():
            if df.empty:
                df.index = self.snapshots
                continue
            multi = isinstance(df.index, pd.MultiIndex)
            if k in defaults:
                level = None if multi else "timestep"
                df = df.reindex(self.snapshots, fill_value=defaults[k], level=level)
            else:
                df = df.reindex(self.snapshots)
            if multi:
                df.index.name = "snapshot"
            self.dynamic[k] = df

    def _repeat_periods(self, periods: pd.Index) -> None:
        """Repeat dynamic data for each investment period."""
        for k, df in self.dynamic.items():
            df = pd.concat(dict.fromkeys(periods, df), names=["period", "timestep"])
            df.index.name = "snapshot"
            self.dynamic[k] = df

    def _expand_scenarios(self, scenarios: pd.Index) -> None:
        """Repeat static rows and dynamic columns for each scenario."""
        static, dynamic = _broadcast_scenarios(self.static, self.dynamic, scenarios)
        self.static = static
        for k, df in dynamic.items():
            self.dynamic[k] = df

    def _select_scenario(self, scenario: str) -> None:
        """Keep the data of one scenario and drop the scenario level."""
        if "scenario" not in self.static.index.names:
            return
        if self.static.empty:
            index = self.static.index.droplevel("scenario")
            self.static = self.static.set_axis(index)
        else:
            self.static = self.static.xs(scenario, level="scenario", axis=0)
        for k, df in self.dynamic.items():
            if df.empty:
                columns = df.columns.droplevel("scenario")
                self.dynamic[k] = df.set_axis(columns, axis=1)
            else:
                self.dynamic[k] = df.xs(scenario, level="scenario", axis=1)
