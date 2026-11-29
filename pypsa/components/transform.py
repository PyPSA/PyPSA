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

from pypsa._options import options
from pypsa._pointers import find_pointers, str_group_pointers
from pypsa.common import _as_str_labels, _coerce_string_dtypes
from pypsa.components.abstract import _NetworkTableABC
from pypsa.type_utils import is_1d_list_like

if TYPE_CHECKING:
    from collections.abc import Sequence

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
    """Validate an attribute value passed to `add` and classify it.

    Parameters
    ----------
    k : str
        Attribute name.
    v : Any
        Attribute value.
    names : pd.Index
        Names of the new rows, including suffix.
    snapshots : pd.Index
        Snapshots of the network.
    single : bool
        Whether a single row is added.
    suffix : str or list of str
        Suffix added to each name.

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


class ComponentsTransformMixin(_NetworkTableABC):
    """Mixin class for components transform methods.

    Class inherits to [pypsa.Components][]. All attributes and methods can be used
    within any Components instance.
    """

    @property
    def _varying_defaults(self) -> pd.Series:
        """Default values of the time-varying attributes declared by a schema."""
        return pd.Series(dtype=object)

    def _set_static(self, static: pd.DataFrame) -> None:
        """Store the static data."""
        self.static = static

    def _set_dynamic(self, attr: str, df: pd.DataFrame) -> None:
        """Store the dynamic data of one attribute."""
        self.dynamic[attr] = df

    def add(
        self,
        name: str | int | Sequence[int | str],
        suffix: str | Sequence[str] = "",
        overwrite: bool = False,
        return_names: bool | None = None,
        **kwargs: Any,
    ) -> pd.Index | None:
        """Add new rows without an attribute schema.

        Scalars and values aligned with the names go to `static` with inferred
        dtypes. Values indexed by snapshots go to `dynamic`. The rules for single
        and multiple names are the same as for [pypsa.Network.add][].

        Parameters
        ----------
        name : str or int or list of str or list of int
            Row name(s).
        suffix : str or list of str, default ""
            Suffix added to each name.
        overwrite : bool, default False
            If True, existing rows with the same names are overwritten. Otherwise
            they are skipped.
        return_names : bool | None, default=None
            Whether to return the names of the new rows. Defaults to module wide
            option (default: False).
        kwargs : Any
            Attributes of the new rows.

        Returns
        -------
        new_names : pandas.Index or None
            Names of new rows (including suffix) if return_names is `True`,
            otherwise `None`.

        """
        if return_names is None:
            return_names = options.params.add.return_names
        if isinstance(name, pd.MultiIndex):
            msg = "Names must be one-dimensional."
            raise TypeError(msg)
        names = _build_suffixed_names(name, suffix)
        if not names.is_unique:
            msg = f"Names for {self.name} must be unique."
            raise ValueError(msg)
        single_component = np.isscalar(name) and isinstance(suffix, str)

        static = {}
        dynamic = {}
        for k, v in kwargs.items():
            is_dynamic, value = _split_attr(
                k, v, names, self.snapshots, single=single_component, suffix=suffix
            )
            if is_dynamic:
                dynamic[k] = value
            else:
                static[k] = value

        static_df = pd.DataFrame(static, index=names)
        if self.has_scenarios:
            static_df, dynamic = _broadcast_scenarios(
                static_df, dynamic, self.scenarios
            )
        self._import_static(static_df, overwrite=overwrite)
        for k, v in dynamic.items():
            self._import_dynamic(k, v, overwrite=overwrite)

        return names if return_names else None

    def _import_static(self, df: pd.DataFrame, overwrite: bool = False) -> None:
        """Append static rows, inferring dtypes.

        Parameters
        ----------
        df : pandas.DataFrame
            Rows indexed by `name`, or by `(scenario, name)` with scenarios.
        overwrite : bool, default False
            If True, existing rows are replaced. Otherwise new rows with existing
            names are skipped.

        """
        df = df.set_axis(_as_str_labels(df.index))
        df = str_group_pointers(df, self.name, self.n.groups._user_names)
        df = df.rename_axis(["scenario", "name"] if self.has_scenarios else ["name"])
        duplicated = self.names.intersection(df.index.unique("name"))
        if not duplicated.empty:
            if overwrite:
                self._drop(duplicated)
            else:
                logger.warning(
                    "The following %s are already defined and will be skipped "
                    "(use overwrite=True to overwrite): %s",
                    self.name,
                    ", ".join(duplicated),
                )
                df = df[~df.index.get_level_values("name").isin(duplicated)]
        if not self.static.index.empty:
            df = pd.concat([self.static, df], sort=False)
        self._set_static(_coerce_string_dtypes(df))

    def _import_dynamic(
        self, attr: str, df: pd.DataFrame, overwrite: bool = False
    ) -> None:
        """Merge time-varying data of one attribute.

        Parameters
        ----------
        attr : str
            Attribute name.
        df : pandas.DataFrame
            Data with snapshots as index and names as columns.
        overwrite : bool, default False
            If True, existing columns are replaced. Otherwise they are kept.

        """
        df = df.set_axis(_as_str_labels(df.columns), axis=1)
        existing = self.dynamic.get(attr)
        if existing is not None and not overwrite:
            df = df.drop(columns=df.columns.intersection(existing.columns))
        df = df.rename_axis(
            columns=["scenario", "name"] if self.has_scenarios else "name"
        )
        df = _coerce_string_dtypes(df)
        if existing is not None:
            existing = existing.drop(columns=existing.columns.intersection(df.columns))
            df = pd.concat([existing, df], axis=1)
        self._set_dynamic(attr, df)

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
        self._set_static(self.static.drop(labels))
        for attr, df in self.dynamic.items():
            self._set_dynamic(attr, df.drop(df.columns.intersection(labels), axis=1))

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

        self._set_static(self.static.rename(index=kwargs))
        for k, v in self.dynamic.items():
            self._set_dynamic(k, v.rename(columns=kwargs))

        groups = self.n.groups
        for table in [*self.n.components, *groups._user_groups()]:
            pointers = find_pointers(
                table.name, table.static, self.name, groups=groups._user_names
            )
            cols = list(pointers)
            if cols and not table.static.empty:
                table.static[cols] = table.static[cols].replace(kwargs)

        if self.name in groups._user_names:
            shapes = self.n.c.shapes.static
            rows = shapes.component == self.name
            shapes.loc[rows, "idx"] = shapes.loc[rows, "idx"].replace(kwargs)

    def _reindex_snapshots(self) -> None:
        """Reindex dynamic data to the snapshots of the network.

        Attributes with a schema default are filled with it, others with NaN.
        """
        filled = any(not df.empty for df in self.dynamic.values())
        defaults = self._varying_defaults if filled else pd.Series(dtype=object)
        for k, df in self.dynamic.items():
            if df.empty:
                df.index = self.snapshots
            elif k in defaults:
                if isinstance(df.index, pd.MultiIndex):
                    df = df.reindex(self.snapshots, fill_value=defaults[k])
                    df.index.name = "snapshot"
                else:
                    df = df.reindex(
                        self.snapshots, fill_value=defaults[k], level="timestep"
                    )
                self._set_dynamic(k, df)
            else:
                df = df.reindex(self.snapshots)
                if isinstance(df.index, pd.MultiIndex):
                    df.index.name = "snapshot"
                self._set_dynamic(k, df)

    def _repeat_periods(self, periods: pd.Index) -> None:
        """Repeat dynamic data for each investment period."""
        for k, df in self.dynamic.items():
            df = pd.concat(dict.fromkeys(periods, df), names=["period", "timestep"])
            df.index.name = "snapshot"
            self._set_dynamic(k, df)

    def _expand_scenarios(self, scenarios: pd.Index) -> None:
        """Repeat static rows and dynamic columns for each scenario."""
        static, dynamic = _broadcast_scenarios(self.static, self.dynamic, scenarios)
        self._set_static(static)
        for k, df in dynamic.items():
            self._set_dynamic(k, df)

    def _select_scenario(self, scenario: str) -> None:
        """Keep the data of one scenario and drop the scenario level."""
        if "scenario" not in self.static.index.names:
            return
        if self.static.empty:
            index = self.static.index.droplevel("scenario")
            self._set_static(self.static.set_axis(index))
        else:
            self._set_static(self.static.xs(scenario, level="scenario", axis=0))
        for k, df in self.dynamic.items():
            if df.empty:
                columns = df.columns.droplevel("scenario")
                self._set_dynamic(k, df.set_axis(columns, axis=1))
            else:
                self._set_dynamic(k, df.xs(scenario, level="scenario", axis=1))
