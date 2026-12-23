# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Functions for importing and exporting data."""

from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING, Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from packaging.version import parse as parse_version
from pyproj import CRS

from pypsa._pointers import check_group_pointers, group_pointers
from pypsa._registry import TAGS
from pypsa.common import _as_str_labels, _check_for_update, _coerce_string_dtypes
from pypsa.consistency import check_for_unknown_buses
from pypsa.constants import piecewise_attrs
from pypsa.descriptors import (
    _update_ports_component_attrs,
)
from pypsa.network.abstract import _NetworkABC
from pypsa.network.io._common import (
    _collect_network_attributes,
    _Exporter,
    _sort_attrs,
)
from pypsa.network.io.csv import _ExporterCSV, _ImporterCSV
from pypsa.network.io.excel import (
    _check_excel_sheets,
    _excel_registries,
    _ExporterExcel,
    _ImporterExcel,
)
from pypsa.network.io.hdf5 import _ExporterHDF5, _ImporterHDF5
from pypsa.network.io.netcdf import _ExporterNetCDF, _ImporterNetCDF
from pypsa.network.names import (
    check_names_free,
    deduplicate_names,
    deduplicating_import,
    unchecked_names,
)
from pypsa.version import __version_base__

try:
    from cloudpathlib import AnyPath as Path
except ImportError:
    from pathlib import Path
if TYPE_CHECKING:
    from collections.abc import Collection

    from datarecord.protocols import RecordLike
    from duckdb import DuckDBPyConnection
    from pandapower.auxiliary import pandapowerNet

    from pypsa.networks import Network

logger = logging.getLogger(__name__)


def _restore_group_labels(
    df: pd.DataFrame, table: str, groups: Collection[str]
) -> pd.DataFrame:
    """Return `df` as read from a file, with the labels in the columns which point to `groups` as strings.

    CSV and Excel files do not keep the type of a cell, so the label "1" is read
    back as the number 1, or as 1.0 in a column with blank cells.

    Raises
    ------
    ValueError
        A number in such a column is not whole, so it is not a label.

    """
    for column in group_pointers(table, df.columns, groups):
        cells = df[column]
        if not pd.api.types.is_numeric_dtype(cells) or cells.dtype == bool:
            continue
        filled = cells.dropna()
        if (filled % 1 != 0).any():
            msg = f"Column '{column}' of {table} points to a group but holds the numbers {filled[filled % 1 != 0].tolist()[:5]}, which are not labels."
            raise ValueError(msg)
        labels = filled.astype(int).astype(str).astype(object)
        df[column] = labels.reindex(cells.index)
    return df


def _typed_static(
    df: pd.DataFrame, attrs: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cast a component frame to the static schema of ``attrs``.

    Returns the static frame and the series-only columns present in ``df``,
    filled with their defaults and indexed like the static frame.
    """
    static_attrs = attrs[attrs.static].drop("name")
    non_static_attrs = attrs[~attrs.static]

    df = pd.DataFrame(df)
    df.index = _as_str_labels(df.index)

    # Fill nan values with default values
    str_cols = df.columns.intersection(attrs.index[attrs.type == "string"])
    df = df.astype(dict.fromkeys(str_cols, object))
    df = df.fillna(attrs["default"].to_dict())

    defaults = {}
    for k in static_attrs.index:
        if k not in df.columns:
            defaults[k] = static_attrs.at[k, "default"]
        else:
            if static_attrs.at[k, "type"] == "string":
                df[k] = df[k].replace({np.nan: ""})
            if static_attrs.at[k, "type"] == "int":
                df[k] = df[k].fillna(0)
            if df[k].dtype != static_attrs.at[k, "typ"]:
                if static_attrs.at[k, "type"] == "geometry":
                    geometry = df[k].replace({"": None, np.nan: None})
                    from shapely.geometry.base import BaseGeometry  # noqa: PLC0415

                    if geometry.apply(lambda x: isinstance(x, BaseGeometry)).all():
                        df[k] = gpd.GeoSeries(geometry)
                    else:
                        df[k] = gpd.GeoSeries.from_wkt(geometry)
                else:
                    df[k] = df[k].astype(static_attrs.at[k, "typ"])
    df = pd.concat([df, pd.DataFrame(defaults, index=df.index)], axis=1)

    non_static_attrs_in_df = non_static_attrs.index.intersection(df.columns)
    return df.drop(non_static_attrs_in_df, axis=1), df[non_static_attrs_in_df]


def _ordered_static(
    df: pd.DataFrame, attrs: pd.DataFrame, cls_name: str, crs: Any
) -> pd.DataFrame:
    """Order columns, name the index levels and coerce string dtypes of a static frame."""
    if cls_name == "Shape":
        df = gpd.GeoDataFrame(df, crs=crs)

    # Align index (component names) and columns (attributes)
    ordered_columns = _sort_attrs(df.columns, attrs.index)
    if not df.columns.equals(ordered_columns):
        if isinstance(df.columns, pd.MultiIndex):
            df = df.loc[:, ordered_columns]
        else:
            indexer = df.columns.get_indexer(ordered_columns)
            if (indexer >= 0).all():
                df = df.iloc[:, indexer]
            else:
                df = df.loc[:, ordered_columns]

    df.index.names = (
        ["name"] if not isinstance(df.index, pd.MultiIndex) else ["scenario", "name"]
    )
    return _coerce_string_dtypes(df)


class NetworkIOMixin(_NetworkABC):
    """Mixin class for network I/O methods.

    <!-- md:guide import-export.md -->

    Class inherits to [pypsa.Network][]. All attributes and methods can be used
    within any Network instance.
    """

    def _export_to_exporter(
        self,
        exporter: _Exporter,
        quotechar: str = '"',
        export_standard_types: bool = False,
    ) -> None:
        """Export to exporter.

        Both static and series attributes of components are exported, but only
        if they have non-default values.

        Parameters
        ----------
        exporter : _Exporter
            Initialized exporter instance
        quotechar : str, default '"'
            String of length 1. Character used to denote the start and end of a
            quoted item. Quoted items can include "," and it will be ignored
        export_standard_types : boolean, default False
            If True, then standard types are exported too (upon reimporting you
            should then set "ignore_standard_types" when initialising the netowrk).

        """
        _attrs = _collect_network_attributes(cast("Network", self))
        exporter.save_attributes(_attrs)

        crs = {}
        if self.crs is not None:
            crs["_crs"] = self.crs.to_wkt()
        exporter.save_crs(crs)

        exporter.save_meta(self.meta)

        exporter.save_registries(self._registries)

        # export snapshots
        snapshots = self.snapshot_weightings.reset_index()
        exporter.save_snapshots(snapshots)

        # export investment period weightings
        if self.has_periods:
            investment_periods = self.investment_period_weightings
            exporter.save_investment_periods(investment_periods)

        # export scenarios
        if self.has_scenarios:
            exporter.save_scenarios(self.scenario_weightings)

        exported_components = []
        for component in self.all_components:
            c = self.components[component]
            list_name = c["list_name"]
            attrs = c["defaults"]

            static = c.static
            dynamic = c.dynamic
            piecewise = c.piecewise

            if component == "Shape":
                static = pd.DataFrame(static).assign(
                    geometry=static["geometry"].to_wkt()
                )

            if not export_standard_types and component in self.standard_type_components:
                if isinstance(static.index, pd.MultiIndex):
                    static = static.drop(c["standard_types"].index, level="name")
                else:
                    static = static.drop(c["standard_types"].index)

            col_export = []
            for col in static.columns:
                # do not export derived attributes and object column of subnetwork
                if col in ["g_pu", "b_pu"]:
                    continue
                if (
                    col in attrs.index
                    and pd.isnull(attrs.at[col, "default"])
                    and pd.isnull(static[col]).all()
                ):
                    continue
                if (
                    col in attrs.index
                    and static[col].dtype == attrs.at[col, "dtype"]
                    and (static[col] == attrs.at[col, "default"]).all()
                ):
                    continue

                col_export.append(col)

            # first do static attributes
            if static.empty:
                exporter.remove_static(list_name)
                continue

            static_export = static[col_export].copy()
            flags = [
                col
                for col in static_export.columns
                if pd.api.types.infer_dtype(static_export[col], skipna=False)
                == "boolean"
            ]
            static_export[flags] = static_export[flags].astype(bool)
            # Stored SubNetwork obj column is not serializable
            if "obj" in col_export and component == "SubNetwork":
                static_export["obj"] = np.nan

            exporter.save_static(list_name, static_export)

            # now do varying attributes
            for attr in dynamic:
                if attr not in attrs.index:
                    col_export = dynamic[attr].columns
                else:
                    default = attrs.at[attr, "default"]

                    if pd.isnull(default):
                        col_export = dynamic[attr].columns[
                            (~pd.isnull(dynamic[attr])).any()
                        ]
                    else:
                        col_export = dynamic[attr].columns[
                            (dynamic[attr] != default).any()
                        ]

                if len(col_export) > 0:
                    static = dynamic[attr].reset_index()[col_export]
                    exporter.save_series(list_name, attr, static)
                else:
                    exporter.remove_series(list_name, attr)

            # now do piecewise attributes
            for attr, pw_df in piecewise.items():
                if not pw_df.empty:
                    exporter.save_piecewise(list_name, attr, pw_df)
                else:
                    exporter.remove_piecewise(list_name, attr)
            exported_components.append(list_name)

        for group in self.groups._user_groups():
            exporter.remove_table(group.name)
            if group.empty:
                continue
            exporter.save_static(group.name, group.static)
            for attr, df in group.dynamic.items():
                if not df.columns.empty:
                    exporter.save_series(group.name, attr, df.reset_index()[df.columns])
            exported_components.append(group.name)

        logger.info(
            "Exported network '%s'%s contains: %s",
            self.name,
            f" saved to '{exporter.path}" if exporter.path else "",
            ", ".join(exported_components),
        )

    @deduplicating_import
    def _import_from_importer(
        self, importer: Any, basename: str, skip_time: bool = False
    ) -> None:
        """Import network data from importer.

        Parameters
        ----------
        importer : Any
            Importer to import from.
        basename : str
            Name of the network.
        skip_time : bool
            Skip importing time

        """
        # n.meta
        self.meta = importer.get_meta()

        self._registries = importer.get_registries()
        self._groups = {}

        # n.crs
        crs = importer.get_crs()
        crs = crs.pop("_crs", None)
        if crs is not None:
            crs = CRS.from_wkt(crs)
            self._crs = crs

        # other network attributes
        attrs = importer.get_attributes() or {}
        if "name" in attrs:
            name = attrs.pop("name")
            if pd.notna(name):
                self.name = name

        if "pypsa_version" in attrs:
            pypsa_version = parse_version(attrs.pop("pypsa_version", "0.0.0"))
        else:
            pypsa_version = parse_version("0.0.0")

        for attr, val in attrs.items():
            if attr in ["model", "objective", "objective_constant"]:
                setattr(self, f"_{attr}", val)
            else:
                setattr(self, attr, val)

        ## https://docs.python.org/3/tutorial/datastructures.html#comparing-sequences-and-other-types
        if pypsa_version < parse_version(__version_base__):
            pypsa_version_str = str(pypsa_version)
            logger.warning(
                "Importing network from PyPSA version v%s while current version is v%s. Read the "
                "release notes at `https://go.pypsa.org/release-notes` "
                "to prepare your network for import.",
                pypsa_version_str,
                __version_base__,
            )

        # Check for newer PyPSA version available
        update_msg = _check_for_update(__version_base__, "PyPSA", "pypsa")
        if update_msg:
            logger.info(update_msg)

        if pypsa_version < parse_version("0.18.0"):
            self._multi_invest = 0

        # if there is snapshots.csv, read in snapshot data
        df = importer.get_snapshots()

        if df is not None:
            if snapshot_levels := {"period", "timestep", "snapshot"}.intersection(
                df.columns
            ):
                df = df.set_index(sorted(snapshot_levels))
            self.set_snapshots(df.index)

            cols = ["objective", "stores", "generators"]
            if not df.columns.intersection(cols).empty:
                # Preserve the default column order from Network.__init__
                existing_cols = [col for col in cols if col in df.columns]
                self.snapshot_weightings = df.reindex(
                    index=self.snapshots, columns=existing_cols
                )
            elif "weightings" in df.columns:
                self.snapshot_weightings = df["weightings"].reindex(self.snapshots)

        # read in investment period weightings
        periods = importer.get_investment_periods()

        if periods is not None and not periods.empty:
            self.periods = periods.index

            self._investment_periods_data = periods.reindex(self.investment_periods)

        scenarios = importer.get_scenarios()
        if scenarios is not None:
            self.scenarios = scenarios

        imported_components = []

        for group in self.groups._user_groups():
            df = importer.get_static(group.name)
            if df is None:
                continue
            df = _restore_group_labels(df, group.name, self.groups._user_names)
            group._import_static(df)
            if not skip_time:
                for attr, df in importer.get_series(group.name):
                    group._import_dynamic(attr, df.set_index(self.snapshots))
            imported_components.append(group.name)

        # now read in other components; make sure buses and carriers come first
        for component in ["Bus", "Carrier"] + sorted(
            self.all_components - {"Bus", "Carrier"}
        ):
            list_name = self.components[component]["list_name"]

            df = importer.get_static(list_name)
            if df is None:
                if component == "Bus":
                    logger.error("Error, no buses found")
                    return
                continue

            if component in ("Link", "Process"):
                _update_ports_component_attrs(self, where=df, c_name=component)

            df = _restore_group_labels(df, component, self.groups._user_names)
            self._import_components_from_df(df, component)

            if not skip_time:
                for attr, df in importer.get_series(list_name):
                    df = df.set_index(self.snapshots)
                    self._import_series_from_df(df, component, attr)

            for attr, df in importer.get_piecewise(list_name):
                self._import_piecewise_from_df(df, component, attr)

            logger.debug(getattr(self.c, list_name).static)

            imported_components.append(list_name)

        for component in self.standard_type_components:
            if self.has_scenarios and not isinstance(
                self.components[component].static.index, pd.MultiIndex
            ):
                self.components[component].static = pd.concat(
                    dict.fromkeys(self.scenarios, self.components[component].static),
                    names=["scenario"],
                )

        logger.info(
            "Imported network '%s' has %s",
            self.name,
            ", ".join(imported_components),
        )

    def import_from_csv_folder(
        self,
        path: str | Path,
        encoding: str | None = None,
        quotechar: str = '"',
        skip_time: bool = False,
    ) -> None:
        """Import network data from CSVs in a folder.

        The CSVs must follow the standard form, see `pypsa/examples`.

        Parameters
        ----------
        path : string
            Name of folder
        encoding : str, default None
            Encoding to use for UTF when reading (ex. 'utf-8'). See [List of Python
            standard encodings](https://docs.python.org/3/library/codecs.html#standard-encodings)
        quotechar : str, default '"'
            String of length 1. Character used to denote the start and end of a
            quoted item. Quoted items can include "," and it will be ignored
        skip_time : bool, default False
            Skip reading in time dependent attributes

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.import_from_csv_folder"./my_network") # doctest: +SKIP

        """
        basename = Path(path).name
        with _ImporterCSV(path, encoding=encoding, quotechar=quotechar) as importer:
            self._import_from_importer(importer, basename=basename, skip_time=skip_time)

    def export_to_csv_folder(
        self,
        path: Path | str,
        encoding: str | None = None,
        quotechar: str = '"',
        export_standard_types: bool = False,
    ) -> None:
        """Export network and components to a folder of CSVs.

        Both static and series attributes of all components are exported, but only
        if they have non-default values.

        If `path` does not already exist, it is created.

        `path` may also be a cloud object storage URI if cloudpathlib is installed.

        Static attributes are exported in one CSV file per component,
        e.g. `generators.csv`.

        Series attributes are exported in one CSV file per component per
        attribute, e.g. `generators-p_set.csv`.

        Parameters
        ----------
        path : Path | str
            Name of folder to which to export.
        encoding : str, default None
            Encoding to use for UTF when reading (ex. 'utf-8'). See [List of Python
            standard encodings](https://docs.python.org/3/library/codecs.html#standard-encodings)
        quotechar : str, default '"'
            String of length 1. Character used to quote fields.
        export_standard_types : boolean, default False
            If True, then standard types are exported too (upon reimporting you
            should then set "ignore_standard_types" when initialising the network).

        Examples
        --------
        >>> n.export_to_csv_folder("my_network") # doctest: +SKIP

        See Also
        --------
        [pypsa.Network.export_to_netcdf][], [pypsa.Network.export_to_hdf5][],
        [pypsa.Network.export_to_excel][]

        """
        with _ExporterCSV(
            path=path, encoding=encoding, quotechar=quotechar
        ) as exporter:
            self._export_to_exporter(
                exporter, export_standard_types=export_standard_types
            )

    def import_from_excel(
        self,
        path: str | Path,
        skip_time: bool = False,
        engine: str = "calamine",
    ) -> None:
        """Import network data from an Excel file.

        The Excel file must follow the standard form with appropriate sheets.

        Parameters
        ----------
        path : string or Path
            Path to the Excel file
        skip_time : bool, default False
            Skip reading in time dependent attributes
        engine : string, default "calamine"
            The engine to use for reading the Excel file. See [pandas.read_excel
            ](https://pandas.pydata.org/docs/reference/api/pandas.read_excel.html).

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.import_from_excel("my_network.xlsx") # doctest: +SKIP

        """
        basename = Path(path).stem
        with _ImporterExcel(path, engine=engine) as importer:
            self._import_from_importer(importer, basename=basename, skip_time=skip_time)

    def export_to_excel(
        self,
        path: str | Path,
        export_standard_types: bool = False,
        engine: str = "openpyxl",
    ) -> None:
        """Export network and components to an Excel file.

        It is recommended to only use the Excel format if needed and for small networks.
        Excel files are not as efficient as other formats and can be slow to read/write.

        Both static and series attributes of all components are exported, but only
        if they have non-default values.

        If `path` does not already exist, it is created.

        Static attributes are exported in one sheet per component,
        e.g. a sheet named `generators`.

        Series attributes are exported in one sheet per component per
        attribute, e.g. a sheet named `generators-p_set`.

        Parameters
        ----------
        path : string or Path
            Path to the Excel file to which to export.
        export_standard_types : boolean, default False
            If True, then standard types are exported too (upon reimporting you
            should then set "ignore_standard_types" when initialising the network).
        engine : string, default "openpyxl"
            The engine to use for writing the Excel file. See [pandas.ExcelWriter
            ](https://pandas.pydata.org/docs/reference/api/pandas.ExcelWriter.html).

        Examples
        --------
        >>> n.export_to_excel("my_network.xlsx") # doctest: +SKIP

        See Also
        --------
        [pypsa.Network.export_to_netcdf][], [pypsa.Network.export_to_hdf5][],
        [pypsa.Network.export_to_csv_folder][]

        """
        _check_excel_sheets(self.groups._user_groups())
        _excel_registries(self._registries)
        with _ExporterExcel(path, engine=engine) as exporter:
            self._export_to_exporter(
                exporter, export_standard_types=export_standard_types
            )

    def import_from_hdf5(self, path: str | Path, skip_time: bool = False) -> None:
        """Import network data from HDF5 store at `path`.

        Parameters
        ----------
        path : string, Path
            Name of HDF5 store. The string could be a URL.
        skip_time : bool, default False
            Skip reading in time dependent attributes

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.import_from_hdf5("my_network.h5") # doctest: +SKIP

        """
        basename = Path(path).name

        with _ImporterHDF5(path) as importer:
            self._import_from_importer(importer, basename=basename, skip_time=skip_time)

    def export_to_hdf5(
        self,
        path: Path | str,
        export_standard_types: bool = False,
        **kwargs: Any,
    ) -> None:
        """Export network and components to an HDF store.

        Both static and series attributes of components are exported, but only
        if they have non-default values.

        If path does not already exist, it is created.

        `path` may also be a cloud object storage URI if cloudpathlib is installed.

        Parameters
        ----------
        path : string
            Name of hdf5 file to which to export (if it exists, it is overwritten)
        export_standard_types : boolean, default False
            If True, then standard types are exported too (upon reimporting you
            should then set "ignore_standard_types" when initialising the network).
        **kwargs
            Extra arguments for pd.HDFStore to specify f.i. compression
            (default: complevel=4)

        Examples
        --------
        >>> n.export_to_hdf5("my_network.h5") # doctest: +SKIP

        See Also
        --------
        [pypsa.Network.export_to_netcdf][], [pypsa.Network.export_to_csv_folder][],
        [pypsa.Network.export_to_excel][]

        """
        kwargs.setdefault("complevel", 4)

        with _ExporterHDF5(path, **kwargs) as exporter:
            self._export_to_exporter(
                exporter,
                export_standard_types=export_standard_types,
            )

    def to_datarecord(self, con: DuckDBPyConnection | None = None) -> RecordLike:
        """Present the network as a datarecord `Record`.

        The record holds the whole network, in memory. To store a change over
        the revision the network was opened from, use
        [`commit`][pypsa.Network.commit].

        Requires the optional `datarecord` package
        (`pip install 'pypsa[datarecord]'`).

        Carriers that components name but `carriers` does not list come back as
        carriers when the record is read.

        Parameters
        ----------
        con : duckdb.DuckDBPyConnection, optional
            Connection the record's relations live on. Defaults to the one of
            `datarecord.Workspace.process()`.

        Returns
        -------
        RecordLike
            The record, ready for `datarecord`'s writers.

        Raises
        ------
        UnsupportedRecordError
            If the network cannot be stated as a record: snapshots that are
            not datetime, repeated or finer than a microsecond, names shared by
            several component types, or a series whose columns name no
            component of its type.
        ValueError
            If the network holds data a record has no place for, such as a
            custom time series of text.

        See Also
        --------
        [pypsa.Network.commit][]

        """
        from pypsa.network.io._common import require_datarecord  # noqa: PLC0415

        require_datarecord()
        from datarecord import Workspace  # noqa: PLC0415

        from pypsa.network.io.datarecord import PyPSA  # noqa: PLC0415

        return PyPSA.to_datarecord(
            cast("Network", self), con or Workspace.process().con
        )

    def commit(self, meta: dict[str, Any] | None = None) -> str:
        """Commit the network as a new revision over the one it was opened from.

        Only what changed against the parent revision is stored; attributes the
        network never read fall through to it. Afterwards the network sits on
        the new revision, so it can be read, edited and committed again.

        Requires the optional `datarecord` package
        (`pip install 'pypsa[datarecord]'`).

        Parameters
        ----------
        meta : dict, optional
            JSON-serialisable metadata stored with the revision.

        Returns
        -------
        str
            The id of the new revision.

        Raises
        ------
        ValueError
            If the network was not opened from a datarecord store revision.
        UnsupportedRecordError
            If the network cannot be stated as a record, as for
            [`export_to_datarecord`][pypsa.Network.export_to_datarecord].

        See Also
        --------
        [pypsa.Network.export_to_datarecord][]

        """
        if self._revision is None:
            if self._record is None:
                msg = (
                    "commit needs a network opened from a datarecord store; "
                    "create one with export_to_datarecord(path) and open it "
                    "with Network(path)"
                )
            else:
                msg = (
                    "commit needs a store revision, but this network was "
                    "opened from a record with no store revision (a plain "
                    "record folder, a Record or a Selection); create a store "
                    "with export_to_datarecord(path) and open it with "
                    "Network(path)"
                )
            raise ValueError(msg)

        from pypsa.network.io.datarecord import PyPSA  # noqa: PLC0415

        rev = self._revision
        layer = PyPSA.to_datarecord(
            cast("Network", self), rev.record.con, base=self._record
        )
        child = rev.store.commit(layer, parent=rev, meta=meta)
        self._rebind(child)
        return str(child.id)

    def _rebind(self, child: Any) -> None:
        """Point the network, and the lazy source of its components, at `child`."""
        self._revision = child
        self._record = child.record
        from pypsa.network.io.datarecord.lazy import RecordSource  # noqa: PLC0415

        sources = {id(c._source): c._source for c in self.components}
        for source in sources.values():
            if isinstance(source, RecordSource):
                source.rebind(child.record)

    def export_to_datarecord(self, path: str | Path) -> None:
        """Export the network to a new datarecord store with one root revision.

        PyPSA no longer writes plain record folders, but still reads them.
        Requires the optional `datarecord` package
        (`pip install 'pypsa[datarecord]'`).

        Carriers that components name but `carriers` does not list come back as
        carriers when the record is read.

        Parameters
        ----------
        path : string | Path
            Store folder to create, which must not exist.

        Raises
        ------
        FileExistsError
            If `path` exists.
        UnsupportedRecordError, ValueError
            If a record cannot hold the network, as for
            [`to_datarecord`][pypsa.Network.to_datarecord].

        """
        from pypsa.network.io._common import require_datarecord  # noqa: PLC0415

        require_datarecord()
        from datarecord import Workspace  # noqa: PLC0415

        if Path(path).exists():
            msg = f"cannot export to '{path}': it already exists"
            raise FileExistsError(msg)
        from pypsa.network.io.datarecord import PyPSA  # noqa: PLC0415

        ws = Workspace.process()
        ws.store(str(path)).commit(
            PyPSA.to_datarecord(cast("Network", self), ws.con), parent=None
        )

    def import_from_datarecord(
        self, path: str | Path | RecordLike, revision: str | None = None
    ) -> None:
        """Import network data from the datarecord folder at `path`, or from a record.

        Requires the optional `datarecord` package
        (`pip install 'pypsa[datarecord]'`). On a network without components
        the record is opened lazily and kept as `n.record`. On a network that
        already holds components the record is read eagerly and merged in;
        names already used by another component type are renamed and listed
        in `n.deduplicated_names`, names already used by the same type warn
        and are skipped.

        Parameters
        ----------
        path : string | Path | RecordLike
            Folder holding a datarecord's `manifest.json`, a datarecord store
            or one of its layer folders, or a record or a `Selection` of one
            (`record.select(...)`), narrowed before it is opened or merged.
        revision : string, optional
            Revision of the store at `path`, by full id or unique prefix. Only
            for a store, and needed if it has several leaf revisions. The network
            keeps the revision it opens, unless it is merged into components.

        """
        from pypsa.network.io._common import require_datarecord  # noqa: PLC0415

        require_datarecord()
        from datarecord import Workspace  # noqa: PLC0415

        from pypsa.network.io._datarecord_store import (  # noqa: PLC0415
            classify,
            open_revision,
        )
        from pypsa.network.io.datarecord import PyPSA  # noqa: PLC0415
        from pypsa.network.io.datarecord.source import _exported  # noqa: PLC0415
        from pypsa.network.io.datarecord.tool import (  # noqa: PLC0415
            refuse_earlier_pin_at,
        )

        record: RecordLike
        opened = None
        if isinstance(path, (str, os.PathLike)):
            kind = classify(path)
            if kind in ("store", "layer"):
                opened = open_revision(path, revision)
                record = opened.record
            elif revision is not None:
                msg = f"revision= is for a datarecord store, '{path}' is not one"
                raise ValueError(msg)
            else:
                refuse_earlier_pin_at(path)
                record = Workspace.process().at(str(path))
        elif revision is not None:
            msg = "revision= is for a store path, not for a record"
            raise ValueError(msg)
        else:
            record = path
        if not any(_exported(c) for c in self.components):
            PyPSA.open(record, into=cast("Network", self))
            self._revision = opened
            return

        with unchecked_names(self):
            self._merge_opened_record(PyPSA.open(record))
        self.deduplicated_names = deduplicate_names(self)

    def _merge_opened_record(self, built: Network) -> None:
        """Copy everything `built`, a network opened from a record, holds into `self`."""
        self.meta = built.meta
        self._registries = built._registries
        self._groups = {}
        if built._crs is not None:
            self._crs = built._crs
        self.name = built.name or self.name
        for attr in (
            "_objective",
            "_objective_constant",
            "_multi_invest",
            "_linearized_uc",
        ):
            if hasattr(built, attr):
                setattr(self, attr, getattr(built, attr))
        self.set_snapshots(built.snapshots)
        self.snapshot_weightings = built.snapshot_weightings
        if built.has_investment_periods:
            self.periods = built.investment_periods
            self._investment_periods_data = built._investment_periods_data
        if built.has_scenarios:
            self.scenarios = built.scenario_weightings["weight"]
        self.groups._copy_from(built.groups)

        imported = []
        for component in ["Bus", "Carrier"] + sorted(
            self.all_components - {"Bus", "Carrier"} - self.standard_type_components
        ):
            c = built.components[component]
            if c.static.empty:
                continue
            self._import_components_from_df(c.static, component)
            for attr, df in c.dynamic.items():
                if not df.empty:
                    self._import_series_from_df(df.copy(), component, attr)
            imported.append(c.list_name)
        logger.info("Imported network '%s' has %s", self.name, ", ".join(imported))

    def import_from_netcdf(
        self, path: str | Path | xr.Dataset, skip_time: bool = False
    ) -> None:
        """Import network data from netCDF file or xarray Dataset at `path`.

        `path` may also be a cloud object storage URI if cloudpathlib is installed.

        Parameters
        ----------
        path : string | Path | xr.Dataset
            Path to netCDF dataset or instance of xarray Dataset.
            The string could be a URL.
        skip_time : bool, default False
            Skip reading in time dependent attributes

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.import_from_netcdf("my_network.nc") # doctest: +SKIP

        """
        basename = "" if isinstance(path, xr.Dataset) else Path(path).name
        with _ImporterNetCDF(path=path) as importer:
            self._import_from_importer(importer, basename=basename, skip_time=skip_time)

    def export_to_netcdf(
        self,
        path: Path | str | None = None,
        export_standard_types: bool = False,
        compression: dict | None = None,
        float32: bool = False,
    ) -> xr.Dataset:
        r"""Export network and components to a netCDF file.

        Both static and series attributes of components are exported, but only
        if they have non-default values.

        If path does not already exist, it is created.

        If no path is passed, no file is exported, but the xarray.Dataset
        is still returned.

        Be aware that this cannot export boolean attributes on the Network
        class, e.g. n.my_bool = False is not supported by netCDF.

        Parameters
        ----------
        path : Path | string | None
            Name of netCDF file to which to export (if it exists, it is overwritten);
            if None is passed, no file is exported and only the xarray.Dataset is returned.
        export_standard_types : boolean, default False
            If True, then standard types are exported too (upon reimporting you
            should then set "ignore_standard_types" when initialising the network).
        compression : dict|None
            Compression level to use for all features which are being prepared.
            The compression is handled via xarray.Dataset.to_netcdf(...). For details see:
            [xarray.Dataset.to\_netcdf](https://docs.xarray.dev/en/stable/generated/xarray.Dataset.to_netcdf.html)
            An example compression directive is `{'zlib': True, 'complevel': 4}`.
            The default is None which disables compression.
        float32 : boolean, default False
            If True, typecasts values to float32.

        Returns
        -------
        ds : xarray.Dataset

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.export_to_netcdf("my_file.nc") # doctest: +SKIP

        See Also
        --------
        [pypsa.Network.export_to_hdf5][], [pypsa.Network.export_to_csv_folder][],
        [pypsa.Network.export_to_excel][]

        """
        with _ExporterNetCDF(path, compression, float32) as exporter:
            self._export_to_exporter(
                exporter, export_standard_types=export_standard_types
            )
            return exporter.ds

    def _import_components_from_df(
        self, df: pd.DataFrame, cls_name: str, overwrite: bool = False
    ) -> None:
        """Import components from a pandas DataFrame.

        If columns are missing then defaults are used.

        If extra columns are added, these are left in the resulting component dataframe.

        Parameters
        ----------
        df : pandas.DataFrame
            A DataFrame whose index is the names of the components and
            whose columns are the non-default attributes.
        cls_name : string
            Name of class of component, e.g. `"Line", "Bus", "Generator", "StorageUnit"`
        overwrite : bool, default False
            If True, overwrite existing components.

        """
        new_names = pd.Index(
            df.index.get_level_values(-1)
            if isinstance(df.index, pd.MultiIndex)
            else df.index
        ).astype(str)
        check_names_free(self, cls_name, new_names)

        if cls_name in ("Link", "Process"):
            _update_ports_component_attrs(self, where=df, c_name=cls_name)

        attrs = self.components[cls_name]["defaults"]
        non_static_attrs = attrs[~attrs.static]

        check_group_pointers(df, cls_name, self.groups._user_names)
        new_static, df = _typed_static(df, attrs)
        non_static_attrs_in_df = df.columns

        # Handle duplicates
        duplicated_components = self.c[cls_name].static.index.intersection(
            new_static.index
        )
        if len(duplicated_components) > 0:
            if not overwrite:
                logger.warning(
                    "The following %s are already defined and will be skipped "
                    "(use overwrite=True to overwrite): %s",
                    self.components[cls_name]["list_name"],
                    ", ".join(duplicated_components),
                )
                new_static = new_static.drop(duplicated_components)
            else:
                self.remove(cls_name, duplicated_components)

        # Read after remove, which replaces the frame rather than mutating it
        old_static = self.c[cls_name].static

        # Concatenate to new dataframe
        if not old_static.empty:
            new_static = pd.concat((old_static, new_static), sort=False)
            # The concat leaves NaN on the old rows for columns only the new rows carry
            added_cols = new_static.columns.difference(old_static.columns)
            fill = attrs["default"].reindex(added_cols).dropna()
            if not fill.empty:
                new_static = new_static.fillna(fill.to_dict())
            tags = new_static.columns.intersection(TAGS)
            new_static[tags] = new_static[tags].fillna("")

        new_static = _ordered_static(new_static, attrs, cls_name, self.crs)
        self.components[cls_name].static = new_static

        # Now deal with time-dependent properties

        dynamic = self.c[cls_name].dynamic
        for k in non_static_attrs_in_df:
            # If reading in outputs, fill the outputs
            dynamic[k] = dynamic[k].reindex(
                columns=new_static.index, fill_value=non_static_attrs.at[k, "default"]
            )
            if overwrite:
                dynamic[k].loc[:, df.index] = df.loc[:, k].values
            else:
                new_components = df.index.difference(duplicated_components)
                dynamic[k].loc[:, new_components] = df.loc[new_components, k].values

        self.components[cls_name].dynamic = dynamic

        # Run consistency checks
        check_for_unknown_buses(self, self.c[cls_name])

    def _import_series_from_df(
        self,
        df: pd.DataFrame,
        cls_name: str,
        attr: str,
        overwrite: bool = False,
    ) -> None:
        """Import time series from a pandas DataFrame.

        Parameters
        ----------
        df : pandas.DataFrame
            A DataFrame whose index is `n.snapshots` and
            whose columns are a subset of the relevant components.
        cls_name : string
            Name of class of component
        attr : string
            Name of time-varying series attribute
        overwrite : bool, default False
            If True, overwrite existing time series.

        """
        static = self.c[cls_name].static
        dynamic = self.c[cls_name].dynamic
        list_name = self.components[cls_name]["list_name"]

        if not overwrite:
            try:
                df = df.drop(df.columns.intersection(dynamic[attr].columns), axis=1)
            except KeyError:
                pass  # Don't drop any columns if the data doesn't exist yet

        # df.columns.names = ["name"] if not isinstance(df.index, pd.MultiIndex) else ["scenario", "name"]
        if isinstance(df.columns, pd.MultiIndex):
            df.columns.names = ["scenario", "name"]
        else:
            df.columns.names = ["name"]
        df = _coerce_string_dtypes(df)

        # Check if components exist in static df
        diff = df.columns.difference(static.index)
        if len(diff) > 0:
            logger.warning(
                "Components %s for attribute %s of %s are not in main components dataframe %s",
                diff,
                attr,
                cls_name,
                list_name,
            )

        # Get all attributes for the component
        attrs = self.components[cls_name]["defaults"]

        # Add all unknown attributes to the dataframe without any checks
        expected_attrs = attrs[lambda ds: ds.type.str.contains("series")].index
        if attr not in expected_attrs:
            if attr not in dynamic:
                dynamic[attr] = df
            else:
                existing = dynamic[attr]
                existing = existing.drop(
                    existing.columns.intersection(df.columns), axis=1
                )
                dynamic[attr] = pd.concat([existing, df], axis=1)
            return

        # Check if any snapshots are missing
        diff = self.snapshots.difference(df.index)
        if len(diff):
            logger.warning(
                "Snapshots %s are missing from %s of %s. Filling with default value '%s'",
                diff,
                attr,
                cls_name,
                attrs.loc[attr].default,
            )
            df = df.reindex(self.snapshots, fill_value=attrs.loc[attr].default)

        if not attrs.loc[attr].static:
            # Preserve static component order for consistency
            ordered_columns = _sort_attrs(
                df.columns.union(static.index),
                static.index,
            )
            dynamic[attr] = dynamic[attr].reindex(
                columns=ordered_columns,
                fill_value=attrs.loc[attr].default,
            )
        else:
            # Preserve existing dynamic order for static attrs
            ordered_columns = _sort_attrs(
                df.columns.union(dynamic[attr].columns),
                dynamic[attr].columns,
            )
            dynamic[attr] = dynamic[attr].reindex(columns=ordered_columns)

        dynamic[attr].loc[self.snapshots, df.columns] = df.loc[
            self.snapshots, df.columns
        ]

    @staticmethod
    def _normalize_breakpoints(
        piecewise_df: pd.DataFrame, piecewise_attrs: pd.Series
    ) -> pd.DataFrame:
        """Sort segment rows by x-coordinate and align ragged curves with trailing NaNs."""
        x_attr, y_attr = piecewise_attrs.x, piecewise_attrs.y

        def __normalize(curve: pd.DataFrame) -> pd.DataFrame:
            filled = curve.notna().any()
            has_later = filled.iloc[::-1].cummax().iloc[::-1]
            if (gap := ~filled & has_later).any():
                msg = (
                    f"Piecewise '{y_attr}' segments for component '{curve.name}' contain "
                    f"non-trailing missing breakpoint rows: {gap[gap].index.tolist()}."
                )
                raise ValueError(msg)
            if (partial := filled & curve.isna().any()).any():
                msg = (
                    f"Piecewise '{y_attr}' segments for component '{curve.name}' have "
                    f"incomplete breakpoint data at rows: {partial[partial].index.tolist()}."
                )
                raise ValueError(msg)
            return curve.loc[:, filled].sort_values(
                (curve.name, x_attr), axis=1, kind="mergesort"
            )

        return (
            piecewise_df.T.groupby(level="name", group_keys=False)
            .apply(__normalize)
            .T.reset_index(drop=True)
            .rename_axis(index="breakpoint")
        )

    def _import_piecewise_from_df(
        self,
        df: pd.DataFrame,
        cls_name: str,
        attr: str,
        is_extendable: pd.Series | None = None,
        overwrite: bool = False,
    ) -> None:
        """Import piecewise breakpoint data from a pandas DataFrame.

        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame with MultiIndex columns ``(name, attribute)`` where the
            attribute level holds ``[x_attr, attr]`` (the x-axis coordinate and
            the y-axis attribute) and whose index is the breakpoint number.
        cls_name : str
            Component class name, e.g. ``"Generator"``.
        attr : str
            Piecewise y-axis attribute name, e.g. ``"efficiency"``.
        is_extendable : pd.Series or None, default None
            If Series, a boolean series where True = extendable.
            if None, it is inferred from the component's extendables.
        overwrite : bool, default False
            If True, replace existing breakpoint data for the component.

        """
        idx_name = "breakpoint"
        col_names = ["name", "attribute"]
        c = self.c[cls_name]
        pw_attr = c._piecewise_schema(attr)
        if pw_attr.empty:
            valid_attrs = piecewise_attrs(cls_name).y.unique().tolist()
            msg = (
                f"'{attr}' is not a recognised piecewise attribute for {cls_name}. "
                f"Known piecewise attributes: {valid_attrs}."
            )
            raise ValueError(msg)

        x_attr = pw_attr.x

        # df must have MultiIndex columns (name, attribute) with x_attr and attr present
        if not isinstance(df.columns, pd.MultiIndex):
            msg = (
                "Pass a MultiIndex-columned DataFrame to _import_piecewise_from_df "
                "with levels ['name', 'attribute']. Use network.add() for the "
                "user-facing interface."
            )
            raise TypeError(msg)

        df.index = df.index.set_names(idx_name)
        df.columns = df.columns.set_names(col_names)

        df = self._normalize_breakpoints(df, pw_attr)
        if not pw_attr.allow_extendable:
            new_names = df.columns.unique("name")
            if is_extendable is not None:
                extendable_i = is_extendable[is_extendable].index
            else:
                extendable_i = self.c[cls_name].extendables
            bad = new_names.intersection(extendable_i)
            if not bad.empty:
                msg = (
                    f"Piecewise '{attr}' breakpoints are not supported for extendable "
                    f"components (fixed p_nom required). Extendable components: "
                    f"{bad.tolist()}."
                )
                raise ValueError(msg)
        if pw_attr.y in ("rate", "efficiency"):
            curve = df.xs(attr, level="attribute", axis=1)
            is_pos = ((curve >= 0) | curve.isna()).all()
            is_neg = ((curve <= 0) | curve.isna()).all()
            if not (bad := curve.columns[~(is_pos | is_neg)]).empty:
                msg = f"Cannot mix positive and negative values for piecewise {attr} curves of {c} components {bad.tolist()}"
                raise NotImplementedError(msg)

        if (bad := df.loc[0].loc[pd.IndexSlice[:, x_attr]] > 0).any():
            equivalents = {"p_pu": "p_min_pu", "p_nom": "p_nom_min"}
            msg = (
                f"Piecewise '{attr}' curves must start at {x_attr}=0. "
                f"Otherwise, you implicitly bound {x_attr} from below (equivalent to setting {equivalents.get(x_attr)}). "
                f"Even if you are explicitly bounding from below, you should still set a breakpoint at (0, 0)."
                f"Affected components: {bad[bad].index.tolist()}."
            )
            raise ValueError(msg)
        if (
            x_attr.endswith("_pu")
            and (bad := df.iloc[-1].loc[pd.IndexSlice[:, x_attr]].ffill() < 1).any()
        ):
            equivalents = {"p_pu": "p_max_pu"}
            msg = (
                f"Piecewise '{attr}' curves must end at {x_attr}=1. "
                f"Otherwise, you implicitly bound {x_attr} from above (equivalent to setting {equivalents.get(x_attr)}). "
                f"Even if you are explicitly bounding from above, you should still set a breakpoint at (1, <y-value>)."
                f"Affected components: {bad[bad].index.tolist()}."
            )
            raise ValueError(msg)
        if (bad := df.loc[0].loc[pd.IndexSlice[:, attr]] > 0).any():
            preamble: str
            if "cost" in attr:
                preamble = (
                    "Piecewise '%s' values price the increment from the previous breakpoint, so the y-value at x=0 spans zero width and will be ignored. "
                    "To set the y-value for the first segment, set the value on the second breakpoint instead, e.g. {0.0: 0.0, 0.5: 40.0} for a '%s' of 40 up to 0.5 '%s'."
                )
            else:
                preamble = (
                    "A non-zero y value at x=0 for piecewise '%s' will be ignored when the piecewise constraint is defined since y values are denormalised using x values. "
                    "To approximate '%s' as non-zero at '%s'=0, consider setting it at a very small x value instead, e.g. {0.0: 0.0, 0.001: 10, 0.5: 40.0}."
                )
            msg = preamble + " Affected components: %s."
            logger.warning(msg, attr, attr, x_attr, bad[bad].index.tolist())
        piecewise = self.c[cls_name].piecewise

        if attr not in piecewise:
            piecewise[attr] = pd.DataFrame(
                index=pd.Index([], name=idx_name, dtype=int),
                columns=pd.MultiIndex.from_tuples([], names=col_names),
                dtype=float,
            )

        existing = piecewise[attr]

        attribute_values = df.columns.unique("attribute")
        if not attribute_values.symmetric_difference([x_attr, attr]).empty:
            msg = (
                f"DataFrame for piecewise attribute '{attr}' must have attribute "
                f"level values ['{x_attr}', '{attr}']. Got: {sorted(attribute_values)}."
            )
            raise ValueError(msg)

        # Keep one curve per component: the new one only if overwrite is set
        new_names = df.columns.unique("name")
        old_names = existing.columns.unique("name")
        if overwrite:
            existing = existing.drop(columns=new_names, level="name", errors="ignore")
        else:
            df = df.drop(columns=old_names, level="name", errors="ignore")

        # Align piecewise indices: union of existing and new
        all_piecewise = existing.index.union(df.index)
        existing = existing.reindex(all_piecewise)
        df = df.reindex(all_piecewise)

        piecewise[attr] = pd.concat([existing, df], axis=1)

    @deduplicating_import
    def import_from_pypower_ppc(
        self, ppc: dict, overwrite_zero_s_nom: float | None = None
    ) -> None:
        """Import network from PYPOWER PPC dictionary format version 2.

        Converts all baseMVA to base power of 1 MVA.

        For the meaning of the pypower indices, see also pypower/idx_*.

        Parameters
        ----------
        ppc : PYPOWER PPC dict
            PYPOWER PPC dictionary to import from.
        overwrite_zero_s_nom : Float or None, default None
            If a float, all branches with s_nom of 0 will be set to this value.

        Examples
        --------
        >>> from pypower.api import case30 # doctest: +SKIP
        >>> ppc = case30() # doctest: +SKIP
        >>> n.import_from_pypower_ppc(ppc) # doctest: +SKIP

        """
        version = ppc["version"]
        if int(version) != 2:
            logger.warning(
                "Warning, importing from PYPOWER may not work if PPC version is not 2!"
            )

        logger.warning(
            "Warning: Note that when importing from PYPOWER, some PYPOWER features not supported: areas, gencosts, component status"
        )

        baseMVA = ppc["baseMVA"]

        # add buses

        # integer numbering will be bus names
        index = np.array(ppc["bus"][:, 0], dtype=int)

        columns = [
            "type",
            "Pd",
            "Qd",
            "Gs",
            "Bs",
            "area",
            "v_mag_pu_set",
            "v_ang_set",
            "v_nom",
            "zone",
            "v_mag_pu_max",
            "v_mag_pu_min",
        ]

        pdf = {
            "buses": pd.DataFrame(
                index=index,
                columns=columns,
                data=ppc["bus"][:, 1 : len(columns) + 1],
            )
        }
        if (pdf["buses"]["v_nom"] == 0.0).any():
            logger.warning(
                "Warning, some buses have nominal voltage of 0., setting the nominal voltage of these to 1."
            )
            pdf["buses"].loc[pdf["buses"]["v_nom"] == 0.0, "v_nom"] = 1.0

        # rename controls
        controls = ["", "PQ", "PV", "Slack"]
        pdf["buses"]["control"] = (
            pdf["buses"].pop("type").map(lambda i: controls[int(i)])
        )

        # add loads for any buses with Pd or Qd
        pdf["loads"] = pdf["buses"].loc[
            pdf["buses"][["Pd", "Qd"]].any(axis=1), ["Pd", "Qd"]
        ]
        pdf["loads"]["bus"] = pdf["loads"].index
        pdf["loads"] = pdf["loads"].rename(columns={"Qd": "q_set", "Pd": "p_set"})
        pdf["loads"].index = [f"L{str(i)}" for i in range(len(pdf["loads"]))]

        # add shunt impedances for any buses with Gs or Bs

        shunt = pdf["buses"].loc[
            pdf["buses"][["Gs", "Bs"]].any(axis=1), ["v_nom", "Gs", "Bs"]
        ]

        # base power for shunt is 1 MVA, so no need to rebase here
        shunt["g"] = shunt["Gs"] / shunt["v_nom"] ** 2
        shunt["b"] = shunt["Bs"] / shunt["v_nom"] ** 2
        pdf["shunt_impedances"] = shunt.reindex(columns=["g", "b"])
        pdf["shunt_impedances"]["bus"] = pdf["shunt_impedances"].index
        pdf["shunt_impedances"].index = [
            f"S{str(i)}" for i in range(len(pdf["shunt_impedances"]))
        ]

        # add gens

        # it is assumed that the pypower p_max is the p_nom

        # could also do gen.p_min_pu = p_min/p_nom

        columns = [
            "bus",
            "p_set",
            "q_set",
            "q_max",
            "q_min",
            "v_set_pu",
            "mva_base",
            "status",
            "p_nom",
            "p_min",
            "Pc1",
            "Pc2",
            "Qc1min",
            "Qc1max",
            "Qc2min",
            "Qc2max",
            "ramp_agc",
            "ramp_10",
            "ramp_30",
            "ramp_q",
            "apf",
        ]

        index_list = [f"G{str(i)}" for i in range(len(ppc["gen"]))]

        pdf["generators"] = pd.DataFrame(
            index=index_list, columns=columns, data=ppc["gen"][:, : len(columns)]
        )

        # make sure bus name is an integer
        pdf["generators"]["bus"] = np.array(ppc["gen"][:, 0], dtype=int)

        # add branchs
        ## branch data
        # fbus, tbus, r, x, b, rateA, rateB, rateC, ratio, angle, status, angmin, angmax

        columns = [
            "bus0",
            "bus1",
            "r",
            "x",
            "b",
            "s_nom",
            "rateB",
            "rateC",
            "tap_ratio",
            "phase_shift",
            "status",
            "v_ang_min",
            "v_ang_max",
        ]

        pdf["branches"] = pd.DataFrame(
            columns=columns, data=ppc["branch"][:, : len(columns)]
        )

        pdf["branches"]["original_index"] = pdf["branches"].index

        pdf["branches"]["bus0"] = pdf["branches"]["bus0"].astype(int)
        pdf["branches"]["bus1"] = pdf["branches"]["bus1"].astype(int)

        # s_nom = 0 indicates an unconstrained line
        zero_s_nom = pdf["branches"]["s_nom"] == 0.0
        if zero_s_nom.any():
            if overwrite_zero_s_nom is not None:
                pdf["branches"].loc[zero_s_nom, "s_nom"] = overwrite_zero_s_nom
            else:
                logger.warning(
                    "Warning: there are %d branches with s_nom equal to zero, they will probably lead to infeasibilities and should be replaced with a high value using the `overwrite_zero_s_nom` argument.",
                    zero_s_nom.sum(),
                )

        # determine bus voltages of branches to detect transformers
        v_nom = pdf["branches"].bus0.map(pdf["buses"].v_nom)
        v_nom_1 = pdf["branches"].bus1.map(pdf["buses"].v_nom)

        # split branches into transformers and lines
        transformers = (
            (v_nom != v_nom_1)
            | (
                (pdf["branches"].tap_ratio != 0.0) & (pdf["branches"].tap_ratio != 1.0)
            )  # NB: PYPOWER has strange default of 0. for tap ratio
            | (pdf["branches"].phase_shift != 0)
        )
        pdf["transformers"] = pd.DataFrame(pdf["branches"][transformers])
        pdf["lines"] = pdf["branches"][~transformers].drop(
            ["tap_ratio", "phase_shift"], axis=1
        )

        # convert transformers from base baseMVA to base s_nom
        pdf["transformers"]["r"] = (
            pdf["transformers"]["r"] * pdf["transformers"]["s_nom"] / baseMVA
        )
        pdf["transformers"]["x"] = (
            pdf["transformers"]["x"] * pdf["transformers"]["s_nom"] / baseMVA
        )
        pdf["transformers"]["b"] = (
            pdf["transformers"]["b"] * baseMVA / pdf["transformers"]["s_nom"]
        )

        # correct per unit impedances
        pdf["lines"]["r"] = v_nom**2 * pdf["lines"]["r"] / baseMVA
        pdf["lines"]["x"] = v_nom**2 * pdf["lines"]["x"] / baseMVA
        pdf["lines"]["b"] = pdf["lines"]["b"] * baseMVA / v_nom**2

        if (pdf["transformers"]["tap_ratio"] == 0.0).any():
            logger.warning(
                "Warning, some transformers have a tap ratio of 0., setting the tap ratio of these to 1."
            )
            pdf["transformers"].loc[
                pdf["transformers"]["tap_ratio"] == 0.0, "tap_ratio"
            ] = 1.0

        # name them nicely
        pdf["transformers"].index = [
            f"T{str(i)}" for i in range(len(pdf["transformers"]))
        ]
        pdf["lines"].index = [f"L{str(i)}" for i in range(len(pdf["lines"]))]

        # TODO

        ##-----  OPF Data  -----##
        ## generator cost data
        # 1 startup shutdown n x1 y1 ... xn yn
        # 2 startup shutdown n c(n-1) ... c0

        for component in [
            "Bus",
            "Load",
            "Generator",
            "Line",
            "Transformer",
            "ShuntImpedance",
        ]:
            self.add(
                component,
                pdf[self.components[component]["list_name"]].index,
                **pdf[self.components[component]["list_name"]],
            )

        self.c.generators.static["control"] = self.c.generators.static.bus.map(
            self.c.buses.static["control"]
        )

        # for consistency with pypower, take the v_mag set point from the generators
        self.c.buses.static.loc[self.c.generators.static.bus, "v_mag_pu_set"] = (
            np.asarray(self.c.generators.static["v_set_pu"])
        )

    @deduplicating_import
    def import_from_pandapower_net(
        self,
        net: pandapowerNet,
        extra_line_data: bool = False,
        use_pandapower_index: bool = False,
    ) -> None:
        """Import PyPSA network from pandapower net.

        Importing from pandapower is still in beta;
        not all pandapower components are supported.

        Unsupported features include:
        - three-winding transformers
        - switches
        - in_service status and
        - tap positions of transformers

        Parameters
        ----------
        net : pandapower network
            pandapower network to import from.
        extra_line_data : boolean, default: False
            if True, the line data for all parameters is imported instead of only the type
        use_pandapower_index : boolean, default: False
            if True, use integer numbers which is the pandapower index standard
            if False, use any net.name as index (e.g. 'Bus 1' (str) or 1 (int))

        Examples
        --------
        >>> n.import_from_pandapower_net(net) # doctest: +SKIP
        OR

        >>> import pandapower as pp # doctest: +SKIP
        >>> import pandapower.networks as pn # doctest: +SKIP
        >>> net = pn.create_cigre_network_mv(with_der='all') # doctest: +SKIP
        >>> n = pypsa.Network()
        >>> n.import_from_pandapower_net(net, extra_line_data=True)  # doctest: +SKIP

        """
        logger.warning(
            "Warning: Importing from pandapower is still in beta; not all pandapower data is supported.\nUnsupported features include: three-winding transformers, switches, in_service status, shunt impedances and tap positions of transformers."
        )

        d = {
            "Bus": pd.DataFrame(
                {"v_nom": net.bus.vn_kv.values, "v_mag_pu_set": 1.0},
                index=net.bus.name,
            )
        }

        d["Bus"].loc[net.bus.name.loc[net.gen.bus].values, "v_mag_pu_set"] = (
            net.gen.vm_pu.values  # fmt: skip
        )

        d["Bus"].loc[net.bus.name.loc[net.ext_grid.bus].values, "v_mag_pu_set"] = (
            net.ext_grid.vm_pu.values  # fmt: skip
        )

        d["Load"] = pd.DataFrame(
            {
                "p_set": (net.load.scaling * net.load.p_mw).values,
                "q_set": (net.load.scaling * net.load.q_mvar).values,
                "bus": net.bus.name.loc[net.load.bus].values,
            },
            index=net.load.name,
        )

        # deal with PV generators
        _tmp_gen = pd.DataFrame(
            {
                "p_set": (net.gen.scaling * net.gen.p_mw).values,
                "q_set": 0.0,
                "bus": net.bus.name.loc[net.gen.bus].values,
                "control": "PV",
            },
            index=net.gen.name,
        )

        # deal with PQ "static" generators
        _tmp_sgen = pd.DataFrame(
            {
                "p_set": (net.sgen.scaling * net.sgen.p_mw).values,
                "q_set": (net.sgen.scaling * net.sgen.q_mvar).values,
                "bus": net.bus.name.loc[net.sgen.bus].values,
                "control": "PQ",
            },
            index=net.sgen.name,
        )

        _tmp_ext_grid = pd.DataFrame(
            {
                "control": "Slack",
                "p_set": 0.0,
                "q_set": 0.0,
                "bus": net.bus.name.loc[net.ext_grid.bus].values,
            },
            index=net.ext_grid.name.fillna("External Grid"),
        )

        # concat all generators and index according to option
        d["Generator"] = pd.concat(
            [_tmp_gen, _tmp_sgen, _tmp_ext_grid], ignore_index=use_pandapower_index
        )

        if extra_line_data is False:
            d["Line"] = pd.DataFrame(
                {
                    "type": net.line.std_type.values,
                    "bus0": net.bus.name.loc[net.line.from_bus].values,
                    "bus1": net.bus.name.loc[net.line.to_bus].values,
                    "length": net.line.length_km.values,
                    "num_parallel": net.line.parallel.values,
                },
                index=net.line.name,
            )
        else:
            r = net.line.r_ohm_per_km.values * net.line.length_km.values
            x = net.line.x_ohm_per_km.values * net.line.length_km.values
            # capacitance values from pandapower in nF; transformed here:
            f = net.f_hz
            b = net.line.c_nf_per_km.values * net.line.length_km.values * 1e-9
            b = b * 2 * math.pi * f

            u = net.bus.vn_kv.loc[net.line.from_bus].values
            s_nom = u * net.line.max_i_ka.values

            d["Line"] = pd.DataFrame(
                {
                    "r": r,
                    "x": x,
                    "b": b,
                    "s_nom": s_nom,
                    "bus0": net.bus.name.loc[net.line.from_bus].values,
                    "bus1": net.bus.name.loc[net.line.to_bus].values,
                    "length": net.line.length_km.values,
                    "num_parallel": net.line.parallel.values,
                },
                index=net.line.name,
            )

        # check, if the trafo is based on a standard-type:
        if net.trafo.std_type.any():
            d["Transformer"] = pd.DataFrame(
                {
                    "type": net.trafo.std_type.values,
                    "bus0": net.bus.name.loc[net.trafo.hv_bus].values,
                    "bus1": net.bus.name.loc[net.trafo.lv_bus].values,
                    "tap_position": net.trafo.tap_pos.values,
                },
                index=net.trafo.name,
            )
        else:
            s_nom = net.trafo.sn_mva.values

            # PyPSA expects impedances and admittances on the transformer rating.
            z = net.trafo.vk_percent.values / 100.0
            r = net.trafo.vkr_percent.values / 100.0
            x = np.sqrt(z**2 - r**2)

            y = net.trafo.i0_percent.values / 100.0
            g = net.trafo.pfe_kw.values / (1000.0 * s_nom)
            b = -np.sqrt(np.clip(y**2 - g**2, 0, None))

            d["Transformer"] = pd.DataFrame(
                {
                    "phase_shift": net.trafo.shift_degree.values,
                    "s_nom": s_nom,
                    "bus0": net.bus.name.loc[net.trafo.hv_bus].values,
                    "bus1": net.bus.name.loc[net.trafo.lv_bus].values,
                    "r": r,
                    "x": x,
                    "g": g,
                    "b": b,
                    "tap_position": net.trafo.tap_pos.values,
                },
                index=net.trafo.name,
            )
        d["Transformer"] = d["Transformer"].fillna(0)

        # documented at https://docs.pypsa.org/latest/user-guide/components/shunt-impedances
        g_shunt = net.shunt.p_mw.values / net.shunt.vn_kv.values**2
        b_shunt = -net.shunt.q_mvar.values / net.shunt.vn_kv.values**2

        d["ShuntImpedance"] = pd.DataFrame(
            {
                "bus": net.bus.name.loc[net.shunt.bus].values,
                "g": g_shunt,
                "b": b_shunt,
            },
            index=net.shunt.name,
        )
        d["ShuntImpedance"] = d["ShuntImpedance"].fillna(0)

        for component_name in [
            "Bus",
            "Load",
            "Generator",
            "Line",
            "Transformer",
            "ShuntImpedance",
        ]:
            self.add(component_name, d[component_name].index, **d[component_name])

        # amalgamate buses connected by closed switches

        bus_switches = net.switch[(net.switch.et == "b") & net.switch.closed]

        bus_switches["stays"] = bus_switches.bus.map(net.bus.name)
        bus_switches["goes"] = bus_switches.element.map(net.bus.name)

        to_replace = pd.Series(bus_switches.stays.values, bus_switches.goes.values)

        for i in to_replace.index:
            self.remove("Bus", i)

        for component in self.components[["Generator", "Load", "ShuntImpedance"]]:
            if component.empty:
                continue
            component.static.replace({"bus": to_replace}, inplace=True)

        for component in self.components[["Line", "Transformer"]]:
            if component.empty:
                continue
            component.static.replace({"bus0": to_replace}, inplace=True)
            component.static.replace({"bus1": to_replace}, inplace=True)
