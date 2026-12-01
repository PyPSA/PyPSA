# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Shared helpers for the network import and export modules."""

from __future__ import annotations

import functools
import logging
import tempfile
import warnings
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, overload
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from pypsa._future import future_flag
from pypsa._options import options
from pypsa.common import check_optional_dependency

try:
    from cloudpathlib import AnyPath as Path
except ImportError:
    from pathlib import Path
if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from typing import Self

    import xarray as xr

    from pypsa import Network
logger = logging.getLogger(__name__)


def _coerce_string_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce `StringDtype` indices, columns and values to `object` dtype.

    Pre-1.3 behaviour, kept behind `options.future.string_dtype` until 2.0.
    """
    if future_flag("string_dtype"):
        return df

    def _coerce_axis(axis: pd.Index) -> pd.Index:
        if isinstance(axis, pd.MultiIndex):
            new_levels = [
                level.astype(object)
                if isinstance(level.dtype, pd.StringDtype)
                else level
                for level in axis.levels
            ]
            if any(
                nl is not ol for nl, ol in zip(new_levels, axis.levels, strict=True)
            ):
                axis = axis.set_levels(new_levels)
            return axis
        if isinstance(axis.dtype, pd.StringDtype):
            return axis.astype(object)
        return axis

    df.index = _coerce_axis(df.index)
    df.columns = _coerce_axis(df.columns)
    str_cols = [
        col for col, dtype in df.dtypes.items() if isinstance(dtype, pd.StringDtype)
    ]
    if str_cols:
        df[str_cols] = df[str_cols].astype(object)
    return df


def _get_safe_excel_sheet_name(sheet_name: str) -> str:
    """Convert sheet name to/from safe version for Excel's 31-character limit.

    Works bidirectionally - converts long names to short and short back to long. Only
    built-in mappings are handled, other names are returned unchanged and need to be
    handled by the user (via UserWarning from openpyxl).
    """
    mappings = {
        "storage_units-state_of_charge_set": "storage_units-soc_set",
        "storage_units-efficiency_dispatch": "storage_units-eff_dispatch",
        "generators-marginal_cost_piecewise": "generators-marginal_cost_pw",
        "generators-capital_cost_piecewise": "generators-capital_cost_pw",
        "processes-capital_cost_piecewise": "processes-capital_cost_pw",
        "processes-marginal_cost_piecewise": "processes-marginal_cost_pw",
        "storage_units-capital_cost_piecewise": "storage_units-capital_cost_pw",
        "storage_units-marginal_cost_piecewise": "storage_units-marginal_cost_pw",
        "transformers-capital_cost_piecewise": "transformers-capital_cost_pw",
    }

    if sheet_name in mappings:
        return mappings[sheet_name]

    for long_name, short_name in mappings.items():
        if sheet_name == short_name:
            return long_name

    return sheet_name


@overload
def _retrieve_from_url(
    url: str, io_function: Callable[[Path], pd.read_excel]
) -> pd.DataFrame: ...


@overload
def _retrieve_from_url(
    url: str, io_function: Callable[[Path], pd.HDFStore | xr.Dataset]
) -> Network: ...


@functools.lru_cache(maxsize=128)
def _retrieve_from_url(url: str, io_function: Callable) -> pd.DataFrame | Network:
    # Check if network requests are allowed
    if not options.get_option("general.allow_network_requests"):
        msg = "Network requests are disabled. Set `pypsa.options.general.allow_network_requests = True` to enable URL loading."
        raise ValueError(msg)

    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        file_path = Path(temp_file.name)
        logger.info("Retrieving network data from %s.", url)
        if not url.startswith("http"):
            msg = f"Invalid URL: {url}"
            raise ValueError(msg)
        try:
            urlretrieve(url, file_path)  # noqa: S310
        except Exception as e:
            msg = f"Failed to retrieve network data from {url}: {e}"
            raise ValueError(msg) from e
        return io_function(file_path)


class _ImpExper:
    """Base class for importers and exporters."""

    ds: Any = None

    def __enter__(self) -> Self:
        """Enter the context manager."""
        if self.ds is not None:
            self.ds = self.ds.__enter__()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_val: object,
        exc_tb: object,
    ) -> None:
        """Exit the context manager."""
        if exc_type is None:
            self.finish()

        if self.ds is not None:
            self.ds.__exit__(exc_type, exc_val, exc_tb)

    @abstractmethod
    def finish(self) -> None:
        """Post-processing when process is finished."""


class _Exporter(_ImpExper):
    """_Exporter class."""

    path: Path

    def remove_static(self, list_name: str) -> None:
        """Remove static components data."""

    def remove_series(self, list_name: str, attr: str) -> None:
        """Remove dynamic components data."""

    def remove_piecewise(self, list_name: str, attr: str) -> None:
        """Remove piecewise component data."""

    @abstractmethod
    def save_attributes(self, attrs: dict) -> None:
        """Save generic network attributes."""

    @abstractmethod
    def save_meta(self, meta: dict) -> None:
        """Save meta data (`n.meta`)."""

    @abstractmethod
    def save_crs(self, crs: dict) -> None:
        """Save CRS of shapes of network."""

    @abstractmethod
    def save_registries(self, registries: dict) -> None:
        """Save registries of network (`n._registries`), nothing where they are empty."""

    @abstractmethod
    def save_snapshots(self, snapshots: Sequence) -> None:
        """Save snapshots data."""

    @abstractmethod
    def save_investment_periods(self, investment_periods: pd.Index) -> None:
        """Save investment periods data."""

    @abstractmethod
    def save_scenarios(self, scenarios: pd.DataFrame) -> None:
        """Save scenarios data."""

    @abstractmethod
    def save_static(self, list_name: str, df: pd.DataFrame) -> None:
        """Save static components data."""

    @abstractmethod
    def save_series(self, list_name: str, attr: str, df: pd.DataFrame) -> None:
        """Save dynamic components data."""

    @abstractmethod
    def save_piecewise(self, list_name: str, attr: str, df: pd.DataFrame) -> None:
        """Save piecewise component data."""


class _Importer(_ImpExper):
    """Importer class."""

    @abstractmethod
    def get_registries(self) -> dict:
        """Get registries of network (`n._registries`), empty where none are saved."""

    def get_scenarios(self) -> pd.DataFrame | None:
        return None


def _sort_attrs(
    axis_labels: pd.Index, attrs_list: Sequence[str] | pd.Index
) -> pd.Index:
    """Order axis labels to match a desired attribute sequence.

    Parameters
    ----------
    axis_labels : pandas.Index
        Original axis labels that should be reordered.
    attrs_list : Sequence[str] | pandas.Index
        Desired ordering given as an ordered collection of attribute names.

    Returns
    -------
    pandas.Index
        `axis_labels` with the attributes appearing in `attrs_list` first and
        in the same order. Attributes missing from `attrs_list` follow in their
        original order while names not present in `axis_labels` are ignored.

    """
    if axis_labels.empty or len(attrs_list) == 0:
        return axis_labels

    attrs_index = (
        attrs_list if isinstance(attrs_list, pd.Index) else pd.Index(attrs_list)
    )
    existing = attrs_index.intersection(axis_labels, sort=False)
    if existing.empty:
        return axis_labels

    remaining = axis_labels.difference(attrs_index, sort=False)
    target = existing.union(remaining, sort=False)

    if axis_labels.equals(target):
        return axis_labels

    return target


def _apply_snapshots_import(n: Network, df: pd.DataFrame) -> None:
    """Set snapshots and snapshot weightings from an imported axis table.

    Built entirely from public surface (`set_snapshots`, `snapshot_weightings`).

    Notes
    -----
    - [consuming a record](https://energy-models.github.io/datarecord/design/tools/)

    """
    snapshot_levels = {"period", "timestep", "snapshot"}.intersection(df.columns)
    if snapshot_levels:
        df = df.set_index(sorted(snapshot_levels))
    n.set_snapshots(df.index)

    cols = ["objective", "stores", "generators"]
    if not df.columns.intersection(cols).empty:
        existing_cols = [c for c in cols if c in df.columns]
        n.snapshot_weightings = df.reindex(index=n.snapshots, columns=existing_cols)
    elif "weightings" in df.columns:
        n.snapshot_weightings = df["weightings"].reindex(n.snapshots)


def _broadcast_standard_types(n: Network) -> None:
    """Broadcast standard-type static tables across scenarios after import.

    Notes
    -----
    - [consuming a record](https://energy-models.github.io/datarecord/design/tools/)

    """
    for component in n.standard_type_components:
        comp = n.components[component]
        if n.has_scenarios and not isinstance(comp.static.index, pd.MultiIndex):
            comp.static = pd.concat(
                dict.fromkeys(n.scenarios, comp.static), names=["scenario"]
            )


def _collect_network_attributes(
    n: Network, skip: Collection[str] = ()
) -> dict[str, Any]:
    """Return the serializable scalar network attributes (incl. `name`, `pypsa_version`).

    Parameters
    ----------
    n : pypsa.Network
        Network to read.
    skip : Collection[str]
        Attribute names to leave out on top of the always-skipped ones
        (the record's `meta` carries `srid` in full, for example).

    Notes
    -----
    - [consuming a record](https://energy-models.github.io/datarecord/design/tools/)

    """
    numpy_types = tuple(np.sctypeDict.values())
    allowed_types = (float, int, bool, str)
    skip_attrs = {
        "component_attrs",
        "df",
        "pnl",
        "static",
        "dynamic",
        "iterate_components",
        "_name",
        "_pypsa_version",
        "_names_unchecked",
        "deduplicated_names",
        # Component frames are no scalars, and getting one reads it.
        *(c.list_name for c in n.components),
        *skip,
    }

    attrs: dict[str, Any] = {}
    for attr in dir(n):
        if attr.startswith("__") or attr in skip_attrs:
            continue
        # Skip read-only properties (except pypsa_version) without invoking
        # their getters, which may emit warnings (e.g. model, objective).
        prop = getattr(type(n), attr, None)
        if isinstance(prop, property) and prop.fset is None and attr != "pypsa_version":
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*component_attrs is deprecated as of 1\.0.*",
                category=DeprecationWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=r".*the API for how to access components data has changed.*",
                category=DeprecationWarning,
            )
            value = getattr(n, attr)
        if isinstance(value, numpy_types):
            attrs[attr] = value.item()
        elif isinstance(value, allowed_types):
            attrs[attr] = value
    return attrs


def _apply_network_attributes(n: Network, attrs: dict[str, Any]) -> None:
    """Apply scalar network attributes read back from a record.

    Stripped of the version-compat warnings and PyPI update check a file
    import also does: those are for a human importing a file written by an
    older PyPSA, and have nothing to check here since `to_datarecord` and this
    function always agree on what `attrs` holds.

    Notes
    -----
    - [consuming a record](https://energy-models.github.io/datarecord/design/tools/)

    """
    attrs = dict(attrs)
    name = attrs.pop("name", None)
    if name is not None:
        n.name = name
    attrs.pop("pypsa_version", None)
    for attr, value in attrs.items():
        if attr in ("model", "objective", "objective_constant"):
            setattr(n, f"_{attr}", value)
        else:
            setattr(n, attr, value)


def require_datarecord() -> None:
    """Raise an informative error if the optional `datarecord` package is missing."""
    check_optional_dependency(
        "datarecord",
        "Install the datarecord extra: pip install 'pypsa[datarecord]' (Python 3.12+)",
    )
