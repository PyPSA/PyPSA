# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Abstract base class to generate any plots based on statistics functions."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import pandas as pd

from pypsa._resolve import group_static

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypsa import Network


# Sentinel marking a parameter the user did not provide
UNSET: Any = object()


_MATHTEXT_SUB = re.compile(r"\$_\{?([^${}]+)\}?\$")
_MATHTEXT_SUP = re.compile(r"\$\^\{?([^${}]+)\}?\$")


def sanitize_mathtext(label: Any) -> Any:
    """Convert LaTeX `$_X$`/`$^X$` to Plotly `<sub>`/`<sup>` tags.

    Plotly's MathJax drops the text around `$...$` in legends, but renders
    `<sub>`/`<sup>` natively.
    """
    if not isinstance(label, str) or "$" not in label:
        return label
    label = _MATHTEXT_SUB.sub(r"<sub>\1</sub>", label)
    return _MATHTEXT_SUP.sub(r"<sup>\1</sup>", label)


class PlotsGenerator(ABC):
    """Base plot generator class for statistics plots.

    This class provides a common interface for all plot generators which build up
    on statistics functions of [`pypsa.Network.statistics`][]. Defined methods need
    to be implemented by subclasses.
    """

    _n: Network

    def __init__(self, n: Network) -> None:
        """Initialize plot generator.

        Parameters
        ----------
        n : pypsa.Network
            Network object.

        """
        self._n = n

    @abstractmethod
    def derive_statistic_parameters(
        self,
        *args: str | None,
        method_name: str,
    ) -> dict[str, Any]:
        """Handle default statistics kwargs based on provided plot kwargs."""

    def get_unique_carriers(self, group: str = "carrier") -> pd.DataFrame:
        """Get unique carriers from the network across all dimensions.

        Parameters
        ----------
        group : str, default "carrier"
            Group whose rows to get instead of the carriers, e.g. a user group.

        Returns
        -------
        pd.DataFrame
            DataFrame with carrier data, deduplicated across scenarios if applicable.

        """
        carriers = group_static(self._n, group)
        if carriers is None:
            msg = f"'{group}' is not a group."
            raise KeyError(msg)
        if isinstance(carriers.index, pd.MultiIndex):
            for level in carriers.index.names:
                if level != "name":
                    carriers = carriers.droplevel(level)
            unique_carriers = carriers[~carriers.index.duplicated(keep="first")]
            return unique_carriers.sort_index()
        return carriers.sort_index()

    def _color_group(self, color: str | None) -> str:
        """Get the group which colors the plot column `color`.

        It is `color` itself if it is a group with a `color` column, else "carrier".
        """
        if color is None:
            return "carrier"
        static = group_static(self._n, color)
        return color if static is not None and "color" in static else "carrier"

    def _get_carrier_attribute(
        self,
        attribute: str,
        carriers: Sequence | None = None,
        apply_nice_names: bool = False,
        group: str = "carrier",
    ) -> pd.Series:
        """Get attribute values for carriers.

        Helper method to extract carrier attributes with optional nice name mapping.

        Parameters
        ----------
        attribute : str
            Name of the attribute to extract (e.g., 'color', 'nice_name').
        carriers : Sequence or None
            Specific carriers to get attributes for. If None, uses all carriers.
        apply_nice_names : bool, default False
            Whether to map carrier names to nice names in the index.
        group : str, default "carrier"
            Group to take the attribute from instead of the carriers.

        Returns
        -------
        pd.Series
            Series with carrier names (or nice names) as index and attribute values.

        """
        carriers_df = self.get_unique_carriers(group)
        if carriers is None:
            carriers = carriers_df.index

        values = carriers_df[attribute][carriers]

        if apply_nice_names and "nice_name" in carriers_df.columns:
            nice_names = carriers_df.nice_name[carriers]
            nice_names = nice_names.where(nice_names != "", carriers)
            values.index = nice_names

        # Remove any duplicate entries
        return values[~values.index.duplicated(keep="first")]

    def get_carrier_colors(
        self,
        carriers: Sequence | None = None,
        nice_names: bool = True,
        group: str = "carrier",
    ) -> dict:
        """Get colors for carrier data with default gray colors.

        Parameters
        ----------
        carriers : Sequence or None
            Specific carriers to get colors for. If None, uses all carriers.
        nice_names : bool, default True
            Whether to use nice names as keys in the returned dictionary.
        group : str, default "carrier"
            Group to take the colors from instead of the carriers, e.g. a user
            group with a `color` column.

        Returns
        -------
        dict
            Dictionary mapping carrier (or nice) names to color values.

        """
        colors = self._get_carrier_attribute(
            "color", carriers, apply_nice_names=nice_names, group=group
        )
        default_colors = {"-": "gray", None: "gray", "": "gray"}
        return {**default_colors, **colors.to_dict()}

    def get_carrier_labels(
        self,
        carriers: Sequence | None = None,
        nice_names: bool = True,
        group: str = "carrier",
    ) -> pd.Series:
        """Get mapping of carrier names to display labels.

        Parameters
        ----------
        carriers : Sequence or None
            Specific carriers to get labels for. If None, uses all carriers.
        nice_names : bool, default True
            Whether to use nice names as labels. If False, returns carrier names.
        group : str, default "carrier"
            Group to take the labels from instead of the carriers.

        Returns
        -------
        pd.Series
            Series mapping carrier names to display labels.

        """
        carriers_df = self.get_unique_carriers(group)
        if carriers is None:
            carriers = carriers_df.index

        if nice_names and "nice_name" in carriers_df.columns:
            names = carriers_df.nice_name[carriers]
            return names.where(names != "", carriers)

        return pd.Series(carriers, index=carriers)
