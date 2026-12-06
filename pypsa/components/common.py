# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""General utility functions for PyPSA components."""

from __future__ import annotations

from decimal import Decimal
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from pypsa.components.components import Components
from pypsa.deprecations import COMPONENT_ALIAS_DICT

if TYPE_CHECKING:
    from pypsa.type_utils import NetworkType


def _validate_emergency_rating(
    data: pd.Series | pd.DataFrame | None, component: str
) -> bool:
    """Validate supplied branch emergency ratings and report whether any are present."""
    if data is None or data.empty:
        return False
    values = data.to_numpy().ravel()
    supplied = values[pd.notna(values)]
    if not supplied.size:
        return False

    msg = f"{component} s_max_pu_emergency must be real, finite and nonnegative."
    if supplied.dtype.kind not in "iuf" and not all(
        isinstance(value, (Real, Decimal)) and not isinstance(value, (bool, np.bool_))
        for value in supplied
    ):
        raise ValueError(msg)
    try:
        numeric = supplied.astype(float, copy=False)
    except (OverflowError, ValueError) as exc:
        raise ValueError(msg) from exc
    if not np.isfinite(numeric).all() or (supplied < 0).any():
        raise ValueError(msg)
    return True


def as_components(n: NetworkType, value: str | Components) -> Components:
    """Get component instance from string.

    <!-- md:badge-version v0.33.0 -->

    E.g. pass 'Generator', 'generators' or Components class instance to get the
    corresponding Components class instance.

    Parameters
    ----------
    value : str | Components
        String or Components class instance.
    n : pypsa.Network
        Network instance to which the components are attached.

    Returns
    -------
    Components
        Components class instance.

    Examples
    --------
    >>> # Get generators component from string
    >>> generators = pypsa.components.common.as_components(n, 'generators')
    >>> generators.name
    'Generator'

    >>> # Also works with singular form
    >>> gen = pypsa.components.common.as_components(n, 'Generator')
    >>> gen.name
    'Generator'

    """
    if isinstance(value, str):
        if value in COMPONENT_ALIAS_DICT:
            value = COMPONENT_ALIAS_DICT[value]
        return getattr(n.components, value)
    if isinstance(value, Components):
        if value.n is not n:
            msg = "Passed component is attached to a different network."
            raise ValueError(msg)
        return value
    msg = "Value must be a string or Components class instance."
    raise TypeError(msg)


def invariant(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Index static data by name, requiring identical values across scenarios.

    Parameters
    ----------
    data : pd.Series | pd.DataFrame
        Static data, optionally with a `(scenario, name)` index.

    Returns
    -------
    pd.Series | pd.DataFrame
        `data` unchanged if it has no `scenario` level, otherwise reduced to
        the `name` index.

    Raises
    ------
    ValueError
        If values differ across scenarios.

    Examples
    --------
    >>> carrier = n_stochastic.c.generators.static.carrier
    >>> pypsa.components.common.invariant(carrier)
    name
    solar        solar
    wind          wind
    gas            gas
    lignite    lignite
    Name: carrier, dtype: object

    """
    if "scenario" not in data.index.names:
        return data
    g = data.groupby(level="name", sort=False)
    varies = g.nunique(dropna=False).gt(1)
    if isinstance(varies, pd.DataFrame):
        where = f" in columns {varies.columns[varies.any()].tolist()}"
        varies = varies.any(axis=1)
    else:
        where = f" in '{data.name}'"
    if varies.any():
        msg = (
            "Expected static data which is identical across scenarios, got "
            f"differing values for {varies.index[varies].tolist()}{where}."
        )
        raise ValueError(msg)
    return g.first()
