# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Duration attributes in snapshots or hours for the optimisation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import pypsa._options
from pypsa._future import future_flag
from pypsa.optimization.window import snapshot_array

if TYPE_CHECKING:
    import pandas as pd
    from xarray import DataArray

    from pypsa import Network

_TOL = 1e-9
_RAMP_ATTRS = (
    "ramp_limit_up",
    "ramp_limit_down",
    "ramp_limit_start_up",
    "ramp_limit_shut_down",
)


def _flag() -> bool | None:
    """Value of `pypsa.options.future.durations_in_hours`, read without warning."""
    return pypsa._options.options.get_option("future.durations_in_hours")


def in_hours() -> bool:
    """Whether ramp limits and minimum times are read in hours."""
    return bool(_flag())


def flagged_names(mask: DataArray) -> list[str]:
    """Names of the assets for which `mask` holds in any scenario."""
    flagged = mask.any([d for d in mask.dims if d != "name"])
    return flagged.indexes["name"][flagged.values].tolist()


def snapshots_back(
    n: Network,
    duration: DataArray,
    sns: pd.Index,
    *,
    hours: bool,
    inclusive: bool = False,
) -> DataArray:
    """Count the snapshots that a duration reaches back from each snapshot.

    Parameters
    ----------
    n : Network
        Network whose snapshots and weightings define the time axis.
    duration : DataArray
        Duration per component, in hours if `hours` else in snapshots.
    sns : pd.Index
        Snapshots of the window.
    hours : bool
        Count hours of the 'generators' weighting and stop at investment period
        starts, instead of counting snapshots.
    inclusive : bool, default False
        Also count a snapshot that starts exactly `duration` earlier.

    Returns
    -------
    DataArray
        Count with dims `snapshot` and the dims of `duration`. It includes the
        snapshot itself, so the snapshots 0 to count - 1 steps back are reached.
        They can lie before the window and before the first network snapshot.

    """
    if hours:
        weights = n.snapshot_weightings.generators.to_numpy(dtype=float)
    else:
        weights = np.ones(len(n.snapshots))
    starts = np.cumsum(weights) - weights
    pos = n.snapshots.get_indexer(sns)
    tol = -_TOL if inclusive else _TOL
    # a snapshot is reached if it starts after the cutoff
    cutoff = snapshot_array(starts[pos], sns) - duration + tol
    first = cutoff.copy(data=np.searchsorted(starts, cutoff.to_numpy(), side="right"))
    count = snapshot_array(pos + 1, sns) - first
    # time before the network is spaced by the first positive weighting
    positive = weights[weights > 0]
    w0 = positive[0] if len(positive) else 1.0
    count = count + np.ceil(-cutoff / w0).clip(min=1) - 1
    if hours and n.has_periods:
        periods = n.snapshots.get_level_values("period")
        start = periods.searchsorted(periods[pos])
        # time before the network belongs to the first period
        in_period = np.where(start > 0, pos - start + 1, np.inf)
        count = count.clip(max=snapshot_array(in_period, sns))
    return count.clip(min=0)


def ramp_weighting(n: Network, sns: pd.Index) -> DataArray:
    """Factor that scales the ramp limit rows of each snapshot.

    Parameters
    ----------
    n : Network
        Network whose 'generators' snapshot weightings are used.
    sns : pd.Index
        Snapshots of the window.

    Returns
    -------
    DataArray
        Array over `snapshot` labelled by `sns`: the 'generators' weighting if
        ramp limits are read in hours, else ones.

    """
    if in_hours():
        weights = n.snapshot_weightings.generators.loc[sns].to_numpy(dtype=float)
    else:
        weights = np.ones(len(sns))
    return snapshot_array(weights, sns)


def _has_duration_dependent_limits(n: Network, sns: pd.Index) -> bool:
    """Whether an active Generator, Link or Process has a ramp limit or minimum time."""
    for name in ("Generator", "Link", "Process"):
        c = n.components[name]
        if c.empty:
            continue
        active = c.da.active.sel(snapshot=sns).any("snapshot")
        for attr in _RAMP_ATTRS:
            if attr in c.static.columns:
                limit = c.da[attr].sel(snapshot=sns)
                if bool((np.isfinite(limit) & active).any()):
                    return True
        if "committable" in c.static.columns:
            on = active & c.da.committable
            for attr in ("min_up_time", "min_down_time"):
                if attr in c.static.columns and bool((on & (c.da[attr] > 0)).any()):
                    return True
    return False


def warn_legacy_durations(n: Network, sns: pd.Index) -> None:
    """Warn while the flag is unset if ramp limits or minimum times would change.

    Parameters
    ----------
    n : Network
        Network to be optimised.
    sns : pd.Index
        Snapshots of the optimisation.

    """
    if _flag() is not None:
        return
    weights = n.snapshot_weightings.generators.loc[sns]
    if (weights == 1).all():
        return
    if not _has_duration_dependent_limits(n, sns):
        return
    future_flag("durations_in_hours")
