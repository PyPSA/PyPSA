# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Lookbacks over durations in snapshots or hours for the optimisation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

if TYPE_CHECKING:
    import pandas as pd
    from xarray import DataArray

    from pypsa import Network

_TOL = 1e-9


def flagged_names(mask: DataArray) -> list[str]:
    """Names of the assets for which `mask` holds in any scenario."""
    flagged = mask.any([d for d in mask.dims if d != "name"])
    return flagged.indexes["name"][flagged.values].tolist()


def duration_lookback(
    n: Network,
    duration: DataArray,
    sns: pd.Index,
    *,
    hours: bool,
) -> DataArray:
    """Mask of the earlier snapshots that count for each snapshot of the window.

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
        boundaries, instead of counting snapshots.

    Returns
    -------
    DataArray
        Bool array with dims `snapshot`, `lag` and the dims of `duration`.
        Lag k refers to the snapshot k steps before the snapshot. Lags beyond
        its position in the window reach into the history before the window.

    """
    max_duration = float(duration.max()) if duration.size else 0.0
    if hours:
        weights = n.snapshot_weightings.generators.to_numpy(dtype=float)
    else:
        weights = np.ones(len(n.snapshots))
    # time before the network is spaced by the first positive weighting
    positive = weights[weights > 0]
    w0 = positive[0] if len(positive) else 1.0
    n_pre = int(np.ceil(max_duration / w0)) + 1
    starts = np.concatenate(
        [-w0 * np.arange(n_pre, 0, -1), np.cumsum(weights) - weights]
    )
    pos = n.snapshots.get_indexer(sns) + n_pre
    first = np.searchsorted(starts, starts[pos] - max_duration + _TOL, side="right")
    n_lags = max(int((pos - first).max(initial=0)) + 1, 1)
    src = np.clip(pos[:, None] - np.arange(n_lags), 0, None)
    elapsed = starts[pos][:, None] - starts[src]
    if hours and n.has_periods:
        periods = np.asarray(n.snapshots.get_level_values("period"))
        # time before the network belongs to the first period
        periods = np.concatenate([np.full(n_pre, periods[0]), periods])
        elapsed[periods[src] != periods[pos][:, None]] = np.inf
    elapsed_da = xr.DataArray(
        elapsed, coords=[sns, np.arange(n_lags)], dims=("snapshot", "lag")
    )
    return (elapsed_da < duration - _TOL).transpose("snapshot", "lag", ...)


def history_length(lookback: DataArray, sns: pd.Index) -> int:
    """Largest number of snapshots before the window that any snapshot counts."""
    counted = lookback.any([d for d in lookback.dims if d not in ("snapshot", "lag")])
    deepest = (counted * (counted.lag + 1)).max("lag").to_numpy()
    return max(int((deepest - np.arange(len(sns))).max(initial=0)), 0)
