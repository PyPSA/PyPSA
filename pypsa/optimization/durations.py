# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Duration attributes in snapshots or hours for the optimisation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

import pypsa._options
from pypsa._future import future_flag
from pypsa.optimization.window import snapshot_array

if TYPE_CHECKING:
    import pandas as pd
    from xarray import DataArray

    from pypsa import Components, Network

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


def duration_lookback(
    n: Network,
    duration: DataArray,
    sns: pd.Index,
    *,
    hours: bool,
    inclusive: bool = False,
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
    inclusive : bool, default False
        Also count a snapshot that lies exactly `duration` hours back. Only
        applies if `hours` is True.

    Returns
    -------
    DataArray
        Bool array with dims `snapshot`, `lag` and the dims of `duration`.
        Lag k refers to the snapshot k steps before the snapshot. Lags beyond
        its position in the window reach into the history before the window.

    """
    max_duration = float(duration.max()) if duration.size else 0.0
    inclusive = inclusive and hours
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
    if inclusive:
        first = np.searchsorted(starts, starts[pos] - max_duration - _TOL, side="left")
    else:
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
    if inclusive:
        within = elapsed_da <= duration + _TOL
    else:
        within = elapsed_da < duration - _TOL
    return within.transpose("snapshot", "lag", ...)


def tiered_names(c: Components, tier: str, com_i: pd.Index) -> list[str]:
    """Names in `com_i` that use the start-up cost tier.

    A tier is used if its time is finite and positive and its cost is set in at
    least one snapshot. Snapshots with a NaN cost fall back to `start_up_cost`.
    The warm tier also needs a time above the hot time of a unit using hot.
    Modular units are excluded, since fake start-up/shut-down pairs of integer
    module counts cannot be ruled out linearly.

    Parameters
    ----------
    c : Components
        Component with the tier attributes.
    tier : str
        Either "hot" or "warm".
    com_i : pd.Index
        Names to consider.

    Returns
    -------
    list of str
        Names of `com_i` that use the tier, in the order of `com_i`.

    """
    time = c.da[f"max_down_time_{tier}"].sel(name=list(com_i))
    cost = c.da[f"start_up_cost_{tier}"].sel(name=list(com_i))
    cost_set = cost.notnull().any([d for d in cost.dims if d != "name"])
    modular = time["name"].isin(c.modulars)
    used = (time > 0) & np.isfinite(time) & cost_set & ~modular
    if tier == "warm":
        hot = c.da.max_down_time_hot.sel(name=list(com_i))
        hot_used = time["name"].isin(tiered_names(c, "hot", com_i))
        used = used & ~(hot_used & (time <= hot))
    return flagged_names(used)


def tier_lookbacks(
    n: Network, c: Components, used: dict[str, list[str]], sns: pd.Index
) -> dict[str, DataArray]:
    """Windows of the shut-downs that make a start a hot or warm start.

    The downtime runs from the start of the shut-down snapshot to the start of
    the start-up snapshot and a downtime equal to the tier time counts. The
    windows stop at period starts and lag 0 is not part of them.

    Parameters
    ----------
    n : Network
        Network whose snapshots and weightings define the time axis.
    c : Components
        Component with the tier attributes.
    used : dict of str to list of str
        Names using each tier, keyed "hot" and "warm".
    sns : pd.Index
        Snapshots of the window.

    Returns
    -------
    dict of str to DataArray
        Bool arrays with dims `snapshot`, `lag` and `name` for each tier in
        `used`. The warm window excludes the hot window of the unit.

    """

    def window(tier: str, names: list[str]) -> DataArray:
        time = c.da[f"max_down_time_{tier}"].sel(name=names)
        time = time.where(time["name"].isin(used.get(tier, [])), -1.0).fillna(-1.0)
        mask = duration_lookback(n, time, sns, hours=True, inclusive=True)
        return mask.isel(lag=slice(1, None))

    out = {tier: window(tier, names) for tier, names in used.items()}
    if "warm" in out and used.get("hot"):
        hot = window("hot", used["warm"]).reindex(lag=out["warm"].lag, fill_value=False)
        out["warm"] = out["warm"] & ~hot
    return out


def history_length(lookback: DataArray, sns: pd.Index) -> int:
    """Largest number of snapshots before the window that any snapshot counts."""
    counted = lookback.any([d for d in lookback.dims if d not in ("snapshot", "lag")])
    deepest = (counted * (counted.lag + 1)).max("lag").to_numpy()
    return max(int((deepest - np.arange(len(sns))).max(initial=0)), 0)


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
