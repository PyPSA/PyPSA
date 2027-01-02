# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Define optimisation constraints from PyPSA networks with Linopy."""

from __future__ import annotations

import logging
import warnings
from functools import reduce
from operator import add
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from linopy import LinearExpression, Variable, merge
from numpy import (
    arange,
    inf,
    isfinite,
    isinf,
    maximum,
    searchsorted,
    sqrt,
    tile,
    unique,
)
from xarray import DataArray, where

from pypsa.components._types.mixin.multiports import _Multiport
from pypsa.components.common import as_components, invariant
from pypsa.constants import PYPSA_DATA_DIR
from pypsa.descriptors import nominal_attrs
from pypsa.optimization.flow_based import flow_based_balance_terms
from pypsa.optimization.piecewise import PiecewiseOptions, define_piecewise
from pypsa.optimization.scaling import KVL, check_sub_networks
from pypsa.optimization.window import apply_period_weighting, snapshot_array

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from linopy import Model
    from xarray import DataArray  # noqa: TC004

    from pypsa import Components, Network

    ArgItem = list[str | int | float | DataArray]

logger = logging.getLogger(__name__)

PHASE_SHIFT = "Transformer-phase_shift"

DEG2RAD = np.pi / 180.0

lookup = pd.read_csv(
    PYPSA_DATA_DIR / "variables.csv",
    index_col=["component", "variable"],
)


ENERGY_WEIGHTING = "generators"
ENERGY_LIMITS = (("e_sum_min", ">=", -inf), ("e_sum_max", "<=", inf))
STATUS_LIMITS = (("status_min", ">="), ("status_max", "<="), ("status_set", "="))


def define_operational_constraints_for_non_extendables(
    n: Network,
    sns: pd.Index,
    component: str,
    attr: str,
    transmission_losses: bool | int | dict = False,
) -> None:
    """Define operational constraints (lower-/upper bound).

    Sets operational constraints for a subset of non-extendable
    and non-committable components based on their bounds. For each component,
    the constraint enforces:

    lower_bound ≤ dispatch ≤ upper_bound

    where lower_bound and upper_bound are computed from the component's nominal
    capacity and min/max per unit values.

    Applies to Generator (p), Line (s), Transformer (s), Link (p), Process(p),
    Store (e, p, p_store), StorageUnit (p_dispatch, p_store, state_of_charge).

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component (e.g. "Generator", "Link")
    attr : str
        Name of the attribute to constrain (e.g. "p" for active power)
    transmission_losses : int | dict
        If truthy, transmission losses are considered in the operational
        constraints for passive branches.

    Notes
    -----
    For stores, the bounds of `p` apply to the discharge `p + p_store`.

    For passive branches with transmission losses, the constraint accounts for
    the losses in both directions, see justification in [1]_.

    References
    ----------
    [1] F. Neumann, T. Brown, "Transmission losses in power system
        optimization models: A comparison of heuristic and exact solution methods,"
        Applied Energy, 2022, https://doi.org/10.1016/j.apenergy.2022.118859

    """
    c = as_components(n, component)
    fix_i = c.fixed.difference(c.committables).intersection(c.active_assets)
    maint_fix_i = c.maintainables.intersection(fix_i)

    if fix_i.empty:
        return

    nominal_fix = c.da[c._operational_attrs["nom"]].sel(name=fix_i)
    min_pu, max_pu = c.get_bounds_pu(attr=attr)
    max_pu = max_pu.sel(name=fix_i)
    min_pu = min_pu.sel(name=fix_i)
    if "snapshot" in min_pu.dims:
        min_pu = min_pu.sel(snapshot=sns)
        max_pu = max_pu.sel(snapshot=sns)

    is_inf = isinf(nominal_fix)
    is_zero_min = min_pu == 0
    is_zero_max = max_pu == 0

    lower = (min_pu * nominal_fix).where(~(is_inf & is_zero_min), 0)
    upper = (max_pu * nominal_fix).where(~(is_inf & is_zero_max), 0)
    lower = lower.where(~isinf(min_pu), min_pu)
    upper = upper.where(~isinf(max_pu), max_pu)

    active = c.da.active.sel(name=fix_i, snapshot=sns)
    bounded_below = active & ~isinf(lower)
    bounded_above = active & ~isinf(upper)

    dispatch = n.model[f"{c.name}-{attr}"].sel(name=fix_i)
    if c.name == "Store" and attr == "p":
        dispatch = dispatch + n.model["Store-p_store"].sel(name=fix_i)

    if c.name in n.passive_branch_components and transmission_losses:
        loss = n.model[f"{c.name}-loss"].sel(name=fix_i)
        lhs_lower = dispatch - loss
        lhs_upper = dispatch + loss
    else:
        lhs_lower = lhs_upper = dispatch

    if not maint_fix_i.empty:
        alpha = c.da.maintenance_pu.sel(name=maint_fix_i)
        m = n.model[f"{c.name}-maintenance"].sel(name=maint_fix_i)
        maint_upper = (upper.sel(name=maint_fix_i) * alpha * m).reindex(
            name=fix_i, fill_value=0
        )
        maint_lower = (lower.sel(name=maint_fix_i) * alpha * m).reindex(
            name=fix_i, fill_value=0
        )
        lhs_upper = lhs_upper + maint_upper
        lhs_lower = lhs_lower + maint_lower

    scaling = c._scaling(fix_i)
    n.model.add_constraints(
        lhs_lower,
        ">=",
        lower,
        name=f"{c.name}-fix-{attr}-lower",
        mask=bounded_below,
        scaling=scaling,
    )
    n.model.add_constraints(
        lhs_upper,
        "<=",
        upper,
        name=f"{c.name}-fix-{attr}-upper",
        mask=bounded_above,
        scaling=scaling,
    )


def define_operational_constraints_for_extendables(
    n: Network,
    sns: pd.Index,
    component: str,
    attr: str,
    transmission_losses: bool | int | dict = False,
) -> None:
    """Define operational constraints (lower-/upper bound) for extendable components.

    Sets operational constraints for extendable components based on their bounds.
    For each component, the constraint enforces:

    lower_bound ≤ dispatch ≤ upper_bound

    where lower_bound and upper_bound are computed from the component's nominal
    capacity and min/max per unit values.

    Applies to Generator (p), Line (s), Transformer (s),Process (p), Link (p),
    Store (e, p, p_store), StorageUnit (p_dispatch, p_store, state_of_charge).
    For stores, the bounds of `p` apply to the discharge `p + p_store`.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component (e.g. "Generator", "Link")
    attr : str
        Name of the attribute to constrain (e.g. "p" for active power)
    transmission_losses : int | dict
        If truthy, transmission losses are considered in the operational
        constraints for passive branches.

    """
    c = as_components(n, component)
    sns = n.optimize._window.subset(sns).model_index

    ext_i = c.extendables.intersection(c.active_assets)
    com_ext_i = c.committables.intersection(ext_i)
    ext_i = ext_i.difference(com_ext_i)

    if ext_i.empty:
        return
    if isinstance(ext_i, pd.MultiIndex):
        ext_i = ext_i.unique(level="name")

    min_pu, max_pu = c.get_bounds_pu(attr=attr)
    min_pu = min_pu.sel(name=ext_i)
    max_pu = max_pu.sel(name=ext_i)
    if "snapshot" in min_pu.dims:
        min_pu = min_pu.sel(snapshot=sns)
        max_pu = max_pu.sel(snapshot=sns)

    dispatch = n.model[f"{c.name}-{attr}"].sel(name=ext_i)
    if c.name == "Store" and attr == "p":
        dispatch = dispatch + n.model["Store-p_store"].sel(name=ext_i)
    capacity = n.model[f"{c.name}-{nominal_attrs[c.name]}"].sel(name=ext_i)
    active = c.da.active.sel(name=ext_i, snapshot=sns)
    bounded_below = active & ~isinf(min_pu)
    bounded_above = active & ~isinf(max_pu)

    lhs_lower = dispatch - min_pu * capacity
    lhs_upper = dispatch - max_pu * capacity

    if c.name in n.passive_branch_components and transmission_losses:
        loss = n.model[f"{c.name}-loss"].sel(name=ext_i)
        lhs_lower = lhs_lower - loss
        lhs_upper = lhs_upper + loss

    maint_ext_i = c.maintainables.intersection(ext_i)
    if not maint_ext_i.empty:
        if isinstance(maint_ext_i, pd.MultiIndex):
            maint_ext_i = maint_ext_i.unique(level="name")
        alpha = c.da.maintenance_pu.sel(name=maint_ext_i)
        z = n.model[f"{c.name}-maintenance_capacity"].sel(name=maint_ext_i)
        maint_upper = (max_pu.sel(name=maint_ext_i) * alpha * z).reindex(
            name=ext_i, fill_value=0
        )
        maint_lower = (min_pu.sel(name=maint_ext_i) * alpha * z).reindex(
            name=ext_i, fill_value=0
        )
        lhs_upper = lhs_upper + maint_upper
        lhs_lower = lhs_lower + maint_lower

    scaling = c._scaling(ext_i)
    n.model.add_constraints(
        lhs_lower,
        ">=",
        0,
        name=f"{c.name}-ext-{attr}-lower",
        mask=bounded_below,
        scaling=scaling,
    )
    n.model.add_constraints(
        lhs_upper,
        "<=",
        0,
        name=f"{c.name}-ext-{attr}-upper",
        mask=bounded_above,
        scaling=scaling,
    )


def _max_modules(c: Components, names: pd.Index) -> DataArray:
    nom_max = c.da[f"{c._operational_attrs['nom']}_max"].sel(name=names)
    nom_max = nom_max.where(np.isfinite(nom_max), c._resolve_big_m_default(None))
    is_modular = DataArray(names.isin(c.modulars), coords=[names])
    nom_mod = c.da[c._operational_attrs["nom_mod"]].sel(name=names)
    modules = -(-nom_max // nom_mod.where(is_modular, 1))
    return modules.where(is_modular, 1)


def _lagged(arr: DataArray, lags: range) -> DataArray:
    """Relabel the `snapshot` dim of `arr` as `lag`, newest snapshot first."""
    arr = arr.transpose("snapshot", ...)
    dims = [d for d in arr.dims if d != "snapshot"]
    coords = {"lag": list(lags), **{d: arr.coords[d] for d in dims}}
    return DataArray(arr.values[::-1], coords=coords, dims=["lag", *dims])


def _window_start(n: Network, sns: pd.Index) -> int:
    """Position of the first snapshot of the window in `n.snapshots`."""
    return n.snapshots.get_loc(n.optimize._window.subset(sns).start)


def _status_before(
    n: Network, c: Components, idx: pd.Index, sns: pd.Index, length: int
) -> DataArray:
    """Get the commitment status at the `length` snapshots before the window.

    Snapshots solved in previous runs are read from `status`. The time before
    `n.snapshots` is reconstructed from `up_time_before` and `down_time_before`.
    Non-committable components are always on. For fixed modular components the
    status counts installed modules.
    """
    start_i = _window_start(n, sns)
    solved = min(start_i, length) if not c.dynamic.status.empty else 0
    rel = DataArray(range(1, length - solved + 1), dims="lag")
    up = c.da.up_time_before.sel(name=idx)
    down = c.da.down_time_before.sel(name=idx)
    before = where(down > 0, rel > down, rel <= up).astype(float)
    # Before the first snapshot, a fixed modular unit that is on runs all its modules
    fix_mod_i = idx.intersection(c.modulars).difference(c.extendables)
    if not fix_mod_i.empty:
        nom = c.da[c._operational_attrs["nom"]].sel(name=fix_mod_i)
        nom_mod = c.da[c._operational_attrs["nom_mod"]].sel(name=fix_mod_i)
        before = before * (nom / nom_mod).reindex(name=idx, fill_value=1.0)
    before = before.assign_coords(lag=rel + solved)
    parts = [before]
    if solved:
        status = c.da.status.isel(snapshot=slice(start_i - solved, start_i))
        parts.insert(0, _lagged(status.sel(name=idx), range(1, solved + 1)))
    history = xr.concat(parts, dim="lag")
    return history.where(c.da.committable.sel(name=idx), 1.0)


def _dispatch_before(
    n: Network, c: Components, idx: pd.Index, sns: pd.Index, status: DataArray
) -> DataArray:
    """Dispatch right before the window given the status at that time.

    Within `n.snapshots` the solved dispatch is read; at its start `p_init` is
    used, which is 0 for units that were off and NaN if unknown.
    """
    attr = "p0" if c.name in n.branch_components else "p"
    start_i = _window_start(n, sns)
    if start_i and not c.dynamic[attr].empty:
        return c.da[attr].isel(snapshot=start_i - 1, drop=True).sel(name=idx)
    return c.da.p_init.sel(name=idx).where(status > 0, 0.0)


def _previous(
    var: Variable | LinearExpression | DataArray, init: DataArray, sns: pd.Index
) -> LinearExpression | DataArray:
    """Get `var` one snapshot earlier, with `init` before the first snapshot."""
    first = snapshot_array([1] + [0] * (len(sns) - 1), sns)
    if isinstance(var, Variable):
        var = var.to_linexpr()
    return var.shift(snapshot=1).fillna(0) + init.fillna(0) * first


def _has_previous(
    n: Network, c: Components, idx: pd.Index, sns: pd.Index, p_init: DataArray
) -> DataArray:
    """Mask of the snapshots at which the change in dispatch is defined.

    The first snapshot needs a known `p_init`. Starts of later investment
    periods are skipped.
    """
    mask = c.da.active.sel(snapshot=sns, name=idx)
    mask.loc[{"snapshot": sns[0]}] = p_init.notnull()
    boundary = n.optimize._window.subset(sns).period_start_mask()
    boundary[0] = False
    return mask & ~boundary


def define_operational_constraints_for_committables(
    n: Network, sns: pd.Index, component: str
) -> None:
    """Define operational constraints for committable components.

    Sets operational constraints for components with unit commitment
    decisions. Supports both fixed-capacity and extendable committable
    components (using big-M formulation for the latter).

    Applies to Components
    ---------------------
    Generator, Link, Process

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component ("Generator", "Link" or "Process")

    Notes
    -----
    The linearized approximation of the unit commitment problem
    is possible with flag `n._linearized_uc`. Here linearization
    implies that p_min_pu is fractional, ie component can start up
    any fraction of its capacity. The linearization is based on
    [2]_.

    For components with equal start-up and shut-down costs, additional
    tightening constraints are applied to improve the linear relaxation.

    References
    ----------
    [2] Y. Hua, C. Liu, J. Zhang, "Representing Operational
        Flexibility in Generation Expansion Planning Through Convex Relaxation
        of Unit Commitment," IEEE Transactions on Power Systems, vol. 32,
        no. 5, pp. 3854-3865, 2017, https://doi.org/10.1109/TPWRS.2017.2735026

    """
    c = as_components(n, component)
    com_i = c.committables.intersection(c.active_assets)

    if com_i.empty:
        return

    status = n.model[f"{c.name}-status"]
    start_up = n.model[f"{c.name}-start_up"]
    shut_down = n.model[f"{c.name}-shut_down"]
    status_diff = status - status.to_linexpr().shift(snapshot=1).fillna(0)
    p = n.model[f"{c.name}-p"].sel(name=com_i)
    active = c.da.active.sel(name=com_i, snapshot=sns)

    for attr, sense in STATUS_LIMITS:
        limit = c.da[attr].sel(name=com_i, snapshot=sns)
        mask = active & limit.notnull()
        if mask.any():
            n.model.add_constraints(
                status,
                sense,
                limit.fillna(0),
                name=f"{c.name}-com-{attr.replace('_', '-')}",
                mask=mask,
            )

    ext_i = c.extendables.intersection(c.active_assets)
    com_ext_i = com_i.intersection(ext_i).difference(c.modulars)
    com_fix_i = com_i.difference(ext_i).difference(c.modulars)

    # parameters
    nominal = c.da[c._operational_attrs["nom"]].sel(name=com_i)
    min_pu, max_pu = c.get_bounds_pu(attr="p")
    min_pu = min_pu.sel(name=com_i, snapshot=sns)
    max_pu = max_pu.sel(name=com_i, snapshot=sns)

    lower_p = min_pu * nominal
    upper_p = max_pu * nominal
    min_up_time_set = c.da.min_up_time.sel(name=com_i)
    min_down_time_set = c.da.min_down_time.sel(name=com_i)

    ramp_up_limit = nominal * c.da.ramp_limit_up.sel(name=com_i, snapshot=sns).fillna(1)
    ramp_down_limit = nominal * c.da.ramp_limit_down.sel(
        name=com_i, snapshot=sns
    ).fillna(1)
    ramp_start_up = nominal * c.da.ramp_limit_start_up.sel(
        name=com_i, snapshot=sns
    ).fillna(1)
    ramp_shut_down = nominal * c.da.ramp_limit_shut_down.sel(
        name=com_i, snapshot=sns
    ).fillna(1)
    max_time = max(int(min_up_time_set.max()), int(min_down_time_set.max()), 1)
    history = _status_before(n, c, com_i, sns, max_time + 1)
    status_before = history.sel(lag=1, drop=True)
    first = snapshot_array([1] + [0] * (len(sns) - 1), sns)
    pos = snapshot_array(range(len(sns)), sns)
    switches = -history.diff("lag", label="lower")

    maint_i = c.maintainables.intersection(c.active_assets)

    if not com_ext_i.empty:
        p_nom_var = n.model[f"{c.name}-{c._operational_attrs['nom']}"]
        M_values = c.get_committable_big_m_values(
            names=com_ext_i, max_pu=max_pu, committable_big_m=n._committable_big_m
        )
        p_ext = p.sel(name=com_ext_i)
        status_ext = status.sel(name=com_ext_i)
        p_nom_ext = p_nom_var.sel(name=com_ext_i)
        min_pu_ext = min_pu.sel(name=com_ext_i)
        max_pu_ext = max_pu.sel(name=com_ext_i)
        active_ext = active.sel(name=com_ext_i)

        maint_com_ext_i = com_ext_i.intersection(maint_i)

        lhs_lower_ext = p_ext - min_pu_ext * p_nom_ext - M_values * status_ext
        lhs_upper_bigM = p_ext - M_values * status_ext
        lhs_upper_cap = p_ext - max_pu_ext * p_nom_ext

        if not maint_com_ext_i.empty:
            alpha = c.da.maintenance_pu.sel(name=maint_com_ext_i)
            z = n.model[f"{c.name}-maintenance_capacity"].sel(name=maint_com_ext_i)
            maint_lower = (min_pu_ext.sel(name=maint_com_ext_i) * alpha * z).reindex(
                name=com_ext_i, fill_value=0
            )
            maint_upper = (max_pu_ext.sel(name=maint_com_ext_i) * alpha * z).reindex(
                name=com_ext_i, fill_value=0
            )
            lhs_lower_ext = lhs_lower_ext + maint_lower
            lhs_upper_cap = lhs_upper_cap + maint_upper

        scaling = c._scaling(com_ext_i)
        n.model.add_constraints(
            lhs_lower_ext,
            ">=",
            -M_values,
            name=f"{c.name}-com-ext-p-lower",
            mask=active_ext,
            scaling=scaling,
        )
        n.model.add_constraints(
            lhs_upper_bigM,
            "<=",
            0,
            name=f"{c.name}-com-ext-p-upper-bigM",
            mask=active_ext,
            scaling=scaling,
        )
        n.model.add_constraints(
            lhs_upper_cap,
            "<=",
            0,
            name=f"{c.name}-com-ext-p-upper-cap",
            mask=active_ext,
            scaling=scaling,
        )

        semi_i = com_ext_i.intersection(c._semi_continuous)
        if not semi_i.empty:
            lhs_semi = (p_ext + M_values * status_ext).sel(name=semi_i)
            n.model.add_constraints(
                lhs_semi,
                ">=",
                0,
                name=f"{c.name}-com-ext-p-lower-semi-continuous",
                mask=active_ext.sel(name=semi_i),
            )

        dims_excl_name = [dim for dim in min_pu_ext.dims if dim != "name"]
        if dims_excl_name:
            nonneg_mask = (min_pu_ext >= 0).all(dim=dims_excl_name)
        else:
            nonneg_mask = min_pu_ext >= 0

        if nonneg_mask.any().item():
            nonneg_idx = nonneg_mask.to_series()
            nonneg_idx = nonneg_idx[nonneg_idx].index
            if len(nonneg_idx) > 0:
                p_nonneg = p_ext.sel(name=nonneg_idx)
                active_nonneg = active_ext.sel(name=nonneg_idx)
                lhs_nonneg = ((1, p_nonneg),)
                n.model.add_constraints(
                    lhs_nonneg,
                    ">=",
                    0,
                    name=f"{c.name}-com-ext-p-lower-nonneg",
                    mask=active_nonneg,
                    scaling=c._scaling(nonneg_idx),
                )

    if not com_fix_i.empty:
        p_fix = p.sel(name=com_fix_i)
        status_fix = status.sel(name=com_fix_i)
        lower_p_fix = lower_p.sel(name=com_fix_i)
        upper_p_fix = upper_p.sel(name=com_fix_i)
        active_fix = active.sel(name=com_fix_i)

        maint_com_fix_i = com_fix_i.intersection(maint_i)

        lhs_lower_fix = p_fix - lower_p_fix * status_fix
        lhs_upper_fix = p_fix - upper_p_fix * status_fix

        if not maint_com_fix_i.empty:
            alpha = c.da.maintenance_pu.sel(name=maint_com_fix_i)
            u = status.sel(name=maint_com_fix_i)
            m = n.model[f"{c.name}-maintenance"].sel(name=maint_com_fix_i)
            w = n.model[f"{c.name}-maintenance_status"].sel(name=maint_com_fix_i)
            active_maint = active.sel(name=maint_com_fix_i)

            n.model.add_constraints(
                w - u <= 0,
                name=f"{c.name}-maint-status-le-status",
                mask=active_maint,
            )
            n.model.add_constraints(
                w - m <= 0,
                name=f"{c.name}-maint-status-le-maint",
                mask=active_maint,
            )
            n.model.add_constraints(
                w - u - m >= -1, name=f"{c.name}-maint-status-lb", mask=active_maint
            )

            maint_lower = (lower_p_fix.sel(name=maint_com_fix_i) * alpha * w).reindex(
                name=com_fix_i, fill_value=0
            )
            maint_upper = (upper_p_fix.sel(name=maint_com_fix_i) * alpha * w).reindex(
                name=com_fix_i, fill_value=0
            )
            lhs_lower_fix = lhs_lower_fix + maint_lower
            lhs_upper_fix = lhs_upper_fix + maint_upper

        scaling = c._scaling(com_fix_i)
        n.model.add_constraints(
            lhs_lower_fix,
            ">=",
            0,
            name=f"{c.name}-com-p-lower",
            mask=active_fix,
            scaling=scaling,
        )
        n.model.add_constraints(
            lhs_upper_fix,
            "<=",
            0,
            name=f"{c.name}-com-p-upper",
            mask=active_fix,
            scaling=scaling,
        )

    # Operational constraints for modular committable components
    # For modular components, use p_nom_mod * status instead of p_nom * status
    com_mod_i = com_i.intersection(c.modulars)
    if not com_mod_i.empty:
        p_mod = p.sel(name=com_mod_i)
        status_mod = status.sel(name=com_mod_i)
        active_mod = active.sel(name=com_mod_i)

        # Get module size (p_nom_mod, s_nom_mod, e_nom_mod)
        mod_attr = c._operational_attrs["nom_mod"]
        nominal_mod = c.da[mod_attr].sel(name=com_mod_i)

        # Get min/max_pu for modular components
        min_pu_mod = min_pu.sel(name=com_mod_i)
        max_pu_mod = max_pu.sel(name=com_mod_i)

        # Calculate bounds using module size
        lower_p_mod = min_pu_mod * nominal_mod
        upper_p_mod = max_pu_mod * nominal_mod

        lhs_lower_mod = p_mod - lower_p_mod * status_mod
        lhs_upper_mod = p_mod - upper_p_mod * status_mod

        maint_com_mod_i = com_mod_i.intersection(maint_i)
        if not maint_com_mod_i.empty:
            nom_attr = c._operational_attrs["nom"]
            nom_bound = c.da[f"{nom_attr}_max"].where(
                c.da[f"{nom_attr}_extendable"], c.da[nom_attr]
            )
            modules_max = nom_bound.sel(name=maint_com_mod_i) / nominal_mod.sel(
                name=maint_com_mod_i
            )
            alpha = c.da.maintenance_pu.sel(name=maint_com_mod_i)
            u = status.sel(name=maint_com_mod_i)
            m = n.model[f"{c.name}-maintenance"].sel(name=maint_com_mod_i)
            w = n.model[f"{c.name}-maintenance_status"].sel(name=maint_com_mod_i)
            active_maint = active.sel(name=maint_com_mod_i)

            n.model.add_constraints(
                w - u <= 0,
                name=f"{c.name}-maint-modstatus-le-status",
                mask=active_maint,
            )
            n.model.add_constraints(
                w - modules_max * m <= 0,
                name=f"{c.name}-maint-modstatus-le-maint",
                mask=active_maint,
            )
            n.model.add_constraints(
                w - u - modules_max * m >= -modules_max,
                name=f"{c.name}-maint-modstatus-lb",
                mask=active_maint,
            )

            maint_lower = (lower_p_mod.sel(name=maint_com_mod_i) * alpha * w).reindex(
                name=com_mod_i, fill_value=0
            )
            maint_upper = (upper_p_mod.sel(name=maint_com_mod_i) * alpha * w).reindex(
                name=com_mod_i, fill_value=0
            )
            lhs_lower_mod = lhs_lower_mod + maint_lower
            lhs_upper_mod = lhs_upper_mod + maint_upper

        scaling = c._scaling(com_mod_i)
        n.model.add_constraints(
            lhs_lower_mod,
            ">=",
            0,
            name=f"{c.name}-com-mod-p-lower",
            mask=active_mod,
            scaling=scaling,
        )
        n.model.add_constraints(
            lhs_upper_mod,
            "<=",
            0,
            name=f"{c.name}-com-mod-p-upper",
            mask=active_mod,
            scaling=scaling,
        )

    prior_status = first * status_before

    lhs = start_up - status_diff
    n.model.add_constraints(
        lhs, ">=", -prior_status, name=f"{c.name}-com-transition-start-up", mask=active
    )

    lhs = shut_down + status_diff
    n.model.add_constraints(
        lhs, ">=", prior_status, name=f"{c.name}-com-transition-shut-down", mask=active
    )

    com_mod_fix_i = com_mod_i.difference(ext_i)
    com_mod_ext_i = com_mod_i.intersection(ext_i)
    mod_attr = c._operational_attrs["nom_mod"]
    modules = nominal.sel(name=com_mod_fix_i) / c.da[mod_attr].sel(name=com_mod_fix_i)
    modules = modules.reindex(name=com_i, fill_value=1.0)
    modules = modules.where(~modules["name"].isin(com_mod_ext_i), 0.0)

    for kind, min_time, transition, sign, bound in (
        ("up", min_up_time_set, start_up, -1, 0),
        ("down", min_down_time_set, shut_down, 1, modules),
    ):
        if not (min_time > 0).any():
            continue
        shifted = [
            transition.to_linexpr().shift(snapshot=k).where(k < min_time).fillna(0)
            for k in range(int(min_time.max()))
        ]
        lhs = sign * status + merge(shifted)
        if kind == "down" and not com_mod_ext_i.empty:
            n_mod = n.model[f"{c.name}-n_mod"].sel(name=com_mod_ext_i)
            lhs = lhs.add(-n_mod, join="left")
        past = (-sign * switches).clip(min=0)
        held = (past * (past.lag + pos < min_time)).sum("lag")
        n_mod_i = com_i.intersection(c._n_mod_assets)
        if kind == "up" and not n_mod_i.empty:
            held_if_built = held.sel(name=n_mod_i)
            held = held.where(~held["name"].isin(n_mod_i), 0)
        rhs = bound - held
        mask = active & (min_time > 0)
        n.model.add_constraints(
            lhs, "<=", rhs, name=f"{c.name}-com-{kind}-time", mask=mask
        )
        if kind == "up" and not n_mod_i.empty:
            n_mod = n.model[f"{c.name}-n_mod"].sel(name=n_mod_i)
            lhs = n_mod - _max_modules(c, n_mod_i) * status.sel(name=n_mod_i)
            n.model.add_constraints(
                lhs,
                "<=",
                0,
                name=f"{c.name}-com-up-time-n_mod",
                mask=mask.sel(name=n_mod_i) & (held_if_built > 0),
            )

    # linearized approximation because committable can partly start up and shut down
    start_up_cost = c.da.start_up_cost.sel(name=com_i)
    shut_down_cost = c.da.shut_down_cost.sel(name=com_i)
    cost_equal_da = start_up_cost == shut_down_cost
    other_dims = [d for d in cost_equal_da.dims if d != "name"]
    cost_equal = cost_equal_da.all(other_dims).values

    # only valid additional constraints if start up costs equal to shut down costs
    if n._linearized_uc and not cost_equal.all():
        logger.warning(
            "The linear relaxation of the unit commitment cannot be "
            "tightened for all generators since the start up costs "
            "are not equal to the shut down costs in all snapshots. "
            "Proceed with the linear relaxation without the tightening by "
            "additional constraints for these. This might result in a longer "
            "solving time."
        )

    # tightening is only valid for fixed-capacity committables, since it uses
    # nominal as a parameter (for extendables p_nom is an optimization variable)
    cost_equal = cost_equal & com_i.isin(com_fix_i)

    if n._linearized_uc and cost_equal.any():
        # dispatch limit for partly start up/shut down for t-1
        ce_i = com_i[cost_equal]
        p_ce = p.sel(name=ce_i)
        start_up_ce = start_up.sel(name=ce_i)
        status_ce = status.sel(name=ce_i)
        p_init_ce = _dispatch_before(n, c, ce_i, sns, status_before.sel(name=ce_i))
        active_ce = active.sel(name=ce_i)
        active_prev_ce = active_ce & ((first == 0) | p_init_ce.notnull())

        p_prev = _previous(p_ce, p_init_ce, sns)
        status_prev = _previous(status_ce, status_before.sel(name=ce_i), sns)

        # parameters
        upper_p_ce = upper_p.sel(name=ce_i)
        lower_p_ce = lower_p.sel(name=ce_i)
        ramp_shut_down_ce = ramp_shut_down.sel(name=ce_i)
        ramp_start_up_ce = ramp_start_up.sel(name=ce_i)
        ramp_up_limit_ce = ramp_up_limit.sel(name=ce_i)
        ramp_down_limit_ce = ramp_down_limit.sel(name=ce_i)

        lhs = (
            p_prev
            - ramp_shut_down_ce * status_prev
            - (upper_p_ce - ramp_shut_down_ce) * (status_ce - start_up_ce)
        )
        scaling = c._scaling(ce_i)
        n.model.add_constraints(
            lhs,
            "<=",
            0,
            name=f"{c.name}-com-p-before",
            mask=active_prev_ce,
            scaling=scaling,
        )

        # dispatch limit for partly start up/shut down for t
        lhs = (
            p_ce
            - upper_p_ce * status_ce
            + (upper_p_ce - ramp_start_up_ce) * start_up_ce
        )
        n.model.add_constraints(
            lhs,
            "<=",
            0,
            name=f"{c.name}-com-p-current",
            mask=active_ce,
            scaling=scaling,
        )

        # ramp up if committable is only partly active and some capacity is starting up
        lhs = (
            p_ce
            - p_prev
            - (lower_p_ce + ramp_up_limit_ce) * status_ce
            + lower_p_ce * status_prev
            + (lower_p_ce + ramp_up_limit_ce - ramp_start_up_ce) * start_up_ce
        )
        n.model.add_constraints(
            lhs,
            "<=",
            0,
            name=f"{c.name}-com-partly-start-up",
            mask=active_prev_ce,
            scaling=scaling,
        )

        # ramp down if committable is only partly active and some capacity is shutting up
        lhs = (
            p_prev
            - p_ce
            - ramp_shut_down_ce * status_prev
            + (ramp_shut_down_ce - ramp_down_limit_ce) * status_ce
            - (lower_p_ce + ramp_down_limit_ce - ramp_shut_down_ce) * start_up_ce
        )
        n.model.add_constraints(
            lhs,
            "<=",
            0,
            name=f"{c.name}-com-partly-shut-down",
            mask=active_prev_ce,
            scaling=scaling,
        )


def define_maintenance_constraints(n: Network, sns: pd.Index, component: str) -> None:
    """Define maintenance scheduling constraints.

    Adds event count, window coverage and start validity constraints for
    maintainable components. Each maintenance event covers the minimal run of
    consecutive snapshots whose weightings sum to at least
    ``maintenance_duration`` (elapsed time). Dispatch coupling is handled by
    the existing operational constraint functions.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component ("Generator", "Link" or "Process")

    """
    c = n.c[component]
    maint_i = c.maintainables.intersection(c.active_assets)

    if maint_i.empty:
        return

    weightings = n.optimize._window.subset(sns).snapshot_weightings("generators").values
    maintenance = n.model[f"{c.name}-maintenance"]
    maintenance_start = n.model[f"{c.name}-maintenance_start"]
    active = c.da.active.sel(name=maint_i, snapshot=sns)

    duration = c.da.maintenance_duration.sel(name=maint_i)
    events = c.da.maintenance_events.sel(name=maint_i)

    n.model.add_constraints(
        maintenance_start.sum("snapshot") == events,
        name=f"{c.name}-maint-event-count",
    )

    T = len(sns)
    cum = weightings.cumsum()
    cum_prev = xr.DataArray(cum - weightings, dims="snapshot")
    t_idx = xr.DataArray(arange(T), dims="snapshot")

    # first snapshot index at which the window starting at t' has accumulated
    # at least maintenance_duration hours (relative tolerance for float weights)
    target = duration * (1 - 1e-6) + cum_prev
    window_end = xr.apply_ufunc(lambda v: searchsorted(cum, v), target)

    inactive_cum = (~active).cumsum("snapshot")
    end_inactive = inactive_cum.isel(snapshot=window_end.clip(max=T - 1))
    window_inactive = end_inactive - inactive_cum + ~active
    valid = active & (window_end < T) & (window_inactive == 0)

    # snapshots covering row t form the interval [window_start(t), t]; rows
    # truncated at the horizon start take any width >= t + 1 via min_periods
    window_start = xr.apply_ufunc(
        searchsorted,
        window_end,
        t_idx,
        input_core_dims=[["snapshot"], ["snapshot"]],
        output_core_dims=[["snapshot"]],
        vectorize=True,
    )
    width = t_idx - window_start + 1
    width = width.where(window_start > 0, width.max("snapshot"))

    coverage = [
        maintenance_start.rolling(snapshot=int(w), min_periods=1).sum() * (width == w)
        for w in unique(width.values)
    ]
    lhs = -maintenance + merge(coverage)
    n.model.add_constraints(lhs == 0, name=f"{c.name}-maint-window", mask=active)

    forbidden = active & ~valid
    if forbidden.any():
        n.model.add_constraints(
            maintenance_start.to_linexpr() == 0,
            name=f"{c.name}-maint-start-horizon",
            mask=forbidden,
        )

    ext_i = c.extendables.intersection(c.active_assets)
    modular_com = c.modulars.intersection(c.committables)
    maint_ext_i = maint_i.intersection(ext_i).difference(modular_com)
    if not maint_ext_i.empty:
        nom_attr = c._operational_attrs["nom"]
        p_nom = n.model[f"{c.name}-{nom_attr}"].sel(name=maint_ext_i)
        is_semi = DataArray(maint_ext_i.isin(c._semi_continuous), coords=[maint_ext_i])
        p_nom_min = c.da[f"{nom_attr}_min"].sel(name=maint_ext_i).where(~is_semi, 0)
        p_nom_max = c.da[f"{nom_attr}_max"].sel(name=maint_ext_i)
        m = maintenance.sel(name=maint_ext_i)
        z = n.model[f"{c.name}-maintenance_capacity"].sel(name=maint_ext_i)
        active_me = active.sel(name=maint_ext_i)

        scaling = c._scaling(maint_ext_i)
        n.model.add_constraints(
            z + p_nom_min <= p_nom + p_nom_min * m,
            name=f"{c.name}-maintcap_upper",
            mask=active_me,
            scaling=scaling,
        )
        n.model.add_constraints(
            z <= p_nom_max * m,
            name=f"{c.name}-maintcap_upper_nommax",
            mask=active_me,
            scaling=scaling,
        )
        n.model.add_constraints(
            z + p_nom_max >= p_nom + p_nom_max * m,
            name=f"{c.name}-maintcap_lower_nommax",
            mask=active_me,
            scaling=scaling,
        )
        lower_min = active_me & (p_nom_min > 0)
        if lower_min.any():
            n.model.add_constraints(
                z >= p_nom_min * m,
                name=f"{c.name}-maintcap_lower_nommin",
                mask=lower_min,
                scaling=scaling,
            )


def define_nominal_constraints_for_extendables(
    n: Network, component: str, attr: str
) -> None:
    """Define capacity constraints for extendable components.

    Sets capacity expansion constraints for components with extendable
    capacities. For each component, the constraint enforces:

    min_capacity ≤ capacity ≤ max_capacity

    where capacity is a decision variable representing the component's
    optimal capacity.

    Applies to Generator (p_nom), Line (s_nom), Transformer (s_nom), Link (p_nom),
    Process (p_nom), Store (e_nom), StorageUnit (p_nom).

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    component : str
        Name of the network component (e.g. "Generator", "StorageUnit")
    attr : str
        Name of the capacity attribute (e.g. "p_nom" for nominal power)

    Notes
    -----
    Components with infinite max_capacity values are handled through masking
    to avoid solver issues, particularly with GLPK which doesn't accept
    infinite values in constraints.

    """
    c = as_components(n, component)
    ext_i = c.extendables.intersection(c.active_assets)

    if ext_i.empty:
        return

    capacity = n.model[f"{c.name}-{attr}"]
    lower = c.da[attr + "_min"].sel(name=ext_i)
    upper = c.da[attr + "_max"].sel(name=ext_i)

    semi_i = c._semi_continuous.intersection(ext_i)
    plain_i = ext_i.difference(semi_i)
    if not plain_i.empty:
        n.model.add_constraints(
            capacity.sel(name=plain_i),
            ">=",
            lower.sel(name=plain_i),
            name=f"{c.name}-ext-{attr}-lower",
            scaling=c._scaling(plain_i),
        )
    if not semi_i.empty:
        n_mod = n.model[f"{c.name}-n_mod"].sel(name=semi_i)
        capacity_semi = capacity.sel(name=semi_i)
        lhs_lower = capacity_semi - n_mod * lower.sel(name=semi_i)
        lhs_upper = capacity_semi - n_mod * upper.sel(name=semi_i)
        scaling_semi = c._scaling(semi_i)
        n.model.add_constraints(
            lhs_lower,
            ">=",
            0,
            name=f"{c.name}-ext-{attr}-lower-semi-continuous",
            scaling=scaling_semi,
        )
        n.model.add_constraints(
            lhs_upper,
            "<=",
            0,
            name=f"{c.name}-ext-{attr}-upper-semi-continuous",
            scaling=scaling_semi,
        )

    is_finite = upper != inf
    if is_finite.any():
        n.model.add_constraints(
            capacity,
            "<=",
            upper,
            name=f"{c.name}-ext-{attr}-upper",
            mask=is_finite,
            scaling=c._scaling(ext_i),
        )


def _define_ramp_limit_big_m(
    n: Network,
    sns: pd.Index | pd.MultiIndex,
    c: Any,
    attr: str,
    idx: pd.Index,
    limit_up: DataArray,
    limit_down: DataArray,
    limit_start: DataArray,
    limit_shut: DataArray,
    no_up_limit: DataArray,
    no_down_limit: DataArray,
    mask: DataArray,
) -> None:
    """Add big-M ramp constraints for committable+extendable components."""
    m = n.model
    var_attr = "p"
    nom_attr = c._operational_attrs["nom"]

    M = c.get_committable_big_m_values(
        names=idx, committable_big_m=n._committable_big_m
    )

    p = m[f"{c.name}-{var_attr}"].sel(name=idx)
    p_nom = m[f"{c.name}-{nom_attr}"].sel(name=idx)
    status = m[f"{c.name}-status"].sel(name=idx)
    start_up = m[f"{c.name}-start_up"].sel(name=idx)
    shut_down = m[f"{c.name}-shut_down"].sel(name=idx)

    s_init = _status_before(n, c, idx, sns, 1).squeeze("lag", drop=True)
    p_init = _dispatch_before(n, c, idx, sns, s_init)

    p_prev_ce = _previous(p, p_init, sns)
    status_prev_ce = _previous(status, s_init, sns)

    lhs_delta = p - p_prev_ce
    mask = mask.sel(name=idx)
    mask_up = mask & ~no_up_limit.sel(name=idx)
    mask_down = mask & ~no_down_limit.sel(name=idx)

    lu = limit_up.sel(name=idx)
    ld = limit_down.sel(name=idx)
    ls = limit_start.sel(name=idx)
    lsh = limit_shut.sel(name=idx)

    scaling = c._scaling(idx)
    m.add_constraints(
        lhs_delta <= lu * p_nom + M * (1 - status_prev_ce),
        name=f"{c.name}-{attr}-ramp_limit_up-run-bigM",
        mask=mask_up,
        scaling=scaling,
    )

    m.add_constraints(
        lhs_delta <= ls * p_nom + M * (1 - start_up),
        name=f"{c.name}-{attr}-ramp_limit_up-start-bigM",
        mask=mask_up,
        scaling=scaling,
    )

    m.add_constraints(
        lhs_delta >= -ld * p_nom - M * (1 - status),
        name=f"{c.name}-{attr}-ramp_limit_down-run-bigM",
        mask=mask_down,
        scaling=scaling,
    )

    m.add_constraints(
        lhs_delta >= -lsh * p_nom - M * (1 - shut_down),
        name=f"{c.name}-{attr}-ramp_limit_down-shut-bigM",
        mask=mask_down,
        scaling=scaling,
    )


def define_ramp_limit_constraints(
    n: Network, sns: pd.Index, component: str, attr: str
) -> None:
    """Define ramp rate limit constraints for components.

    Sets ramp rate constraints to limit the change in output between
    consecutive time periods. The constraints are defined for fixed,
    extendable, and committable components, with different formulations
    for each case.

    Applies to Generator (p), Link (p) and Process (p).

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component (e.g. "Generator")
    attr : str
        Name of the dispatch attribute (e.g. "p" for active power)

    Notes
    -----
    For rolling horizon optimization, the function handles linking between
    optimization windows by including the previous snapshot's dispatch value.

    For committable components, ramp constraints incorporate the unit commitment
    status and special ramp limits for start-up and shut-down periods.

    For extendable components, ramp constraints are defined relative to the
    variable capacity, ensuring consistency in the optimization.

    """
    m = n.model
    c = n.c[component]
    var_attr = "p"
    nom_attr = c._operational_attrs["nom"]

    if {"ramp_limit_up", "ramp_limit_down"}.isdisjoint(c.static.columns):
        return

    if c.static.empty:
        return

    idx = c.active_assets
    # Label-indexed on name so masks broadcast against the scenario arrays.
    is_ext = DataArray(idx.isin(c.extendables), coords=[idx])
    is_com = DataArray(idx.isin(c.committables), coords=[idx])
    is_modular = DataArray(idx.isin(c.modulars), coords=[idx])
    is_com_ext = is_com & is_ext & ~is_modular
    is_com_mod = is_com & is_modular
    is_com_fix = is_com & ~is_com_ext

    limit_up = c.da.ramp_limit_up.sel(snapshot=sns, name=idx)
    limit_down = c.da.ramp_limit_down.sel(snapshot=sns, name=idx)
    limit_start = c.da.ramp_limit_start_up.sel(snapshot=sns, name=idx)
    limit_shut = c.da.ramp_limit_shut_down.sel(snapshot=sns, name=idx)

    no_up_limit = limit_up.isnull() & limit_start.isnull()
    no_down_limit = limit_down.isnull() & limit_shut.isnull()
    all_null = (no_up_limit & no_down_limit).all()
    if all_null:
        return

    limit_up = limit_up.fillna(1.0)
    limit_down = limit_down.fillna(1.0)
    limit_start = limit_start.fillna(1.0)
    limit_shut = limit_shut.fillna(1.0)

    # Status counts modules for modular committables, so they ramp per module
    nom_mod_attr = c._operational_attrs["nom_mod"]
    p_nom = c.da[nom_attr].sel(name=idx).where(~is_ext, 0)
    if is_com_mod.any():
        p_nom = p_nom.where(~is_com_mod, c.da[nom_mod_attr].sel(name=idx))
    is_ext_main = is_ext & ~is_com
    p_nom_ext_var = None
    if is_ext_main.any():
        ext_main_names = idx[is_ext_main.values]
        p_nom_ext_var = m[f"{c.name}-{nom_attr}"].sel(name=ext_main_names)

    status = DataArray(1, coords=[sns, idx], dims=["snapshot", "name"])
    if is_com_fix.any():
        com_main_names = idx[is_com_fix.values]
        status = status.where(~is_com_fix, 0)
        status = LinearExpression.from_constant(m, status)
        status_var = m[f"{c.name}-status"].sel(name=com_main_names)
        status = status.add(status_var, join="left")

    s_init = _status_before(n, c, idx, sns, 1).squeeze("lag", drop=True)
    p_init = _dispatch_before(n, c, idx, sns, s_init)
    mask = _has_previous(n, c, idx, sns, p_init)

    p = m[f"{c.name}-{var_attr}"]
    p_prev = _previous(p.sel(name=idx), p_init, sns)
    status_prev = _previous(status, s_init, sns)

    non_com_ext = ~is_com_ext
    lhs = p - p_prev
    rhs = limit_up * p_nom * status_prev
    if is_com_fix.any():
        rhs = rhs + limit_start * p_nom * (status - status_prev)
    if p_nom_ext_var is not None:
        if not isinstance(rhs, LinearExpression):
            rhs = LinearExpression.from_constant(m, rhs)
        rhs = rhs.add(limit_up.sel(name=ext_main_names) * p_nom_ext_var, join="left")
        rhs = rhs.sel(name=idx)
    mask_up = mask & ~no_up_limit & non_com_ext
    scaling = c._scaling(idx)
    m.add_constraints(
        lhs <= rhs,
        name=f"{c.name}-{attr}-ramp_limit_up",
        mask=mask_up,
        scaling=scaling,
    )

    lhs = p - p_prev
    rhs = -limit_down * p_nom * status
    if is_com_fix.any():
        rhs = rhs - limit_shut * p_nom * (status_prev - status)
    if p_nom_ext_var is not None:
        if not isinstance(rhs, LinearExpression):
            rhs = LinearExpression.from_constant(m, rhs)
        rhs = rhs.add(-limit_down.sel(name=ext_main_names) * p_nom_ext_var, join="left")
        rhs = rhs.sel(name=idx)
    mask_down = mask & ~no_down_limit & non_com_ext
    m.add_constraints(
        lhs >= rhs,
        name=f"{c.name}-{attr}-ramp_limit_down",
        mask=mask_down,
        scaling=scaling,
    )

    if is_com_ext.any():
        _define_ramp_limit_big_m(
            n,
            sns,
            c,
            attr,
            idx[is_com_ext.values],
            limit_up,
            limit_down,
            limit_start,
            limit_shut,
            no_up_limit,
            no_down_limit,
            mask,
        )


def define_ramp_limit_window_constraints(
    n: Network, sns: pd.Index, component: str, attr: str
) -> None:
    """Define window ramp limit constraints for components.

    With sub-hourly snapshots, ramp capability need not be proportional
    to time: a unit may ramp fast over a few minutes but be limited over
    an hour. ``ramp_limit_window_up`` / ``ramp_limit_window_down`` bound
    the change in output over ``ramp_limit_window_size`` snapshots,

        p_t - p_{t-k} <= ramp_limit_window_up * p_nom
        p_t - p_{t-k} >= -ramp_limit_window_down * p_nom

    complementing the per-snapshot ``ramp_limit_up`` / ``ramp_limit_down``.
    Limits are per unit of nominal power and ignored if NaN. Snapshots
    whose window reaches before the optimisation window are not
    constrained. Applies to Generator, Link and Process.
    """
    m = n.model
    c = n.c[component]
    if c.static.empty or "ramp_limit_window_size" not in c.static.columns:
        return
    idx = c.active_assets
    sizes = c.static["ramp_limit_window_size"].reindex(idx).fillna(0).astype(int)
    if (sizes <= 0).all():
        return
    nom_attr = c._operational_attrs["nom"]
    is_ext = DataArray(idx.isin(c.extendables), coords=[idx])
    p = m[f"{c.name}-p"].sel(name=idx)
    for k, group in sizes[sizes > 0].groupby(sizes[sizes > 0]):
        names = group.index
        if k >= len(sns):
            continue
        limit_up = c.da.ramp_limit_window_up.sel(snapshot=sns, name=names)
        limit_down = c.da.ramp_limit_window_down.sel(snapshot=sns, name=names)
        if limit_up.isnull().all() and limit_down.isnull().all():
            continue
        lhs = p.sel(name=names) - p.sel(name=names).shift(snapshot=int(k))
        # Nominal power: static value, or variable for extendables.
        p_nom = c.da[nom_attr].sel(name=names).where(~is_ext.sel(name=names), 0)
        rhs_up = limit_up.fillna(1.0) * p_nom
        rhs_down = -limit_down.fillna(1.0) * p_nom
        ext_names = names[is_ext.sel(name=names).values]
        if len(ext_names):
            p_nom_var = m[f"{c.name}-{nom_attr}"].sel(name=ext_names)
            rhs_up = (
                LinearExpression.from_constant(m, rhs_up)
                .add(limit_up.fillna(1.0).sel(name=ext_names) * p_nom_var, join="left")
                .sel(name=names)
            )
            rhs_down = (
                LinearExpression.from_constant(m, rhs_down)
                .add(
                    -limit_down.fillna(1.0).sel(name=ext_names) * p_nom_var, join="left"
                )
                .sel(name=names)
            )
        in_window = DataArray(
            [i >= k for i in range(len(sns))], coords=[sns], dims=["snapshot"]
        )
        active = c.da.active.sel(snapshot=sns, name=names) & in_window
        m.add_constraints(
            lhs <= rhs_up,
            name=f"{c.name}-{attr}-ramp_limit_window_up-{k}",
            mask=active & ~limit_up.isnull(),
            scaling=c._scaling(names),
        )
        m.add_constraints(
            lhs >= rhs_down,
            name=f"{c.name}-{attr}-ramp_limit_window_down-{k}",
            mask=active & ~limit_down.isnull(),
            scaling=c._scaling(names),
        )


def define_ramp_cost_constraints(n: Network, sns: pd.Index, component: str) -> None:
    """Define the ramp variables with `ramp_up - ramp_down == p - p_prev`.

    Only where `ramp_up_cost` or `ramp_down_cost` is non-zero.
    Applies to Generator, Link and Process.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component (e.g. "Generator")

    """
    m = n.model
    c = n.c[component]

    if c.static.empty or "ramp_up_cost" not in c.static:
        return

    idx = c.active_assets
    ramp_up_cost = c.da.ramp_up_cost.sel(snapshot=sns, name=idx)
    ramp_down_cost = c.da.ramp_down_cost.sel(snapshot=sns, name=idx)
    priced = (ramp_up_cost != 0) | (ramp_down_cost != 0)
    names = _flagged_names(priced)
    if not names:
        return
    idx = pd.Index(names, name=idx.name)

    s_init = _status_before(n, c, idx, sns, 1).squeeze("lag", drop=True)
    p_init = _dispatch_before(n, c, idx, sns, s_init)
    mask = _has_previous(n, c, idx, sns, p_init) & priced.sel(name=idx)
    scaling = c._scaling(idx)

    ramps = [
        m.add_variables(
            lower=0,
            coords=mask.coords,
            name=f"{c.name}-{attr}",
            mask=mask,
            scaling=scaling,
        )
        for attr in ("ramp_up", "ramp_down")
    ]
    p = m[f"{c.name}-p"].sel(name=idx)
    m.add_constraints(
        ramps[0] - ramps[1] - p + _previous(p, p_init, sns) == 0,
        name=f"{c.name}-p-ramp_cost",
        mask=mask,
        scaling=scaling,
    )


def _flagged_names(mask: DataArray) -> list[str]:
    """Names of the assets for which `mask` holds in any scenario."""
    flagged = mask.any([d for d in mask.dims if d != "name"])
    return flagged.indexes["name"][flagged.values].tolist()


def _get_delay_config(
    c: _Multiport,
) -> dict[str, tuple[pd.Series | int, pd.Series | bool]]:
    """Get delay and cyclic_delay configuration for each output port.

    Parameters
    ----------
    c : _Multiport
        _Multiport component (Link or Process).

    Returns
    -------
    dict
        Mapping of port_suffix to (delays, cyclics) pair. If no delay columns
        exist, returns scalar values (0, True).

    """
    config = {}
    for port in c._output_ports:
        suffix = c._port_suffix(port)
        delay_col = f"delay{suffix}"
        cyclic_col = f"cyclic_delay{suffix}"

        if delay_col in c.static.columns:
            config[suffix] = (
                invariant(c.static[delay_col]),
                invariant(c.static[cyclic_col]),
            )
        else:
            config[suffix] = (0, True)
    return config


def _iter_balance_coeffs(
    c: _Multiport, sns: Sequence
) -> Iterator[tuple[str, Any, pd.Index, str]]:
    """Iterate over all balance arguments to get coefficient values per port.

    Parameters
    ----------
    c : _Multiport
        _Multiport component (Link or Process).
    sns : Sequence
        Snapshot index.

    Yields
    ------
    bus_col : str
        Bus column name (e.g., "bus0", "bus1")
    coeff : xr.DataArray
        Coefficient values for the component
    names : pd.Index
        Component names with this delay configuration

    """
    if c.empty:
        return

    active = c.active_assets

    for port in c._output_ports:
        suffix = c._port_suffix(port)
        coeff = (
            c.da[c._port_coefficient_attr(port)].where(c.da.active, 0).sel(snapshot=sns)
        )
        if not active.empty:
            yield (f"bus{port}", coeff.sel(name=active), active, suffix)


def _iter_balance_delay(
    c: _Multiport, active: pd.Index, suffix: str
) -> Iterator[tuple[pd.Index, int, bool]]:
    """Iterate over all balance arguments, separating immediate and delayed.

    Parameters
    ----------
    c : _Multiport
        _Multiport component (Link or Process).
    active : pd.Index
        Active component names
    suffix : str
        Port suffix (e.g., "", "1", "2") for which to get delay configuration

    Yields
    ------
    names : pd.Index
        Component names with this delay configuration
    delay : int
        Delay in time units (0 for immediate, >0 for delayed)
    is_cyclic : bool
        Whether delay wraps around the horizon

    """
    delay_config = _get_delay_config(c)
    delays, cyclics = delay_config[suffix]

    static = pd.DataFrame({"_delay": delays, "_cyclic": cyclics}, index=c.names)
    for (d, cyc), group in static.groupby(["_delay", "_cyclic"]):
        delay_int = int(d)
        names = group.index.intersection(active)

        if not names.empty:
            yield (
                names,
                delay_int,
                bool(cyc),
            )


def _apply_delay_shift(
    n: Network,
    sns: pd.Index,
    c: _Multiport,
    in_var: Variable,
    names: pd.Index,
    delay: int,
    is_cyclic: bool,
) -> LinearExpression:
    """Apply delay shift to a mulitport dispatch variable.

    Parameters
    ----------
    n : Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    c : _Multiport
        _Multiport component (Link or Process)
    in_var : Variable
        Input variable to be shifted
    names : pd.Index
        Names of components for which to apply the delay shift
    delay : int
        Delay in time units (0 for immediate, >0 for delayed)
    is_cyclic : bool
        Whether delay wraps around the horizon

    Returns
    -------
    LinearExpression

    """
    comp_p = in_var.sel(name=names)
    if delay <= 0:
        return comp_p.to_linexpr()

    window = n.optimize._window.subset(sns)
    weightings = window.snapshot_weightings("generators")
    src_snapshot_pos, valid = c.get_delay_source_indexer(
        sns,
        weightings.to_numpy(),
        delay,
        is_cyclic,
        window.period_of.to_numpy() if window.has_periods else None,
    )
    shifted_p = window.take(comp_p, src_snapshot_pos)
    valid_mask = snapshot_array(valid.astype(float), window.model_index)
    return window.drop_aux(shifted_p * valid_mask)


def define_nodal_balance_constraints(
    n: Network,
    sns: pd.Index,
    piecewise_options: list[PiecewiseOptions],
    transmission_losses: bool | int | dict = False,
    buses: Sequence | None = None,
    suffix: str = "",
) -> None:
    """Define energy balance constraints at each node.

    Creates constraints ensuring that the sum of power injections at each node
    equals the demand at that node for each snapshot. This is the core constraint
    implementing Kirchhoff's Current Law (KCL) in the power system model. However,
    the logic is not limited to power networks and spans to other energy carriers.

    Using an example of power system, the general form of the constraint is:

    sum(power_injections) = sum(power_withdrawals)

    where power injections include generation, storage discharge, and incoming branch flows,
    while power withdrawals include loads, storage charging, and outgoing branch flows.

    Applies to Generator (p), Line (s), Transformer (s), Link (p), Process (p),
    Store (p), Load (p), StorageUnit (p_dispatch, p_store).

    Notes
    -----
    * StorageUnit net power (p_dispatch - p_store) is calculated after optimization
    * StorageUnit (spill) var is not in the nodal balance - it's handled internally within the storage unit energy balance

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    piecewise_options : list[PiecewiseOptions]
        Options to override default piecewise constraint settings.
    transmission_losses : int | dict, default 0
        If truthy, transmission losses are considered in the power balance.
    buses : Sequence | None, default None
        Subset of buses for which to define constraints; if None, all buses are used
    suffix : str, default ""
        Optional suffix to append to constraint names and dimensions

    Notes
    -----
    Link components with multiple buses are handled with their respective
    efficiency factors for conversion between energy carriers.

    Process components are handled with their respective rate factors.

    The function raises an error if there's a bus with non-zero load but no
    connected components to provide power.

    """
    m = n.model
    if buses is None:
        buses = n.c.buses.static.index.unique("name")

    args: list[Any] = [
        ["Generator", "p", "bus", 1],
        ["Store", "p", "bus", 1],
        ["StorageUnit", "p_dispatch", "bus", 1],
        ["StorageUnit", "p_store", "bus", -1],
        ["Line", "s", "bus0", -1],
        ["Line", "s", "bus1", 1],
        ["Transformer", "s", "bus0", -1],
        ["Transformer", "s", "bus1", 1],
        ["Link", "p", "bus0", -1],
    ]

    if transmission_losses:
        args.extend(
            [
                ["Line", "loss", "bus0", -0.5],
                ["Line", "loss", "bus1", -0.5],
                ["Transformer", "loss", "bus0", -0.5],
                ["Transformer", "loss", "bus1", -0.5],
            ]
        )

    exprs = []

    for component, attr, column, sign in args:
        c = n.c[component]
        if c.static.empty:
            continue

        var = m[f"{c.name}-{attr}"]
        if "sign" in c.static:
            sign = sign * c.da.sign.sel(name=var.indexes["name"].values)

        expr = sign * var

        cbuses = c._as_xarray(column)
        cbuses = cbuses.sel(name=c.active_assets)
        # Only keep the first scenario if there are multiple
        if n.has_scenarios:
            cbuses = cbuses.isel(scenario=0, drop=True)

        # `numpy.isin` on object arrays scales poorly; use pandas hashing instead
        mask = pd.Index(cbuses.data).isin(buses)

        if not mask.any():
            continue

        cbuses = cbuses[mask].rename("Bus")

        # drop non-existent multiport buses which are ''
        if (
            c.name in n.controllable_branch_components
            and isinstance(c, _Multiport)
            and column in ["bus" + i for i in c.additional_ports]
        ):
            cbuses = cbuses[cbuses != ""]

        expr = expr.sel(name=cbuses.coords["name"].values)
        if expr.size:
            exprs.append(_groupby_bus(expr, cbuses))

    for component in ("Process", "Link"):
        c = n.c[component]
        for bus_col, coeff, names, port_suffix in _iter_balance_coeffs(c, sns):
            var = m[f"{c.name}-p"]

            cbuses = c._as_xarray(bus_col)
            cbuses = cbuses.sel(name=names)
            if n.has_scenarios:
                cbuses = cbuses.isel(scenario=0, drop=True)
            # `numpy.isin` on object arrays scales poorly; use pandas hashing.
            # Also drop non-existent multiport buses, which are "".
            labels = pd.Index(cbuses.data)
            mask = labels.isin(buses) & (labels != "")

            if not mask.any():
                continue

            cbuses = cbuses[mask].rename("Bus")

            pw_schema = c._piecewise_schema(coeff.name)
            piecewise_var = None
            if not pw_schema.empty:
                extra_options = filter(
                    lambda p: p.component == c.name and p.attribute == coeff.name,
                    piecewise_options,
                )
                status = (
                    None
                    if c.committables.intersection(names).empty
                    else m[f"{c.name}-status"]
                )
                piecewise_var = define_piecewise(
                    n.model,
                    c,
                    x_var=m[f"{c.name}-p"],
                    pw_attr=coeff.name,
                    aux_var_name=c._piecewise_aux_var(coeff.name),
                    active_names=names,
                    sign="=",
                    cumulative_attr=False,
                    extra_options=extra_options,
                    scaling=c,
                    status=status,
                )

            for d_names, delay, is_cyclic in _iter_balance_delay(c, names, port_suffix):
                if piecewise_var is not None:
                    piecewise_names = piecewise_var.indexes["name"]
                    groups = [
                        (d_names.difference(piecewise_names), var, True),
                        (d_names.intersection(piecewise_names), piecewise_var, False),
                    ]
                else:
                    groups = [(d_names, var, True)]

                for group_names, source, multiply in groups:
                    group_names = cbuses.indexes["name"].intersection(group_names)
                    if group_names.empty:
                        continue
                    group_cbuses = cbuses.sel(name=group_names)
                    expr = _apply_delay_shift(
                        n, sns, c, source, group_names, delay, is_cyclic
                    )
                    if multiply:
                        expr = expr * coeff.sel(name=group_names)
                    exprs.append(_groupby_bus(expr, group_cbuses))

    exprs.extend(flow_based_balance_terms(n, buses))
    lhs = merge(exprs, join="outer").reindex(name=buses)

    # Prepare the RHS
    loads = as_components(n, "Load")

    if loads.static.empty:
        rhs = DataArray(
            0.0,
            coords={"snapshot": sns, "name": buses},
            dims=["snapshot", "name"],
        )
    else:
        active_mask = loads.da.active.sel(name=loads.active_assets, snapshot=sns)
        loads_values = (-loads.da.p_set * loads.da.sign).where(active_mask)
        loads_values = loads_values.reindex(name=loads.static.index.unique("name"))
        load_buses = loads._as_xarray("bus").rename("Bus")
        if n.has_scenarios:
            load_buses = load_buses.isel(scenario=0, drop=True)

        # group by bus, then reindex over *all* buses (fill zeros where no loads)
        rhs = (
            loads_values.groupby(load_buses)
            .sum()
            .rename(Bus="name")
            .reindex(name=buses, fill_value=0)
        )

    empty_nodal_balance = ~lhs.has_terms

    if empty_nodal_balance.any():
        if (empty_nodal_balance & (rhs != 0)).any().item():
            msg = "Empty LHS with non-zero RHS in nodal balance constraint."
            raise ValueError(msg)

        mask = ~empty_nodal_balance
    else:
        mask = None

    n.model.add_constraints(
        lhs,
        "=",
        rhs,
        name=f"Bus{suffix}-nodal_balance",
        mask=mask,
        scaling=n.c.buses._scaling(buses),
    )


def _groupby_bus(
    expr: LinearExpression, bus_mapping: DataArray, **sel: Any
) -> LinearExpression:
    """Group an expression by bus using a provided bus mapping."""
    return (
        expr.sel(**sel)
        .groupby(bus_mapping.sel(**sel).rename("Bus"))
        .sum()
        .rename(Bus="name")
    )


def _optimised_phase_shifts(m: Model) -> pd.Index:
    """Get names of transformers with an optimised phase shift."""
    if PHASE_SHIFT not in m.variables:
        return pd.Index([])
    return m[PHASE_SHIFT].indexes["name"]


def define_kirchhoff_voltage_constraints(
    n: Network, sns: pd.Index, cycle_basis_method: str = "bfs-refined"
) -> None:
    """Define Kirchhoff's Voltage Law constraints for networks.

    Creates constraints ensuring that the sum of potential differences across
    branches around all cycles in the network must sum to zero. For each cycle
    in the network graph, the constraint enforces:

    sum_{l in cycle} C_lk * (x_l * s_l + phase_shift_l) = 0

    where
        C_lk : cycle-direction sign (-1, 0, +1) of branch l in cycle k
        x_l : series reactance or resistance of branch l (depending on AC/DC)
        s_l : branch flow variable for branch l in the cycle
        phase_shift_l : transformer phase shift in radians (zero otherwise)

    Applies to Line, Transformer, and Link (passive branch components). A
    transformer phase shift enters the cycle sum as a constant when fixed
    (`phase_shift`) or as a per-snapshot decision variable when optimisable
    (`phase_shift_min < phase_shift_max`). The contributions are added per
    investment period so cycle constraints stay isolated across periods.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    cycle_basis_method : str, default "bfs-refined"
        Method used to construct the cycle basis underlying the constraints,
        either ``"bfs-refined"`` or ``"paton"``.

    Notes
    -----
    While there are different formulations of KVL, the cycle-based
    formulation was found to be much faster than other formulations
    due to its sparsity, as shown in [3]_.

    The function first determines the network topology including cycles for each
    network component (AC and DC sub-networks), then creates constraints for
    each cycle.

    For multi-investment period models, the function creates separate constraints
    for each investment period, reflecting the changing network topology over time.

    The impedances are scaled by 1e5 to improve numerical conditioning. In the
    solver, the rows are additionally scaled by the `Bus.scaling` of the
    sub-network.

    References
    ----------
    [3] J. Hörsch et al., "Linear optimal power flow using cycle flows,"
        Electric Power Systems Research, vol. 158, pp. 126-135, 2018,
        https://doi.org/10.1016/j.epsr.2020.106908

    """
    m = n.model
    n.calculate_dependent_values()

    window = n.optimize._window.subset(sns)
    deg_to_rad = np.pi / 180.0
    lhs_parts = []
    scaling_parts = []
    for period, snapshots in window.iter_periods():
        C_weighted = n.cycle_matrix(
            investment_period=period,
            apply_weights=True,
            cycle_basis_method=cycle_basis_method,
        )
        if C_weighted.empty:
            continue

        exprs = []
        factors = []
        for c in C_weighted.index.unique("type"):
            C_branch = DataArray(C_weighted.loc[c])
            active_names = C_branch.indexes["name"].intersection(n.c[c].active_assets)
            if active_names.empty:
                continue
            C_branch = C_branch.sel(name=active_names)
            flow = m[f"{c}-s"].sel(snapshot=snapshots, name=active_names)
            exprs.append(flow @ C_branch * 1e5)
            branch_factor = DataArray(n.c[c]._scaling(active_names))
            factors.append(branch_factor.where(C_branch != 0).max("name"))
        lhs_period = reduce(add, exprs)
        cycle_factor = xr.concat(factors, "type", join="outer").max("type")

        if "Transformer" in C_weighted.index.unique("type"):
            C_plain = n.cycle_matrix(
                investment_period=period,
                apply_weights=False,
                cycle_basis_method=cycle_basis_method,
            )
            C_trafos = C_plain.loc["Transformer"]

            tr = n.c.Transformer
            names = C_trafos.index.intersection(tr.active_assets)
            optimised = names.isin(_optimised_phase_shifts(m))

            contributions = [(names[~optimised], tr.da["phase_shift"])]
            if optimised.any():
                contributions.append((names[optimised], m[PHASE_SHIFT]))
            for names, angle in contributions:
                C = DataArray(C_trafos.loc[names])
                sel = angle.sel(name=names, snapshot=snapshots)
                lhs_period = lhs_period + (sel @ C) * deg_to_rad * 1e5

        lhs_parts.append(lhs_period)
        scaling_parts.append(cycle_factor.broadcast_like(lhs_period.const))

    if lhs_parts:
        check_sub_networks(n)
        lhs = window.merge(lhs_parts)
        con = lhs == 0
        mask = con.rhs.notnull()
        scaling = window.concat(scaling_parts, 1.0).fillna(1.0)
        m.add_constraints(con, name=KVL, mask=mask, scaling=scaling)


def define_voltage_angle_constraints(n: Network, sns: pd.Index) -> None:
    """Define voltage angle difference limits for lines and transformers.

    Caps the magnitude of the linearised voltage angle difference across each
    AC line and transformer to ``v_ang_max`` (in degrees). The difference
    equals ``x_pu_eff * s`` for lines and ``x_pu_eff * s + phase_shift`` for
    transformers, so the limit becomes a symmetric bound after dividing
    through the strictly positive ``x_pu_eff``:

    -deg2rad(v_ang_max) / x_pu_eff <= s + phase_shift / x_pu_eff <= deg2rad(v_ang_max) / x_pu_eff

    A fixed ``phase_shift`` shifts the flow bounds; an optimised phase shift
    (``phase_shift_min < phase_shift_max``) enters the constraint as a variable.
    Constraints are only created for assets with a finite ``v_ang_max``. The
    deprecated ``v_ang_min`` is ignored; ``v_ang_max`` applies symmetrically.

    See the MATPOWER manual (https://matpower.org/docs/MATPOWER-manual.pdf),
    pages 76-77, for background on voltage angle difference limits.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints

    """
    model_sns = n.optimize._window.subset(sns).model_index

    for c_name in ("Line", "Transformer"):
        c = as_components(n, c_name)
        static = c.static

        if isfinite(static["v_ang_min"]).any():
            warnings.warn(
                f"The `v_ang_min` attribute of {c_name} is deprecated and "
                "ignored. `v_ang_max` applies symmetrically as an absolute "
                "voltage angle difference limit.",
                DeprecationWarning,
                stacklevel=2,
            )

        finite = isfinite(static["v_ang_max"])
        assets_i = finite[finite].index.unique("name").intersection(c.active_assets)
        if c_name == "Line":
            assets_i = assets_i[invariant(c.static.carrier)[assets_i] == "AC"]
        if assets_i.empty:
            continue

        x_pu_eff = c.da["x_pu_eff"].sel(name=assets_i)
        cap = c.da["v_ang_max"].sel(name=assets_i) * DEG2RAD / x_pu_eff
        s = n.model[f"{c_name}-s"].sel(name=assets_i, snapshot=model_sns)
        active = c.da.active.sel(name=assets_i, snapshot=model_sns) & isfinite(cap)

        if c_name == "Line":
            scaling = c._scaling(assets_i)
            n.model.add_constraints(
                s, ">=", -cap, name="Line-v_ang-lower", mask=active, scaling=scaling
            )
            n.model.add_constraints(
                s, "<=", cap, name="Line-v_ang-upper", mask=active, scaling=scaling
            )
            continue

        varying = assets_i.isin(_optimised_phase_shifts(n.model))
        fixed_i = assets_i[~varying]
        var_i = assets_i[varying]

        if not fixed_i.empty:
            offset = (
                DEG2RAD
                * c.da["phase_shift"].sel(name=fixed_i, snapshot=model_sns)
                / x_pu_eff.sel(name=fixed_i)
            )
            lhs = s.sel(name=fixed_i)
            mask = active.sel(name=fixed_i)
            scaling = c._scaling(fixed_i)
            n.model.add_constraints(
                lhs,
                ">=",
                -cap.sel(name=fixed_i) - offset,
                name="Transformer-v_ang-lower",
                mask=mask,
                scaling=scaling,
            )
            n.model.add_constraints(
                lhs,
                "<=",
                cap.sel(name=fixed_i) - offset,
                name="Transformer-v_ang-upper",
                mask=mask,
                scaling=scaling,
            )

        if not var_i.empty:
            ps = n.model[PHASE_SHIFT].sel(name=var_i, snapshot=model_sns)
            lhs = s.sel(name=var_i) + ps * (DEG2RAD / x_pu_eff.sel(name=var_i))
            mask = active.sel(name=var_i)
            cap_var = cap.sel(name=var_i)
            scaling = c._scaling(var_i)
            n.model.add_constraints(
                lhs,
                ">=",
                -cap_var,
                name="Transformer-v_ang-var-lower",
                mask=mask,
                scaling=scaling,
            )
            n.model.add_constraints(
                lhs,
                "<=",
                cap_var,
                name="Transformer-v_ang-var-upper",
                mask=mask,
                scaling=scaling,
            )


def define_fixed_nominal_constraints(n: Network, component: str, attr: str) -> None:
    """Define constraints for fixing component capacities to specified values.

    Sets constraints to fix nominal (capacity) variables of components to values
    specified in the corresponding '_set' attribute.

    Applies to Generator (p_nom), Line (s_nom), Transformer (s_nom), Link (p_nom),
    Store (e_nom), StorageUnit (p_nom).

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    component : str
        Name of the network component (e.g. "Generator", "StorageUnit")
    attr : str
        Name of the capacity attribute (e.g. "p_nom" for nominal power)

    Notes
    -----
    The function only creates constraints for components that have non-NaN
    values in their '{attr}_set' attribute.

    """
    c = as_components(n, component)
    if attr + "_set" not in c.static:
        return

    names = c.static[attr + "_set"].dropna().index.unique("name")

    if names.empty:
        return

    fix = c.da[attr + "_set"].sel(name=names)
    var = n.model[f"{component}-{attr}"].sel(name=names)
    n.model.add_constraints(
        var,
        "=",
        fix,
        name=f"{component}-{attr}_set",
        mask=fix.notnull(),
        scaling=c._scaling(names),
    )


def define_modular_constraints(n: Network, component: str, attr: str) -> None:
    """Define constraints for modular capacity expansion.

    Sets constraints ensuring that the optimal capacity of a component is
    an integer multiple of a specified module size. This implements discrete
    capacity expansion for components with modular units.

    For each modular component, the constraint enforces:

    capacity = n_modules * module_size

    where n_modules is an integer decision variable and module_size is the
    specified size of each module.

    Applies to Generator (p_nom), Line (s_nom), Transformer (s_nom), Link (p_nom),
    Process (p_nom), Store (e_nom), StorageUnit (p_nom).

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    component : str
        Name of the network component (e.g. "Generator", "StorageUnit")
    attr : str
        Name of the capacity attribute (e.g. "p_nom" for nominal power)

    Notes
    -----
    This function is used for components where capacity expansion must occur
    in discrete steps rather than continuous values, reflecting the reality
    of many energy system technologies.

    The function only applies to components that are both extendable and have
    a positive module size specified in the '{attr}_mod' attribute. The binary
    build decision of semi-continuous components (`build_mode="semi_continuous"`) is linked to
    the capacity bounds in `define_nominal_constraints_for_extendables`.

    """
    m = n.model
    c = as_components(n, component)

    mod_i = c.extendables.intersection(c.modulars).intersection(c.active_assets)
    if mod_i.empty:
        return

    mod_attr = c._operational_attrs["nom_mod"]
    modular_capacity = c.da[mod_attr].sel(name=mod_i)
    capacity = m[f"{c.name}-{attr}"].sel(name=mod_i)
    n_mod = m[f"{c.name}-n_mod"].sel(name=mod_i)

    con = capacity - n_mod * modular_capacity == 0
    m.add_constraints(
        con, name=f"{c.name}-{attr}_modularity", scaling=c._scaling(mod_i)
    )


def define_committability_variables_constraints_with_fixed_upper_limit(
    n: Network, sns: pd.Index, component: str, attr: str
) -> None:
    """Define upper limit constraints for committable unit status variables with fixed limits.

    This function sets the upper limit of committable variables (status, start-up, shut-down)
    for components with fixed upper limits. The upper limit corresponds to:

    a) The installed number of modules for committable, non-extendable components with modularity.
       The number of modules is calculated as: nominal_capacity / module_size (e.g., p_nom / p_nom_mod)

    b) The value 1 for all committable components without modularity, regardless of whether
       they are extendable or not.

    For case a), if the number of modules is not an integer, the function raises a ValueError.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component (e.g. "Generator", "Link")
    attr : str
        Name of the capacity attribute (e.g. "p_nom" for nominal power)

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If non-extendable modular components have nominal capacity that is not
        an integer multiple of their module size

    Notes
    -----
    This function is part of the modular unit commitment formulation that allows
    committable components to have discrete capacity expansion.

    """
    c = as_components(n, component)
    m = n.model

    # Get committable, modular, and non-extendable component indices
    com_i = c.committables.intersection(c.active_assets)
    mod_i = c.modulars
    fix_i = c.fixed

    if com_i.empty:
        return

    mod_fix_i = com_i.intersection(mod_i).intersection(fix_i)
    names = mod_fix_i.union(com_i.difference(mod_i))

    if names.empty:
        return

    nom_attr = c._operational_attrs["nom"]
    mod_attr = c._operational_attrs["nom_mod"]
    n_mod = c.da[nom_attr].sel(name=mod_fix_i) / c.da[mod_attr].sel(name=mod_fix_i)
    non_integer = (abs(n_mod - n_mod.round()) > 10**-6).to_series()
    non_integers_n_mod_i = non_integer[non_integer].index.unique("name")

    if not non_integers_n_mod_i.empty:
        msg = (
            f"For non-extendable but committable assets, if both {nom_attr} and {mod_attr} are declared, "
            f"{nom_attr} must be a multiple of {mod_attr}. Found assets in component {component} "
            f"that do not respect this criterion:\n\n\t{', '.join(non_integers_n_mod_i)}"
        )
        raise ValueError(msg)

    rhs = n_mod.reindex(name=names, fill_value=1)
    active = c.da.active.sel(snapshot=sns, name=names) if n._multi_invest else None

    status = m.variables[f"{component}-status"].sel(snapshot=sns, name=names)
    m.add_constraints(
        status, "<=", rhs, name=f"{component}-status-{attr}-fixed-upper", mask=active
    )

    start_up = m.variables[f"{component}-start_up"].sel(snapshot=sns, name=names)
    m.add_constraints(
        start_up,
        "<=",
        rhs,
        name=f"{component}-start_up-{attr}-fixed-upper",
        mask=active,
    )

    shut_down = m.variables[f"{component}-shut_down"].sel(snapshot=sns, name=names)
    m.add_constraints(
        shut_down,
        "<=",
        rhs,
        name=f"{component}-shut_down-{attr}-fixed-upper",
        mask=active,
    )


def define_committability_variables_constraints_with_variable_upper_limit(
    n: Network, sns: pd.Index, component: str, attr: str
) -> None:
    """Define upper limit constraints for committable unit status variables with variable limits.

    This function sets the upper limit of committable variables (status, start-up, shut-down)
    to the variable n_mod for all committable, extendable, and modular components.

    The constraint enforces that the number of committed units cannot exceed the total
    number of installed modules, which is itself a decision variable in the optimization.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component (e.g. "Generator", "Link")
    attr : str
        Name of the capacity attribute (e.g. "p_nom" for nominal power)

    Notes
    -----
    This function is part of the modular unit commitment formulation that allows
    committable and extendable components to have discrete capacity expansion.
    The number of committed units is constrained by the optimized number of modules.
    Start-up and shut-down of semi-continuous components are not limited by
    `n_mod`. For modular components, shut-down in the first snapshot is limited
    by `n_mod` plus the initially committed module, so that an asset which is
    initially up can shut down in the first snapshot even if it is not built.

    """
    c = as_components(n, component)
    m = n.model

    # Committable assets with a module count `n_mod` (modular or semi-continuous)
    com_i = c.committables.intersection(c.active_assets)
    inter_i = com_i.intersection(c._n_mod_assets)

    if inter_i.empty:
        return

    active = c.da.active.sel(snapshot=sns, name=inter_i) if n._multi_invest else None

    n_mod = m[f"{component}-n_mod"].loc[inter_i]

    status = m.variables[f"{component}-status"].sel(snapshot=sns, name=inter_i)
    lhs = ((1, status), (-1, n_mod))
    m.add_constraints(
        lhs, "<=", 0, name=f"{component}-status-{attr}-variable-upper", mask=active
    )

    mod_i = inter_i.intersection(c.modulars)
    if mod_i.empty:
        return

    n_mod = n_mod.loc[mod_i]
    if active is not None:
        active = active.sel(name=mod_i)

    start_up = m.variables[f"{component}-start_up"].sel(snapshot=sns, name=mod_i)
    lhs = ((1, start_up), (-1, n_mod))
    m.add_constraints(
        lhs, "<=", 0, name=f"{component}-start_up-{attr}-variable-upper", mask=active
    )

    shut_down = m.variables[f"{component}-shut_down"].sel(snapshot=sns, name=mod_i)
    status_before = _status_before(n, c, mod_i, sns, 1).squeeze("lag", drop=True)
    rhs = status_before * snapshot_array([1] + [0] * (len(sns) - 1), sns)
    lhs = ((1, shut_down), (-1, n_mod))
    m.add_constraints(
        lhs, "<=", rhs, name=f"{component}-shut_down-{attr}-variable-upper", mask=active
    )


def define_fixed_operation_constraints(
    n: Network, sns: pd.Index, component: str, attr: str
) -> None:
    """Define constraints for fixing operational variables to specified values.

    Sets constraints to fix dispatch variables of components to values specified
    in the corresponding '_set' attribute.

    Applies to Generator (p), Line (s), Transformer (s), Link (p), Store (e),
    StorageUnit (p_dispatch, p_store, state_of_charge).

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the network component (e.g. "Generator", "StorageUnit")
    attr : str
        Name of the dispatch attribute (e.g. "p" for active power)

    Notes
    -----
    This function is useful for modeling must-run generators, fixed imports/exports,
    or pre-committed dispatch decisions.

    The function only creates constraints for snapshots and components where
    the '{attr}_set' values are not NaN and the component is active.

    For StorageUnit components, if `p_set` is specified (via attr="p"), the
    constraint fixes the net power (p_dispatch - p_store) to the given values.
    Positive p_set means net discharge, negative means net charge.

    """
    c = as_components(n, component)
    attr_set = f"{attr}_set"

    # Those internal guards should be removed and for Lines/ Transformers which are passive, the method should not even be called (clean up needed everywhere)
    if attr_set not in c.dynamic.keys():
        return

    fix = c.da[attr_set].sel(snapshot=sns, name=c.active_assets)

    if fix.isnull().all():
        return

    active = c.da.active.sel(snapshot=sns, name=fix.coords["name"].values)
    mask = active & (~fix.isnull())
    fix = fix.fillna(0)

    scaling = c._scaling(c.active_assets)
    if component == "StorageUnit" and attr == "p":
        p_dispatch = n.model["StorageUnit-p_dispatch"]
        p_store = n.model["StorageUnit-p_store"]
        lhs = p_dispatch - p_store
        n.model.add_constraints(
            lhs, "=", fix, name="StorageUnit-p_set", mask=mask, scaling=scaling
        )
    else:
        var = n.model[f"{c.name}-{attr}"]
        n.model.add_constraints(
            var, "=", fix, name=f"{c.name}-" + attr_set, mask=mask, scaling=scaling
        )


def define_storage_unit_constraints(n: Network, sns: pd.Index) -> None:
    """Define energy balance constraints for storage units.

    Creates constraints ensuring energy conservation for storage units over time.
    For each storage unit and snapshot, the constraint enforces:

    soc(t) = standing_eff * soc(t-1) + eff_store * p_store(t)
                - (1/eff_dispatch) * p_dispatch(t)
                - spill(t) + inflow(t)

    where soc is the state of charge, p_store and p_dispatch are the
    charging and discharging power variables, and the efficiencies account
    for energy losses.

    Applies to StorageUnit (p_dispatch, p_store, state_of_charge, spill).

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints

    Notes
    -----
    The function handles different storage operating modes:
    - Cyclic storage (returning to initial state at the end of the period)
    - Non-cyclic storage (with specified initial state of charge)

    For multi-investment period models, the function supports both cycling
    within each period and carrying state of charge between periods.

    Three key flags control the behavior:

    - **C** (cyclic_state_of_charge): If True, globally cycle state of charge
      from the last snapshot back to the first snapshot across all periods.
    - **CP** (cyclic_state_of_charge_per_period): If True, cycle state of charge
      within each investment period (last snapshot of period wraps to first).
    - **IP** (state_of_charge_initial_per_period): If True, reset to initial
      state_of_charge_initial value at the start of each period.

    When CP=True and IP=True simultaneously, CP takes precedence (wrapping behavior).

    Standing losses are applied based on the elapsed hours between snapshots.

    """
    m = n.model
    component = "StorageUnit"
    dim = "snapshot"
    window = n.optimize._window.subset(sns)
    c = as_components(n, component)
    active = c.da.active.sel(snapshot=sns, name=c.active_assets)

    if c.static.empty:
        return

    eh = window.snapshot_weightings("stores")

    eff_stand = (1 - c.da.standing_loss.sel(snapshot=sns, name=c.active_assets)) ** eh
    eff_dispatch = c.da.efficiency_dispatch.sel(snapshot=sns, name=c.active_assets)
    eff_store = c.da.efficiency_store.sel(snapshot=sns, name=c.active_assets)

    soc = m[f"{component}-state_of_charge"]

    lhs = [
        (-1, soc),
        (-1 / eff_dispatch * eh, m[f"{component}-p_dispatch"]),
        (eff_store * eh, m[f"{component}-p_store"]),
    ]

    # We create a mask `include_previous_soc` which excludes the first snapshot
    # for non-cyclic assets
    noncyclic_b = ~c.da.cyclic_state_of_charge.sel(name=c.active_assets)
    include_previous_soc = (active.cumsum(dim) != 1).where(noncyclic_b, True)

    previous_soc = soc.where(active).ffill(dim).roll(snapshot=1).ffill(dim)

    # We add inflow and initial soc for noncyclic assets to rhs
    soc_init = c.da.state_of_charge_initial.sel(name=c.active_assets)
    rhs = -c.da.inflow.sel(snapshot=sns, name=c.active_assets) * eh

    if n._multi_invest:
        # If multi-horizon optimizing, we update the previous_soc and the rhs
        # for all assets which are cyclic/non-cyclic per period
        # An asset is treated as per-period if:
        # 1. It cycles per period (CP=cyclic_state_of_charge_per_period=True), OR
        # 2. It uses initial state per period (IP=state_of_charge_initial_per_period=True)
        per_period = c.da.cyclic_state_of_charge_per_period.sel(
            name=c.active_assets
        ) | c.da.state_of_charge_initial_per_period.sel(name=c.active_assets)

        # We calculate the previous soc per period while cycling within a period
        previous_soc_pp = window.roll_within_periods(soc)

        # We create a mask `include_previous_soc_pp` which determines when to include
        # previous state of charge from within the period:
        # - Always include previous for snapshots within a period (not a period start)
        # - At period boundaries (first snapshot):
        #   * If CP=True AND IP=False: cycle to last snapshot of period (wrap)
        #   * If IP=True: use initial value instead (no wrap, handled via rhs)
        #   * If CP=True AND IP=True: CP takes precedence, wrap (IP ignored)
        within_period = ~window.period_start_mask()
        include_previous_soc_pp = active & (
            within_period
            | c.da.cyclic_state_of_charge_per_period.sel(name=c.active_assets)
        )

        # Ensure that dimension order is consistent for stochastic networks
        if n.has_scenarios:
            expected_dims = list(include_previous_soc_pp.dims)
            if list(previous_soc_pp.dims) != expected_dims:
                previous_soc_pp = previous_soc_pp.transpose(*expected_dims)

        # update the previous_soc variables and right hand side. The per-period
        # inclusion is carried by the `include_previous_soc` coefficient (not by
        # masking `previous_soc_pp` to NaN, which v1 reads as an absent term and
        # would drop the period-start energy-balance row).
        previous_soc = previous_soc.where(~per_period, previous_soc_pp)
        include_previous_soc = include_previous_soc_pp.where(
            per_period, include_previous_soc
        )

    # Warn if cyclic overrides initial values (both global and per-period)
    has_initial = c.da.state_of_charge_initial.sel(name=c.active_assets) != 0
    global_conflict = (
        c.da.cyclic_state_of_charge.sel(name=c.active_assets) & has_initial
    )
    period_conflict = (
        (
            c.da.cyclic_state_of_charge_per_period.sel(name=c.active_assets)
            & c.da.state_of_charge_initial_per_period.sel(name=c.active_assets)
            & has_initial
        )
        if n._multi_invest
        else False
    )

    ignored = global_conflict | period_conflict
    if ignored.any():
        affected = _flagged_names(ignored)
        logger.warning(
            "StorageUnits %s: Cyclic state of charge constraint overrules initial storage level setting. "
            "User-defined state_of_charge_initial will be ignored.",
            affected,
        )

    # Warn if per-period cyclic overrides global cyclic
    if n._multi_invest:
        cp_overrides_c = c.da.cyclic_state_of_charge.sel(
            name=c.active_assets
        ) & c.da.cyclic_state_of_charge_per_period.sel(name=c.active_assets)
        if cp_overrides_c.any():
            affected = _flagged_names(cp_overrides_c)
            logger.warning(
                "StorageUnits %s: Per-period cyclic (cyclic_state_of_charge_per_period=True) "
                "overrides global cyclic (cyclic_state_of_charge=True). "
                "Storage will cycle within each investment period, not across the entire horizon.",
                affected,
            )

    lhs += [(eff_stand * include_previous_soc, previous_soc)]

    lhs = m.linexpr(*lhs)
    if f"{component}-spill" in m.variables:
        # Spill is masked for storage units without inflow; fill the resulting
        # absent slots with 0 so those energy-balance rows are not dropped.
        lhs = lhs - (eh * m[f"{component}-spill"]).fillna(0)

    rhs = rhs.where(include_previous_soc, rhs - soc_init)

    m.add_constraints(
        lhs,
        "=",
        rhs,
        name=f"{component}-energy_balance",
        mask=active,
        scaling=c._scaling(c.active_assets),
    )


def define_store_constraints(n: Network, sns: pd.Index) -> None:
    """Define energy balance constraints for stores.

    Creates constraints ensuring energy conservation for store components over time.
    For each store and snapshot, the constraint enforces:

    e(t) = eff_stand * e(t-1) - (1/eff_dispatch) * p(t) * elapsed_hours
                + (eff_store - 1/eff_dispatch) * p_store(t) * elapsed_hours
                + (inflow(t) - spill(t)) * elapsed_hours

    where
        e(t)        : energy level at time t
        eff_stand   : standing efficiency (1 - standing_loss)^elapsed_hours
        e(t-1)      : energy level at previous time step
        p(t)        : net dispatch (positive when discharging)
        p_store(t)  : charging power, so that p(t) + p_store(t) is the discharge
        elapsed_hours: duration of the time step

    Applies to Store (e, p, p_store, spill).

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints

    Notes
    -----
    The function handles different store operating modes:
    - Cyclic storage (returning to initial energy level at the end of the period)
    - Non-cyclic storage (with specified initial energy level)

    For multi-investment period models, the function supports both cycling
    within each period and carrying energy between periods.

    Three key flags control the behavior:

    - **C** (e_cyclic): If True, globally cycle energy level
      from the last snapshot back to the first snapshot across all periods.
    - **CP** (e_cyclic_per_period): If True, cycle energy level
      within each investment period (last snapshot of period wraps to first).
    - **IP** (e_initial_per_period): If True, reset to initial
      e_initial value at the start of each period.

    When CP=True and IP=True simultaneously, CP takes precedence (wrapping behavior).

    Standing losses are applied based on the elapsed hours between snapshots.

    """
    m = n.model
    component = "Store"
    dim = "snapshot"
    window = n.optimize._window.subset(sns)
    c = as_components(n, component)
    active = c.da.active.sel(snapshot=sns, name=c.active_assets)

    if c.static.empty:
        return

    eh = window.snapshot_weightings("stores")

    # standing efficiency
    eff_stand = (1 - c.da.standing_loss.sel(snapshot=sns, name=c.active_assets)) ** eh
    eff_dispatch = c.da.efficiency_dispatch.sel(snapshot=sns, name=c.active_assets)
    eff_store = c.da.efficiency_store.sel(snapshot=sns, name=c.active_assets)

    e = m[f"{component}-e"]

    # Define LHS expression
    lhs = [
        (-1, e),
        (-1 / eff_dispatch * eh, m[f"{component}-p"]),
        ((eff_store - 1 / eff_dispatch) * eh, m[f"{component}-p_store"]),
    ]

    # We create a mask `include_previous_e` which excludes the first snapshot
    # for non-cyclic assets
    noncyclic_b = ~c.da.e_cyclic.sel(name=c.active_assets)
    include_previous_e = (active.cumsum(dim) != 1).where(noncyclic_b, True)

    # Calculate previous energy state with proper handling of boundaries
    previous_e = e.where(active).ffill(dim).roll(snapshot=1).ffill(dim)

    # We add initial e for non-cyclic assets to rhs
    e_init = c.da.e_initial.sel(name=c.active_assets)
    rhs = DataArray(0)

    if n._multi_invest:
        # If multi-horizon optimization, we update previous_e and the rhs
        # for all assets which are cyclic/non-cyclic per period
        # An asset is treated as per-period if:
        # 1. It cycles per period (CP=e_cyclic_per_period=True), OR
        # 2. It uses initial energy per period (IP=e_initial_per_period=True)
        per_period = c.da.e_cyclic_per_period | c.da.e_initial_per_period
        per_period = per_period.sel(name=c.active_assets)

        # We calculate the previous e per period while cycling within a period
        previous_e_pp = window.roll_within_periods(e)

        # We create a mask `include_previous_e_pp` which determines when to include
        # previous energy from within the period:
        # - Always include previous for snapshots within a period (not a period start)
        # - At period boundaries (first snapshot):
        #   * If CP=True AND IP=False: cycle to last snapshot of period (wrap)
        #   * If IP=True: use initial value instead (no wrap, handled via rhs)
        #   * If CP=True AND IP=True: CP takes precedence, wrap (IP ignored)
        within_period = ~window.period_start_mask()
        include_previous_e_pp = active & (
            within_period | c.da.e_cyclic_per_period.sel(name=c.active_assets)
        )

        # Per-period inclusion is carried by the `include_previous_e` coefficient
        # (not by masking `previous_e_pp` to NaN, which v1 reads as an absent term
        # and would drop the period-start energy-balance row).
        previous_e = previous_e.where(~per_period, previous_e_pp)
        include_previous_e = include_previous_e_pp.where(per_period, include_previous_e)

    # Warn if cyclic overrides initial values (both global and per-period)
    has_initial = c.da.e_initial.sel(name=c.active_assets) != 0
    global_conflict = c.da.e_cyclic.sel(name=c.active_assets) & has_initial
    period_conflict = (
        (
            c.da.e_cyclic_per_period.sel(name=c.active_assets)
            & c.da.e_initial_per_period.sel(name=c.active_assets)
            & has_initial
        )
        if n._multi_invest
        else False
    )

    ignored = global_conflict | period_conflict
    if ignored.any():
        affected = _flagged_names(ignored)
        logger.warning(
            "Stores %s: Cyclic energy level constraint overrules initial value setting. "
            "User-defined e_initial will be ignored.",
            affected,
        )

    # Warn if per-period cyclic overrides global cyclic
    if n._multi_invest:
        cp_overrides_c = c.da.e_cyclic.sel(
            name=c.active_assets
        ) & c.da.e_cyclic_per_period.sel(name=c.active_assets)
        if cp_overrides_c.any():
            affected = _flagged_names(cp_overrides_c)
            logger.warning(
                "Stores %s: Per-period cyclic (e_cyclic_per_period=True) "
                "overrides global cyclic (e_cyclic=True). "
                "Storage will cycle within each investment period, not across the entire horizon.",
                affected,
            )

    # Add the previous energy term with standing efficiency factor
    lhs += [(eff_stand * include_previous_e, previous_e)]

    lhs = m.linexpr(*lhs)
    if f"{component}-spill" in m.variables:
        # Spill is masked for stores without inflow; fill the resulting
        # absent slots with 0 so those energy-balance rows are not dropped.
        lhs = lhs - (eh * m[f"{component}-spill"]).fillna(0)

    # For snapshots where we don't include previous_e, we need to account for initial values
    rhs = -c.da.inflow.sel(snapshot=sns, name=c.active_assets) * eh
    rhs = rhs.where(include_previous_e, rhs - e_init)

    m.add_constraints(
        lhs,
        "=",
        rhs,
        name=f"{component}-energy_balance",
        mask=active,
        scaling=c._scaling(c.active_assets),
    )


def define_store_cycle_constraints(n: Network, sns: pd.Index) -> None:
    """Define cycle limits for stores.

    For stores with a finite `cycles_max`, the constraint enforces:

    sum((p(t) + p_store(t)) * weighting(t)) ≤ cycles_max * e_nom

    where `p + p_store` is the discharge at the bus and the sum is taken over
    all snapshots of the optimisation. The formulation follows eq. (22) in
    Cardoso et al. [1]_.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints

    References
    ----------
    [1] G. Cardoso et al., "Battery aging in multi-energy microgrid design
        using mixed integer linear programming", Applied Energy, 2018,
        https://doi.org/10.1016/j.apenergy.2018.09.185

    """
    m = n.model
    c = as_components(n, "Store")

    names = c.static.index[c.static.cycles_max < inf].unique("name")
    names = names.intersection(c.active_assets)
    if names.empty:
        return

    cycles_max = c.da.cycles_max.sel(name=names)
    limited = cycles_max < inf
    cycles_max = cycles_max.where(limited, 0)
    discharge = m["Store-p"].sel(name=names) + m["Store-p_store"].sel(name=names)

    ext_i = c.extendables.unique("name").intersection(names)
    eh = n.optimize._window.subset(sns).snapshot_weightings("stores")
    lhs = (discharge * eh).sum("snapshot")
    rhs = cycles_max * c.da.e_nom.sel(name=names)
    if not ext_i.empty:
        capacity = m["Store-e_nom"].sel(name=ext_i)
        lhs = lhs - cycles_max.sel(name=ext_i) * capacity
        rhs = rhs.where(~rhs.coords["name"].isin(ext_i), 0)

    m.add_constraints(
        lhs,
        "<=",
        rhs,
        name="Store-cycles_max",
        mask=limited,
        scaling=c._scaling(names),
    )


def define_tangent_loss_constraints(
    n: Network,
    sns: pd.Index,
    component: str,
    segments: int,
) -> None:
    """Approximate transmission losses using piecewise linear tangents.

    Applies to Line and Transformer (passive branch components when transmission_losses
    are used).

    The tangent-based approximation underestimates losses. See equations
    (39)-(46) in [1] for details.

    Called via ``n.optimize(transmission_losses={"mode": "tangents", "segments": N})``.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and branch data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the passive branch component (e.g. "Line", "Transformer")
    segments : int
        Number of tangent segments to use in the piecewise linearization
        of the quadratic loss function. Higher values increase accuracy
        but also computational complexity.

    References
    ----------
    [1] F. Neumann, T. Brown, "Transmission losses in power system
        optimization models: A comparison of heuristic and exact solution
        methods," Applied Energy, 2022,
        https://doi.org/10.1016/j.apenergy.2022.118859

    """
    if not isinstance(segments, int) or segments < 1:
        msg = f"'segments' must be a positive integer, got {segments!r}"
        raise ValueError(msg)

    c = n.components[component]

    if c.static.empty or component not in n.passive_branch_components:
        return

    active_i = c.active_assets
    active = c.da.active.sel(snapshot=sns, name=active_i)

    s_max_pu = c.da.s_max_pu.sel(snapshot=sns, name=active_i)

    # Define nominal capacity (depends on extendability of lines)
    is_extendable = c.da.s_nom_extendable
    s_nom_max = c.da.s_nom_max.where(is_extendable, c.da.s_nom).sel(name=active_i)

    if not isfinite(s_nom_max).all():
        msg = (
            f"Loss approximation requires finite 's_nom_max' for extendable "
            f"branches:\n {s_nom_max.sel(name=~isfinite(s_nom_max))}"
        )
        raise ValueError(msg)

    r_pu_eff = c.da.r_pu_eff.sel(name=active_i)

    # Calculate upper bound on losses
    upper_limit = r_pu_eff * (s_max_pu * s_nom_max) ** 2

    # Get variables
    loss = n.model[f"{c.name}-loss"]
    flow = n.model[f"{c.name}-s"]

    # Add upper limit constraint
    scaling = c._scaling(c.active_assets)
    n.model.add_constraints(
        loss <= upper_limit,
        name=f"{c.name}-loss_upper",
        mask=active,
        scaling=scaling,
    )

    # Add linearization constraints for each tangent segment
    for k in range(1, segments + 1):
        # Calculate linearization parameters for segment k
        p_k = k / segments * s_max_pu * s_nom_max
        loss_k = r_pu_eff * p_k**2
        slope_k = 2 * r_pu_eff * p_k
        offset_k = loss_k - slope_k * p_k

        # Add constraints for both positive and negative flow
        for sign in [-1, 1]:
            lhs = n.model.linexpr((1, loss), (sign * slope_k, flow))
            n.model.add_constraints(
                lhs >= offset_k,
                name=f"{c.name}-loss_tangents-{k}-{sign}",
                mask=active,
                scaling=scaling,
            )


def define_secant_loss_constraints(
    n: Network,
    sns: pd.Index,
    component: str,
    atol: float = 1,
    rtol: float = 0.1,
    max_segments: int = 20,
) -> None:
    """Approximate transmission losses using piecewise linear secants.

    Applies to Line and Transformer (passive branch components when transmission_losses
    are used).

    Creates secant constraints to the quadratic loss curve ``L(p) = r * p^2``
    for passive branches. The secant-based approximation overestimates losses
    and is independent of ``s_nom_max``. The number of segments is determined
    automatically from the error tolerances. See [1] for details.

    Called via ``n.optimize(transmission_losses=True)`` or
    ``n.optimize(transmission_losses={"mode": "secants", ...})``.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and branch data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str
        Name of the passive branch component (e.g. "Line", "Transformer")
    atol : float, default 1
        Absolute error tolerance between the quadratic loss curve and its
        piecewise linear approximation; controls segment density for small
        flows
    rtol : float, default 0.1
        Relative error tolerance; controls segment density for large flows
        where ``atol`` alone would produce too many segments
    max_segments : int, default 20
        Safety cap on the number of segments per direction. The total number
        of constraints may be at most ``2 * max_segments`` per branch.

    References
    ----------
    [1] https://github.com/PyPSA/PyPSA/pull/1495

    """
    if atol <= 0:
        msg = f"'atol' must be positive, got {atol}"
        raise ValueError(msg)
    if rtol < 0:
        msg = f"'rtol' must be non-negative, got {rtol}"
        raise ValueError(msg)
    if max_segments < 1:
        msg = f"'max_segments' must be >= 1, got {max_segments}"
        raise ValueError(msg)

    c = n.components[component]

    if c.static.empty or component not in n.passive_branch_components:
        return

    active_i = c.active_assets
    active = c.da.active.sel(snapshot=sns, name=active_i)

    s_max_pu = c.da.s_max_pu.sel(snapshot=sns, name=active_i)

    # Define nominal capacity (depends on extendability of lines)
    is_extendable = c.da.s_nom_extendable
    s_nom_max = c.da.s_nom_max.where(is_extendable, c.da.s_nom).sel(name=active_i)

    if not isfinite(s_nom_max).all():
        msg = (
            f"Loss approximation requires finite 's_nom_max' for extendable "
            f"branches:\n {s_nom_max.sel(name=~isfinite(s_nom_max))}"
        )
        raise ValueError(msg)

    r_pu_eff = c.da.r_pu_eff.sel(name=active_i)

    # Get variables
    loss = n.model[f"{c.name}-loss"]
    flow = n.model[f"{c.name}-s"]
    scaling = c._scaling(c.active_assets)

    lossy = r_pu_eff > 0  # only for lines with losses
    target = (s_nom_max * s_max_pu).where(lossy, 0)

    # Step-by-step construct the breakpoints for the piecewise linear approximation
    # The first breakpoint p_0 is always at zero
    # The first step is always determined by atol, since the rtol step would be zero at p=0
    p_1 = where(lossy, 2 * sqrt(atol / r_pu_eff), 0)

    # Instead of building the full list of breakpoints, we just build the factors relative to p_1
    # This will allow for some algebraic simplifications later on
    breakpoint_factors_list: list[float] = [0.0, 1.0]  # factors for p_0 and p_1

    target_factors = where(
        lossy, target.max("snapshot") / p_1, 0
    )  # amounts to scaling p_1 to s_nom_max * s_max_pu

    while (breakpoint_factors_list[-1] < target_factors).any():
        k = len(breakpoint_factors_list)
        stepfactor_atol = k / (k - 1)
        stepfactor_rtol = 1 + 2 * (rtol + sqrt(rtol + rtol**2))
        stepfactor_k = maximum(stepfactor_atol, stepfactor_rtol)
        breakpoint_factors_list.append(breakpoint_factors_list[-1] * stepfactor_k)
        if k >= max_segments:
            msg = f"Secant loop hit max_segments; check atol/rtol or line parameters; current inputs would result in {2 * max_segments} additional constraints per line"
            raise RuntimeError(msg)

    # make a separate array of factors for every line
    factors_1d = DataArray(breakpoint_factors_list, dims=["secant"])
    breakpoint_factors = DataArray(
        tile(factors_1d.values[:, None], (1, p_1.sizes["name"])),
        dims=["secant", "name"],
        coords={"secant": factors_1d["secant"], "name": p_1["name"]},
    )
    # zero out factors for branches without losses
    breakpoint_factors = breakpoint_factors.where(lossy, 0)

    # Call the intersection points of a secant with the loss curve a and b, then we have:
    a_factors = breakpoint_factors.isel(secant=slice(None, -1))  # k segments: 0..K-1
    b_factors = breakpoint_factors.isel(secant=slice(1, None))  # k segments: 1..K
    b_factors["secant"] = b_factors["secant"] - 1  # align indices

    # The simplest form of the slope would be:
    # slope = r_pu_eff * (a + b)
    # with a=x_i, b=x_{i+1} we have:
    # x_i = breakpoint_factors[i] * x_1
    # ... = breakpoint_factors[i] * 2 * sqrt(atol / r_pu_eff)
    # Therefore:
    # slope = r_pu_eff * 2 * sqrt(atol / r_pu_eff) * (a_factors + b_factors) = ...
    slope = 2 * sqrt(atol * r_pu_eff) * (a_factors + b_factors)
    # offset = -r_pu_eff * a * b = ...
    offset = -4 * atol * (a_factors * b_factors)

    # Upper bound on losses: the secant approximation at full load, which
    # exceeds r_pu_eff * target**2 unless target is a breakpoint
    upper_limit = (slope * target + offset).max("secant")
    n.model.add_constraints(
        loss <= upper_limit,
        name=f"{c.name}-loss_upper",
        mask=active,
        scaling=scaling,
    )

    # Add constraints for both positive and negative flow
    for sign, s in [(-1, "neg"), (1, "pos")]:
        lhs = n.model.linexpr((1, loss), (sign * slope, flow))
        n.model.add_constraints(
            lhs >= offset,
            name=f"{c.name}-loss_secants-{s}",
            mask=active,
            scaling=scaling,
        )


def define_total_supply_constraints(
    n: Network, sns: pd.Index, component: str = "Generator"
) -> None:
    """Define volume limit constraints of a component.

    Creates constraints limiting the energy of each asset over the specified
    snapshots. The energy is the weighted sum of the power variable `p` of the
    component. Limits at their default are not constrained. For `e_sum_min`
    and `e_sum_max` the constraints enforce:

    sum(p(t) * weighting(t)) ≥ e_sum_min

    sum(p(t) * weighting(t)) ≤ e_sum_max

    where the sum is taken over all snapshots, and the generator weighting
    accounts for the duration of each snapshot. With multiple investment
    periods, the limits apply to the total over all periods and the weighting
    is multiplied by the period weighting `years`, as for `operational_limit`
    global constraints. For Link, p is the withdrawal at `bus0`.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the model and component data
    sns : pd.Index
        Set of snapshots for which to define the constraints
    component : str, default "Generator"
        Name of the network component to apply the constraints to

    Notes
    -----
    These constraints are useful for modeling:
    - Minimum energy production requirements (e.g., contracted energy delivery)
    - Maximum energy production limits (e.g., fuel availability, water reservoir limits)
    - Must-run generators with flexibility in when to produce

    """
    m = n.model
    window = n.optimize._window.subset(sns)
    sns_ = window.model_index
    c = as_components(n, component)

    if c.static.empty:
        return

    eh = window.snapshot_weightings(ENERGY_WEIGHTING)
    if n._multi_invest:
        eh = apply_period_weighting(eh, n.investment_period_weightings.years)
    for attr, sign, default in ENERGY_LIMITS:
        bounded = c.static[attr] != default
        names = bounded[bounded].index.unique("name")
        if names.empty:
            continue
        rhs = c.da[attr].sel(name=names)
        p = m[f"{c.name}-p"].sel(name=names, snapshot=sns_)
        energy = (p * eh).sum(dim="snapshot")
        mask = rhs != default
        m.add_constraints(
            energy,
            sign,
            rhs,
            name=f"{c.name}-{attr}",
            mask=mask,
            scaling=c._scaling(names),
        )
