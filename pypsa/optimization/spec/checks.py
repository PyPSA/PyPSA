# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Warnings and errors PyPSA raises on a network before its model is built."""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING

import numpy as np

from pypsa.components.common import invariant
from pypsa.descriptors import nominal_attrs
from pypsa.optimization.piecewise import get_piecewise_names
from pypsa.optimization.spec.render import select_formulated

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd
    import xarray as xr

    from pypsa import Network
    from pypsa.components import Components
    from pypsa.optimization.piecewise import PiecewiseOptions

logger = logging.getLogger(__name__)

OPERATIONAL_COSTS = (
    "marginal_cost",
    "marginal_cost_quadratic",
    "marginal_cost_dispatch",
    "marginal_cost_store",
    "marginal_cost_storage",
    "spill_cost",
    "ramp_up_cost",
    "ramp_down_cost",
)
COMMITMENT_COSTS = ("stand_by_cost", "start_up_cost", "shut_down_cost")
#: What overrules an initial storage level, by component with `_level_attrs`.
OVERRULED = {
    "StorageUnit": "Cyclic state of charge constraint overrules initial storage level setting",
    "Store": "Cyclic energy level constraint overrules initial value setting",
}


def _flagged(mask: xr.DataArray) -> list[str]:
    """Names of the assets for which `mask` holds in any scenario."""
    flagged = mask.any([d for d in mask.dims if d != "name"])
    return flagged.indexes["name"][flagged.values].tolist()


def _any_nonzero(da: xr.DataArray, names: pd.Index, sns: pd.Index) -> bool:
    """Whether `da` is non-zero for any of `names` in any of `sns`."""
    da = da.sel(name=names)
    if "snapshot" in da.dims:
        da = da.sel(snapshot=sns)
    return bool(da.size) and bool((da != 0).any())


def _check_invariants(n: Network) -> None:
    """Raise if data PyPSA reads as one value per asset differs across scenarios."""
    invariant(n.components.lines.static.carrier)
    for c in n.components:
        for col in ("p_nom_set", "s_nom_set", "e_nom_set"):
            if col in c.static:
                invariant(c.static[col])
    for c in n.components[["Link", "Process"]]:
        for port in c._output_ports:
            suffix = c._port_suffix(port)
            for col in (f"delay{suffix}", f"cyclic_delay{suffix}"):
                if col in c.static:
                    invariant(c.static[col])


def _check_deprecations(n: Network) -> None:
    """Warn on `v_ang_min`."""
    for c in n.components[["Line", "Transformer"]]:
        if np.isfinite(c.static["v_ang_min"]).any():
            warnings.warn(
                f"The `v_ang_min` attribute of {c.name} is deprecated and "
                "ignored. `v_ang_max` applies symmetrically as an absolute "
                "voltage angle difference limit.",
                DeprecationWarning,
                stacklevel=4,
            )


def _check_bus_capacity_columns(n: Network) -> None:
    """Refuse the removed `nom_min_*` and `nom_max_*` columns of buses, which would be ignored."""
    buses = n.c.buses.static
    columns = buses.columns[buses.columns.str.match(r"nom_(min|max)_")]
    limited = columns[buses[columns].notnull().any()]
    if not limited.empty:
        msg = (
            f"Capacity limits in the bus columns {list(limited)} were removed in "
            "PyPSA 2.0. Use a global constraint of type "
            "'tech_capacity_expansion_limit' with `bus` and `carrier_attribute`."
        )
        raise ValueError(msg)


def _check_modules(n: Network) -> None:
    """Raise if a fixed, modular committable's capacity is no multiple of its module."""
    for c in select_formulated(n, "commitment"):
        names = (
            c.committables.intersection(c.active_assets)
            .intersection(c.modulars)
            .intersection(c.fixed)
        )
        if names.empty:
            continue
        nom_attr = c._operational_attrs["nom"]
        mod_attr = c._operational_attrs["nom_mod"]
        n_mod = c.da[nom_attr].sel(name=names) / c.da[mod_attr].sel(name=names)
        bad = _flagged(abs(n_mod - n_mod.round()) > 10**-6)
        if bad:
            msg = (
                f"For non-extendable but committable assets, if both {nom_attr} and {mod_attr} are declared, "
                f"{nom_attr} must be a multiple of {mod_attr}. Found assets in component {c.name} "
                f"that do not respect this criterion:\n\n\t{', '.join(bad)}"
            )
            raise ValueError(msg)


def _relaxed(
    c: Components, network_index: pd.Index, linearized_unit_commitment: bool
) -> pd.Index:
    """Return the committable units of `c` active in the build whose commitment is relaxed, all of them under `linearized_unit_commitment`."""
    active = c.get_activity_mask(network_index).any().groupby(level="name").any()
    names = c.committables.intersection(active.index[active])
    if linearized_unit_commitment or names.empty:
        return names
    relaxed = invariant(c.static["committable_linearized"])
    return names[relaxed[names].eq(True)]


def _check_relaxed(
    n: Network, network_index: pd.Index, linearized_unit_commitment: bool
) -> None:
    """Raise if a unit with relaxed commitment is modular, and warn if its relaxation cannot be tightened."""
    for c in select_formulated(n, "commitment"):
        names = _relaxed(c, network_index, linearized_unit_commitment)
        modular = names.intersection(c.modulars)
        if not modular.empty:
            integer = (
                "Drop the argument `linearized_unit_commitment`"
                if linearized_unit_commitment
                else "Set `committable_linearized=False` for them"
            )
            msg = (
                f"The unit commitment of modular components cannot be relaxed: "
                f"{c.name} {', '.join(modular)}. Their status counts the committed "
                f"modules, which has no continuous relaxation. "
                f"{integer} or remove the modular sizing (set "
                f"`build_mode='continuous'` and `{c._operational_attrs['nom_mod']}=0`). "
                f"See https://go.pypsa.org/modular-committable"
            )
            raise ValueError(msg)
        if names.empty:
            continue
        start_up = c.da.start_up_cost.sel(name=names)
        shut_down = c.da.shut_down_cost.sel(name=names)
        if not (start_up == shut_down).all():
            logger.warning(
                "The linear relaxation of the unit commitment cannot be "
                "tightened for all units of %s since the start up costs "
                "are not equal to the shut down costs in all snapshots. "
                "Proceed with the linear relaxation without the tightening by "
                "additional constraints for these. This might result in a longer "
                "solving time.",
                c.name,
            )


def _check_cyclic(n: Network, multi_invest: bool) -> None:
    """Warn where a cyclic storage level overrules an initial one or a global cycle."""
    for c in n.components:
        if not c._level_attrs or c.static.empty:
            continue
        initial, cyclic = c._level_attrs
        active = c.active_assets
        has_initial = c.da[initial].sel(name=active) != 0
        is_cyclic = c.da[cyclic].sel(name=active)
        per_period = c.da[f"{cyclic}_per_period"].sel(name=active)
        initial_per_period = c.da[f"{initial}_per_period"].sel(name=active)
        ignored = is_cyclic & has_initial
        if multi_invest:
            ignored = ignored | (per_period & initial_per_period & has_initial)
        if ignored.any():
            logger.warning(
                "%ss %s: %s. User-defined %s will be ignored.",
                c.name,
                _flagged(ignored),
                OVERRULED[c.name],
                initial,
            )
        overridden = is_cyclic & per_period
        if multi_invest and overridden.any():
            logger.warning(
                "%ss %s: Per-period cyclic (%s_per_period=True) overrides global cyclic (%s=True). "
                "Storage will cycle within each investment period, not across the entire horizon.",
                c.name,
                _flagged(overridden),
                cyclic,
                cyclic,
            )


def _check_energy_limits(n: Network) -> None:
    """Raise if an energy floor is infinity or an energy cap minus infinity."""
    for c in n.components[list(nominal_attrs)]:
        if "e_sum_min" not in c.static:
            continue
        for attr, wrong in (("e_sum_min", np.inf), ("e_sum_max", -np.inf)):
            if (c.static[attr] == wrong).any():
                msg = f"Constraint {c.name}-{attr} contains incorrect infinite values."
                raise ValueError(msg)


def _check_piecewise(n: Network, options: Sequence[PiecewiseOptions]) -> None:
    """Raise if an `lp` piecewise option asks for an equality or meets a committable curve."""
    for option in options:
        c = n.components[option.component]
        if option.method != "lp" or not c.has_piecewise(option.attribute):
            continue
        if option.sign == "==":
            msg = "method='lp' requires exactly one tuple with sign='<=' or '>='."
            raise ValueError(msg)
        gated = get_piecewise_names(c, option.attribute, c.committables)
        if option.attribute != "capital_cost" and not gated.empty:
            msg = (
                f"method='lp' is not applicable to the committable {list(gated)}: "
                "a status gate is not supported by LP. Use method='incremental'."
            )
            raise ValueError(msg)


def _has_costs(n: Network, network_index: pd.Index) -> bool:
    """Whether any active asset carries a cost the objective prices."""
    for c in n.components[list(nominal_attrs)]:
        active = c.active_assets
        for attr in OPERATIONAL_COSTS:
            if attr in c.static and (
                c.has_piecewise(attr) or _any_nonzero(c.da[attr], active, network_index)
            ):
                return True
        if "commitment" in c._traits:
            committables = c.committables.intersection(active)
            costs = (c.da[a] for a in COMMITMENT_COSTS)
            if any(_any_nonzero(da, committables, network_index) for da in costs):
                return True
        extendables = c.extendables.intersection(active)
        if c.has_piecewise("capital_cost"):
            curved = c.piecewise["capital_cost"].columns.unique("name")
            if not extendables.intersection(curved).empty:
                return True
        if _any_nonzero(c.periodized_cost, extendables, network_index):
            return True
    return False


def _check_objective(n: Network, network_index: pd.Index) -> None:
    """Raise if no asset carries a cost."""
    if not _has_costs(n, network_index):
        msg = (
            "Objective function could not be created. "
            "Please make sure the components have assigned costs."
        )
        raise ValueError(msg)


def check(
    n: Network,
    network_index: pd.Index,
    *,
    multi_invest: bool = False,
    linearized_unit_commitment: bool = False,
    piecewise_options: Sequence[PiecewiseOptions] = (),
) -> None:
    """Warn and raise on the network's data, before the build."""
    _check_invariants(n)
    _check_deprecations(n)
    _check_bus_capacity_columns(n)
    _check_modules(n)
    _check_relaxed(n, network_index, linearized_unit_commitment)
    _check_cyclic(n, multi_invest)
    _check_energy_limits(n)
    _check_piecewise(n, piecewise_options)
    _check_objective(n, network_index)
