# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Consistency check functions for PyPSA networks.

Mainly used in the `Network.consistency_check()` method.
"""

from __future__ import annotations

import logging
import re
import warnings
from typing import TYPE_CHECKING, Any, NamedTuple

import networkx as nx
import numpy as np
import pandas as pd
from deprecation import deprecated

from pypsa._options import options
from pypsa._pointers import find_pointers
from pypsa.components.groups import BUILT_IN_GROUPS, _check_keys, _check_name
from pypsa.constants import RE_INVARIANT_ATTRS
from pypsa.descriptors import nominal_attrs
from pypsa.guards import _assert_data_integrity
from pypsa.network.abstract import _NetworkABC

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pypsa import Network
    from pypsa._pointers import Pointer
    from pypsa.components import Components
    from pypsa.components.table import Table
    from pypsa.type_utils import NetworkType


logger = logging.getLogger(__name__)

OPTIMIZE_STRICT_CHECKS = ["unknown_buses", "maintenance", "phase_shift_bounds"]


class ConsistencyError(ValueError):
    """Error raised when a consistency check fails."""


def _bus_pointers(component: Components) -> dict[str, Pointer]:
    """Get the bus pointers of a component; none for derived tables, which can hold stale bus names."""
    if component.category == "derived":
        return {}
    return find_pointers(component.name, component.static, "Bus")


def _group_pointers(n: NetworkType, table: Table) -> dict[str, Pointer]:
    """Get the pointers of a table to groups; on components only those to user groups, since bus and carrier checks cover the others."""
    users = n.groups._user_names
    targets = {*users, *BUILT_IN_GROUPS} if table.name in users else set(users)
    pointers = find_pointers(table.name, table.static.columns, groups=users)
    return {attr: p for attr, p in pointers.items() if p.target in targets}


def _log_or_raise(strict: bool, message: str, *args: Any) -> None:
    formatted_message = message % args if args else message
    if strict:
        raise ConsistencyError(formatted_message)
    logger.warning(message, *args)


def check_for_unknown_buses(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check if buses are attached to component but are not defined in the network.

    Activate strict mode in general consistency check by passing `['unknown_buses']` to
    the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][], [pypsa.Network.sanitize][]

    """
    names = n.c.buses.names
    for attr, pointer in _bus_pointers(component).items():
        ports = component.static[attr].astype(str)
        missing = pd.Series(names.get_indexer(ports) < 0, index=ports.index)
        if pointer.optional:
            missing &= component.static[attr] != ""
        if missing.any():
            _log_or_raise(
                strict,
                "The following %s have buses which are not defined. Add them using "
                "n.add() or run n.sanitize() to add them automatically. Components "
                "with undefined buses:\n%s",
                component.list_name,
                component.static.index[missing],
            )


def check_for_disconnected_buses(n: NetworkType, strict: bool = False) -> None:
    """Check if network has buses that are not connected to any component.

    Activate strict mode in general consistency check by passing `['disconnected_buses']`
    the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    connected_buses = set()
    for component in n.components:
        for attr in _bus_pointers(component):
            connected_buses.update(component.static[attr])

    disconnected_buses = set(n.c.buses.names) - connected_buses
    if disconnected_buses:
        _log_or_raise(
            strict,
            "The following buses have no attached components, which can break the lopf: %s",
            disconnected_buses,
        )


def check_for_unknown_carriers(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check if carriers are attached to component but are not defined in the network.

    Activate strict mode in general consistency check by passing `['unknown_carriers']`
    the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][], [pypsa.Network.sanitize][]


    """
    for attr in find_pointers(component.name, component.static, "Carrier"):
        values = component.static[attr]
        missing = ~values.isin(n.c.carriers.names) & values.notna() & (values != "")
        if missing.any():
            _log_or_raise(
                strict,
                "The following %s have carriers which are not defined. Run n.sanitize()"
                " to add them. Components with undefined carriers:\n%s",
                component.list_name,
                component.static.index[missing],
            )


def check_for_zero_impedances(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check if component has zero impedances. Only checks passive branch components.

    Activate strict mode in general consistency check by passing `['zero_impedances']`
    the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.


    See Also
    --------
    [pypsa.Network.consistency_check][]


    """
    if component.name in n.passive_branch_components:
        for attr in ["x", "r"]:
            bad = component.static[attr] == 0
            if bad.any():
                _log_or_raise(
                    strict,
                    "The following %s have zero %s, which could break the linear load flow:\n%s",
                    component.list_name,
                    attr,
                    component.static.index[bad],
                )


def check_for_zero_s_nom(component: Components, strict: bool = False) -> None:
    """Check if component has zero s_nom. Only checks transformers.

    Activate strict mode in general consistency check by passing `['zero_s_nom']` to
    the `strict` argument.

    Parameters
    ----------
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if component.name in {"Transformer"}:
        bad = component.static["s_nom"] == 0
        if bad.any():
            _log_or_raise(
                strict,
                "The following %s have zero s_nom, which is used to define the "
                "impedance and will thus break the load flow:\n%s",
                component.list_name,
                component.static.index[bad],
            )


def check_phase_shift_bounds(component: Components, strict: bool = False) -> None:
    """Check phase shift bounds for transformers with an optimisable phase shift.

    A transformer phase shift is optimised when `phase_shift_min < phase_shift_max`;
    in that case both bounds must be finite for the per-snapshot tap angle to be a
    well-posed decision variable. `phase_shift_min > phase_shift_max` is flagged as
    a likely mistake (the shift is held fixed at `phase_shift`).

    Activate strict mode in general consistency check by passing
    `['phase_shift_bounds']` to the `strict` argument.

    Parameters
    ----------
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if "phase_shift_min" not in component.static.columns:
        return
    ps_min = component.static["phase_shift_min"]
    ps_max = component.static["phase_shift_max"]

    inverted = component.static.index[ps_min > ps_max]
    if not inverted.empty:
        _log_or_raise(
            strict,
            "The following %s have phase_shift_min greater than phase_shift_max; "
            "the phase shift is held fixed at phase_shift, which is likely "
            "unintended (set phase_shift_min < phase_shift_max to optimise it):\n%s",
            component.list_name,
            inverted,
        )

    var = component.static.index[ps_min < ps_max]
    non_finite = var[~np.isfinite(ps_min[var]) | ~np.isfinite(ps_max[var])]
    if not non_finite.empty:
        _log_or_raise(
            strict,
            "The following %s have an optimisable phase shift "
            "(phase_shift_min < phase_shift_max) but a non-finite bound, which "
            "leaves the optimised tap angle unbounded:\n%s",
            component.list_name,
            non_finite,
        )


def check_time_series(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check if time series of component are aligned with network snapshots.

    Activate strict mode in general consistency check by passing `['time_series']` to
    the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]


    """
    for attr in component.defaults.index[
        component.defaults.varying & component.defaults.static
    ]:
        attr_df = component.dynamic[attr]

        diff = attr_df.columns.difference(component.static.index)
        if len(diff):
            _log_or_raise(
                strict,
                "The following %s have time series defined for attribute %s in n.%s_t, "
                "but are not defined in n.%s:\n%s",
                component.list_name,
                attr,
                component.list_name,
                component.list_name,
                diff,
            )

        if not n.snapshots.equals(attr_df.index):
            _log_or_raise(
                strict,
                "The index of the time-dependent Dataframe for attribute %s of n.%s_t "
                "is not aligned with network snapshots",
                attr,
                component.list_name,
            )


def check_static_power_attributes(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check static attrs p_now, s_nom, e_nom in any component.

    Activate strict mode in general consistency check by passing `['static_power_attrs']`
    the `strict` argument.

    A numerical tolerance from `params.consistency.numerical_tolerance` is applied
    when comparing minimum and maximum expansion limits.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]


    """
    static_attrs = ["p_nom", "s_nom", "e_nom"]
    if component.name in n.all_components - {"TransformerType"}:
        static_attr = component.defaults.query("static").index.intersection(
            static_attrs
        )
        if len(static_attr):
            attr = static_attr[0]
            tol = options.params.consistency.numerical_tolerance
            bad = (
                component.static[attr + "_max"] < component.static[attr + "_min"] - tol
            )
            if bad.any():
                _log_or_raise(
                    strict,
                    "The following %s have smaller maximum than minimum expansion "
                    "limit which can lead to infeasibility:\n%s",
                    component.list_name,
                    component.static.index[bad],
                )

            attr = static_attr[0]
            for col in [attr + "_min", attr + "_max"]:
                if (
                    component.static[col][component.static[attr + "_extendable"]]
                    .isna()
                    .any()
                ):
                    _log_or_raise(
                        strict,
                        "Encountered nan's in column %s of component '%s'.",
                        col,
                        component.name,
                    )


def check_time_series_power_attributes(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check `p_max_pu` and `e_max_pu` nan and infinite values in time series.

    Activate strict mode in general consistency check by passing `['time_series_power_attrs']`
    the `strict` argument.

    A numerical tolerance from `params.consistency.numerical_tolerance` is applied
    when comparing minimum and maximum operational limits.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    varying_attrs = ["p_max_pu", "e_max_pu"]
    if component.name in n.all_components - {"TransformerType"}:
        varying_attr = component.defaults.query("varying").index.intersection(
            varying_attrs
        )

        if len(varying_attr):
            attr = varying_attr[0][0]
            max_pu = n.get_switchable_as_dense(component.name, attr + "_max_pu")
            min_pu = n.get_switchable_as_dense(component.name, attr + "_min_pu")

            # check for NaN values:
            if max_pu.isna().to_numpy().any():
                for col in max_pu.columns[max_pu.isna().any()]:
                    _log_or_raise(
                        strict,
                        "The attribute %s_max_pu of element %s of %s has NaN "
                        "values for the following snapshots:\n%s",
                        attr,
                        col,
                        component.list_name,
                        max_pu.index[max_pu[col].isna()],
                    )
            if min_pu.isna().to_numpy().any():
                for col in min_pu.columns[min_pu.isna().any()]:
                    _log_or_raise(
                        strict,
                        "The attribute %s_min_pu of element %s of %s has NaN "
                        "values for the following snapshots:\n%s",
                        attr,
                        col,
                        component.list_name,
                        min_pu.index[min_pu[col].isna()],
                    )

            # check for infinite values
            if np.isinf(max_pu).to_numpy().any():
                for col in max_pu.columns[np.isinf(max_pu).any()]:
                    _log_or_raise(
                        strict,
                        "The attribute %s_max_pu of element %s of %s has infinite"
                        " values for the following snapshots:\n%s",
                        attr,
                        col,
                        component.list_name,
                        max_pu.index[np.isinf(max_pu[col])],
                    )
            if np.isinf(min_pu).to_numpy().any():
                for col in min_pu.columns[np.isinf(min_pu).any()]:
                    _log_or_raise(
                        strict,
                        "The attribute %s_min_pu of element %s of %s has infinite"
                        " values for the following snapshots:\n%s",
                        attr,
                        col,
                        component.list_name,
                        min_pu.index[np.isinf(min_pu[col])],
                    )

            tol = options.params.consistency.numerical_tolerance
            diff = max_pu.to_numpy() - min_pu.reindex_like(max_pu).to_numpy()
            violated = diff < -tol
            for j in np.flatnonzero(violated.any(axis=0)):
                _log_or_raise(
                    strict,
                    "The element %s of %s has a smaller maximum than minimum operational"
                    " limit which can lead to infeasibility for the following snapshots:\n%s",
                    max_pu.columns[j],
                    component.list_name,
                    max_pu.index[violated[:, j]],
                )


def check_dispatch_delays(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check that delay attributes are valid for Link and Process components.

    Validates that delay values are non-negative and do not exceed the number
    of snapshots in the optimization horizon.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if component.name not in ("Link", "Process") or component.static.empty:
        return

    if isinstance(n.snapshots, pd.MultiIndex):
        total_horizon = min(
            float(n.snapshot_weightings.generators.loc[p].sum())
            for p in n.snapshots.unique(level=0)
        )
    else:
        total_horizon = float(n.snapshot_weightings.generators.sum())
    delay_pattern = re.compile(r"^delay\d*$")
    delay_cols = [col for col in component.static.columns if delay_pattern.match(col)]
    for col in delay_cols:
        values = component.static[col]
        negative = values[values < 0]
        if not negative.empty:
            _log_or_raise(
                strict,
                "Negative delay values in column '%s' of %s for assets:\n\n\t%s",
                col,
                component.name,
                ", ".join(negative.index.astype(str)),
            )
        too_large = values[values >= total_horizon]
        if not too_large.empty:
            _log_or_raise(
                strict,
                "Delay values in column '%s' of %s equal or exceed the total"
                " snapshot horizon (%.1f) for assets:\n\n\t%s",
                col,
                component.name,
                total_horizon,
                ", ".join(too_large.index.astype(str)),
            )


@deprecated(
    deprecated_in="1.2.0",
    removed_in="2.0.0",
    details="Use `check_dispatch_delays` instead.",
)
def check_link_delays(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check that delay attributes are valid for Link and Process components.

    **Deprecated since 1.2:** Use `check_dispatch_delays` instead.
    """
    return check_dispatch_delays(n, component, strict)


def check_cost_consistency(component: Components, strict: bool = False) -> None:
    """Check if both overnight_cost and capital_cost are set for the same asset.

    When both are specified, overnight_cost takes precedence and capital_cost is
    ignored.

    Activate strict mode in general consistency check by passing `['cost_consistency']`
    to the `strict` argument.

    Parameters
    ----------
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    `pypsa.Network.consistency_check`

    """
    static = component.static
    for overnight, annuitised in (
        ("build_cost_overnight", "build_cost"),
        ("overnight_cost", "capital_cost"),
    ):
        if {overnight, annuitised}.issubset(static.columns):
            _check_overnight_cost(component, overnight, annuitised, strict)


def _asset_labels(assets: pd.Index) -> str:
    labels = ", ".join(str(asset) for asset in assets[:5])
    return labels + ("..." if len(assets) > 5 else "")


def _check_overnight_cost(
    component: Components, overnight: str, annuitised: str, strict: bool
) -> None:
    static = component.static
    has_overnight = static[overnight].notna()

    both_set = has_overnight & (static[annuitised] != 0)
    if both_set.any():
        _log_or_raise(
            strict,
            "Component %s has assets with both '%s' and '%s' set: %s. When '%s' is "
            "provided, it takes precedence and '%s' is ignored. Consider setting "
            "%s=0 for these assets.",
            component.name,
            overnight,
            annuitised,
            _asset_labels(static.index[both_set]),
            overnight,
            annuitised,
            annuitised,
        )

    for attr in ("discount_rate", "lifetime"):
        if attr not in static.columns:
            continue
        missing = has_overnight & static[attr].isna()
        if missing.any():
            _log_or_raise(
                True,
                "Component %s has assets with '%s' set but missing '%s': %s. "
                "Provide %s for annuitization.",
                component.name,
                overnight,
                attr,
                _asset_labels(static.index[missing]),
                attr,
            )


_COMMITMENT_ATTRS = (
    "start_up_cost",
    "shut_down_cost",
    "stand_by_cost",
    "min_up_time",
    "min_down_time",
    "up_time_before",
    "down_time_before",
    "ramp_limit_start_up",
    "ramp_limit_shut_down",
)


class _UnusedAttributeRule(NamedTuple):
    attrs: tuple[str, ...]
    uses: Callable[[Components], pd.Index]
    requirement: str
    error: bool


def _not_semi_continuous(c: Components) -> pd.Index:
    return c._name_index(c._build_mode != "semi_continuous")


UNUSED_ATTRIBUTE_RULES: tuple[_UnusedAttributeRule, ...] = (
    _UnusedAttributeRule(
        ("build_cost", "build_cost_overnight"),
        lambda c: c._n_mod_assets.union(c.fixed),
        'an extendable capacity and `build_mode` "semi_continuous" or "modular"',
        error=True,
    ),
    _UnusedAttributeRule(
        ("build_cost", "build_cost_overnight"),
        lambda c: c._n_mod_assets,
        'an extendable capacity and `build_mode` "semi_continuous" or "modular"',
        error=False,
    ),
    _UnusedAttributeRule(
        ("nom_mod",),
        _not_semi_continuous,
        '`build_mode="modular"`',
        error=True,
    ),
    _UnusedAttributeRule(
        ("nom_mod",),
        lambda c: c.extendables.union(c.committables),
        'an extendable capacity or `committable=True` and `build_mode="modular"`',
        error=False,
    ),
    _UnusedAttributeRule(
        ("build_mode",),
        lambda c: c.extendables.union(_not_semi_continuous(c)),
        'an extendable capacity if `build_mode="semi_continuous"`',
        error=False,
    ),
    _UnusedAttributeRule(
        _COMMITMENT_ATTRS,
        lambda c: c.committables,
        "`committable=True`",
        error=False,
    ),
)


def _non_default_names(component: Components, attr: str) -> pd.Index:
    default = component.defaults.at[attr, "default"]
    if attr not in component.dynamic or component.dynamic[attr].empty:
        static = component.static[attr]
        differs = (static != default) & ~(static.isna() & pd.isna(default))
        return component._name_index(differs)
    values = component.da[attr]
    differs = (values != default) & ~(values.isnull() & pd.isna(default))
    differs = differs.any(dim=[dim for dim in differs.dims if dim != "name"])
    return pd.Index(differs.coords["name"].values[differs.to_numpy()])


def check_unused_attributes(component: Components, strict: bool = False) -> None:
    """Check for attributes set to a non-default value that their asset does not use.

    Each rule in `UNUSED_ATTRIBUTE_RULES` pairs an attribute with the condition
    under which the optimization uses it. Unused `build_cost` and
    `build_cost_overnight` on extendable assets, and `{p,s,e}_nom_mod` with
    `build_mode="semi_continuous"`, always raise. On fixed assets, unused build
    attributes (`build_cost`, `build_cost_overnight`, `{p,s,e}_nom_mod` and
    `build_mode="semi_continuous"`) log a warning, so that a network with
    capacities fixed after an earlier optimization stays valid. Unused unit
    commitment attributes on non-committable assets also log a warning. `{p,s,e}_nom_mod > 0` with
    `build_mode="continuous"` on extendable or committable assets is left to the
    deprecation warning in `check_modular_consistency`. An invalid `build_mode`
    raises a `ValueError`.

    Activate strict mode in general consistency check by passing
    `['unused_attributes']` to the `strict` argument.

    Parameters
    ----------
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if "build_mode" not in component.static.columns:
        return
    for keys, uses, requirement, error in UNUSED_ATTRIBUTE_RULES:
        attrs = [component._operational_attrs.get(key, key) for key in keys]
        attrs = [attr for attr in attrs if attr in component.static.columns]
        if not attrs:
            continue
        used_i = uses(component)
        for attr in attrs:
            unused = _non_default_names(component, attr).difference(used_i)
            if not unused.empty:
                _log_or_raise(
                    error or strict,
                    "The following %s set `%s` to a non-default value, but it is "
                    "only used with %s:\n%s",
                    component.list_name,
                    attr,
                    requirement,
                    unused,
                )


def check_ramp_costs(component: Components) -> None:
    """Check that `ramp_up_cost` and `ramp_down_cost` are non-negative.

    Negative ramp costs can make the optimization unbounded.

    Parameters
    ----------
    component : pypsa.Component
        The component to check.

    See Also
    --------
    `pypsa.Network.consistency_check`

    """
    for attr in ("ramp_up_cost", "ramp_down_cost"):
        if attr not in component.static:
            continue
        cost = component._as_dynamic(attr)
        negative = cost.columns[(cost < 0).any()]
        if not negative.empty:
            _log_or_raise(
                True,
                "Component %s has assets with negative '%s': %s. Negative ramp "
                "costs can make the optimization unbounded.",
                component.name,
                attr,
                ", ".join(map(str, negative)),
            )


def check_generators(component: Components, strict: bool = False) -> None:
    """Check the consistency of generator attributes before the simulation.

    Ensures that committable generators are not both up and down before the
    simulation, that generators down before the simulation have no `p_init`, and
    that their start-up and shut-down ramp limits are not below `p_min_pu`.

    Activate strict mode in general consistency check by passing `['generators']` to the
    the `strict` argument.

    Parameters
    ----------
    component : Component
        The generator component to be checked.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if component.name in {"Generator"}:
        bad_uc_gens = component.static.index[
            component.static.committable
            & (component.static.up_time_before > 0)
            & (component.static.down_time_before > 0)
        ]
        if not bad_uc_gens.empty:
            _log_or_raise(
                strict,
                "The following committable generators were both"
                " up and down before the simulation: %s. This could cause an infeasibility.",
                bad_uc_gens,
            )
        bad_uc_gens = component.static.index[
            component.static.committable
            & (component.static.up_time_before == 0)
            & (component.static.p_init.notnull())
        ]
        if not bad_uc_gens.empty:
            _log_or_raise(
                strict,
                "The following committable generators were down "
                "before the simulation and have a p_init value. The latter will be ignored: %s.",
                bad_uc_gens,
            )

        n = component.n
        p_min_pu = n.get_switchable_as_dense(component.name, "p_min_pu")
        for ramp_limit, action in (
            ("ramp_limit_start_up", "starting up"),
            ("ramp_limit_shut_down", "shutting down"),
        ):
            limit = n.get_switchable_as_dense(component.name, ramp_limit)
            below = (limit < p_min_pu).any()
            bad_uc_gens = component.static.index[component.static.committable & below]
            if not bad_uc_gens.empty:
                _log_or_raise(
                    strict,
                    "The following committable generators have %s below their"
                    " minimum part load p_min_pu, which prevents them from %s: %s.",
                    ramp_limit,
                    action,
                    bad_uc_gens,
                )


def check_volume_limits(component: Components, strict: bool = False) -> None:
    """Check that `e_sum_min` is not greater than `e_sum_max`.

    Applies to all components with volume limits. A numerical tolerance from
    `params.consistency.numerical_tolerance` is applied.

    Activate strict mode in general consistency check by passing
    `['volume_limits']` to the `strict` argument.

    Parameters
    ----------
    component : Component
        The component to be checked.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if "e_sum_min" not in component.static:
        return
    tol = options.params.consistency.numerical_tolerance
    static = component.static
    bad = static.index[static.e_sum_min > static.e_sum_max + tol]
    if not bad.empty:
        _log_or_raise(
            strict,
            "The following %s components have e_sum_min > e_sum_max,"
            " which can lead to infeasibility:\n%s.",
            component.name,
            bad,
        )


def check_dtypes_(component: Components, strict: bool = False) -> None:
    """Check if the dtypes of the attributes in the component are as expected.

    Activate strict mode in general consistency check by passing `['dtypes']` to the
    `strict` argument.

    Parameters
    ----------
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    dtypes_expected = component.defaults.loc[
        component.defaults["static"], "dtype"
    ].drop("name")
    dtypes_is = component.static.dtypes[dtypes_expected.index]
    unmatched = dtypes_is != dtypes_expected
    # String attributes are either object or pandas' `str` dtype, depending on
    # `pypsa.options.future.string_dtype`
    is_string_attr = component.defaults.loc[dtypes_expected.index, "type"] == "string"
    unmatched &= ~(is_string_attr & dtypes_is.map(pd.api.types.is_string_dtype))

    if unmatched.any():
        _log_or_raise(
            strict,
            "The following attributes of the dataframe %s have"
            " the wrong dtype:\n%s\nThey are:\n%s\nbut should be:\n%s",
            component.list_name,
            unmatched.index[unmatched],
            dtypes_is[unmatched],
            dtypes_expected[unmatched],
        )

    # now check varying attributes

    types_expected = component.defaults.loc[
        component.defaults["varying"], ["typ", "dtype"]
    ]

    for attr, typ, dtype in types_expected.itertuples():
        if component.dynamic[attr].empty:
            continue

        unmatched = component.dynamic[attr].dtypes != dtype

        if unmatched.any():
            _log_or_raise(
                strict,
                "The following columns of time-varying attribute %s in %s_t"
                " have the wrong dtype:\n%s\nThey are:\n%s\nbut should be:\n%s",
                attr,
                component.list_name,
                unmatched.index[unmatched],
                component.dynamic[attr].dtypes[unmatched],
                typ,
            )


def check_investment_periods(n: NetworkType, strict: bool = False) -> None:
    """Check if investment periods are aligned with snapshots.

    Activate strict mode in general consistency check by passing `['investment_periods']`
    to the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    constraint_periods = set(
        n.c.global_constraints.static.investment_period.dropna().unique()
    )
    if isinstance(n.snapshots, pd.MultiIndex):
        if not constraint_periods.issubset(n.snapshots.unique("period")):
            msg = (
                "The global constraints contain investment periods which "
                "are not in the set of optimized snapshots."
            )
            if strict:
                raise ValueError(msg)
            _log_or_raise(strict, msg)
    elif constraint_periods:
        msg = (
            "The global constraints contain investment periods but "
            "snapshots are not multi-indexed."
        )
        if strict:
            raise ValueError(msg)
        _log_or_raise(strict, msg)


def check_group_registry(n: NetworkType, strict: bool = False) -> None:
    """Check if the definitions of the user groups follow the name and key rules.

    Definitions read from a file bypass the checks of `n.groups.add`.

    Activate strict mode in general consistency check by passing `['group_registry']`
    to the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    definitions = n._registries.get("groups", {})
    for name, entry in definitions.items():
        try:
            _check_name(name, list(definitions))
            _check_keys(name, list(entry.get("keys", [])), list(definitions))
        except ValueError as e:
            _log_or_raise(
                strict, "The definition of group %r is not valid: %s", name, e
            )


def check_for_unknown_group_labels(n: NetworkType, strict: bool = False) -> None:
    """Check if pointer columns to groups hold labels which are not rows of the group.

    A blank cell means "absent" and is allowed. Blank key cells are reported by
    [pypsa.consistency.check_group_keys][]. A component must not have a column
    named after a group with keys, since its rows are found by their key columns.

    Activate strict mode in general consistency check by passing
    `['unknown_group_labels']` to the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    users = n.groups._user_names
    if not users:
        return
    labels = {table.name: table.names for table in n.groups}
    keyed = {group.name for group in n.groups._user_groups() if group.keys}
    for table in [*n.components, *n.groups._user_groups()]:
        for attr, pointer in _group_pointers(n, table).items():
            if pointer.target in keyed and table.name not in users:
                _log_or_raise(
                    strict,
                    "Column '%s' of '%s' points to the group '%s', which has keys. "
                    "Rows of a group with keys are found by their key columns. "
                    "Remove the column.",
                    attr,
                    table.name,
                    pointer.target,
                )
                continue
            values = table.static[attr]
            known = values.isin(labels[pointer.target])
            unknown = ~known & values.notna() & (values != "")
            if unknown.any():
                _log_or_raise(
                    strict,
                    "The following rows of '%s' have labels in column '%s' which are "
                    "not rows of group '%s'. Add them to the group or blank the cells. "
                    "Rows with unknown labels:\n%s",
                    table.name,
                    attr,
                    pointer.target,
                    table.static.index[unknown],
                )


def check_group_keys(n: NetworkType, strict: bool = False) -> None:
    """Check if the key cells of keyed groups are filled and the key tuples unique.

    Renames and direct edits of the tables bypass the checks of `add`.

    Activate strict mode in general consistency check by passing `['group_keys']`
    to the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    for group in n.groups._user_groups():
        try:
            group._check_key_cells()
        except ValueError as e:
            _log_or_raise(strict, "%s", e)


def check_group_cycles(n: NetworkType, strict: bool = False) -> None:
    """Check if pointers between groups form a cycle.

    Activate strict mode in general consistency check by passing `['group_cycles']`
    to the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    graph = nx.DiGraph()
    for table in n.groups:
        targets = {p.target for p in _group_pointers(n, table).values()}
        graph.add_edges_from((table.name, target) for target in targets)
    try:
        cycle = nx.find_cycle(graph)
    except nx.NetworkXNoCycle:
        return
    path = [source for source, _ in cycle] + [cycle[0][0]]
    _log_or_raise(
        strict,
        "Pointers between groups must not form a cycle. Remove a pointer column "
        "of the cycle %s.",
        " -> ".join(path),
    )


def check_shapes(n: NetworkType, strict: bool = False) -> None:
    """Check if shapes are aligned with related components and user groups.

    Activate strict mode in general consistency check by passing `['shapes']` to the
    `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    shape_components = n.c.shapes.static.component.unique()
    groups = n.groups._user_names
    for c in set(shape_components) & {*n.all_components, *groups}:
        geos = n.c.shapes.static.query("component == @c")
        table = n.groups[c] if c in groups else n.c[c]
        names = table.static.index.get_level_values("name")
        not_included = geos.index[~geos.idx.isin(names)]

        if not not_included.empty:
            _log_or_raise(
                strict,
                "The following shapes are related to component %s and"
                " have idx values that are not included in the component's index:\n%s",
                c,
                not_included,
            )


def check_nans_for_component_default_attrs(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check for missing values in component attributes.

    Activate strict mode in general consistency check by passing `['nans_for_component_default_attrs']`
    the `strict` argument.

    Checks for all attributes if they are nan but have a default value, which is not
     nan.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Component
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    # Get non-NA and not-empty default attributes for the current component
    default = component.defaults["default"]
    not_null_component_attrs = component.defaults[
        default.notna() & default.ne("")
    ].index

    # Remove attributes that are not in the component's static data
    relevant_static_df = component.static[
        list(set(component.static.columns).intersection(not_null_component_attrs))
    ]

    # Run the check for nan values on relevant static data
    if (isna := relevant_static_df.isna().any()).any():
        nan_cols = relevant_static_df.columns[isna]
        _log_or_raise(
            strict,
            "Encountered nan's in static data for columns %s of component '%s'.",
            nan_cols.to_list(),
            component.name,
        )

    # Remove attributes that are not in the component's time series data (if
    # there is any)
    relevant_series_dfs = {
        key: value
        for key, value in component.dynamic.items()
        if key in not_null_component_attrs and not value.empty
    }

    # Run the check for nan values on relevant data
    for key, values_df in relevant_series_dfs.items():
        if (isna := values_df.isna().any()).any():
            nan_cols = values_df.columns[isna]
            _log_or_raise(
                strict,
                "Encountered nan's in varying data '%s' for columns %s of component '%s'.",
                key,
                nan_cols.to_list(),
                component.name,
            )


def check_for_missing_carrier_colors(n: Network, strict: bool = False) -> None:
    """Check if carriers are missing colors.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][], [pypsa.Network.sanitize][]

    """
    missing_colors = n.c.carriers.static[
        n.c.carriers.static.color.isna() | n.c.carriers.static.color.eq("")
    ]
    if not missing_colors.empty:
        _log_or_raise(
            strict,
            "The following carriers are missing colors. Run n.sanitize()"
            " to assign them. Carriers missing colors:\n%s",
            missing_colors.index,
        )


class NetworkConsistencyMixin(_NetworkABC):
    """Mixin class for network consistency checks.

    Class inherits to [pypsa.Network][]. All attributes and methods can be used
    within any Network instance.
    """

    def consistency_check(
        self, check_dtypes: bool = False, strict: Sequence | None = None
    ) -> None:
        """Check network for consistency.

        <!-- md:badge-version v0.7.0 -->

        Runs a series of checks on the network to ensure that it is consistent, e.g. that
        all components are connected to existing buses and that no impedances are singular.

        Parameters
        ----------
        check_dtypes : bool, optional
            If True, check the dtypes of the attributes in the components.
        strict : list, optional
            If some checks should raise an error instead of logging a warning, pass a list
            of strings with the names of the checks to be strict about. If 'all' is passed,
            all checks will be strict. By default, 'dispatch_delays', 'maintenance' and
            'phase_shift_bounds' are always strict.

        Raises
        ------
        ConsistencyError
            If any of the checks fail and strict mode is activated.

        """
        if strict is None:
            strict = ["dispatch_delays", "maintenance", "phase_shift_bounds"]

        strict_options = [
            "unknown_buses",
            "unknown_carriers",
            "time_series",
            "static_power_attrs",
            "time_series_power_attrs",
            "nans_for_component_default_attrs",
            "zero_impedances",
            "zero_s_nom",
            "phase_shift_bounds",
            "generators",
            "volume_limits",
            "cost_consistency",
            "unused_attributes",
            "dispatch_delays",
            "maintenance",
            "disconnected_buses",
            "investment_periods",
            "shapes",
            "dtypes",
            "scenarios_sum",
            "scenario_invariant_attrs",
            "line_types",
            "transformer_types",
            "slack_bus_consistency",
            "group_registry",
            "unknown_group_labels",
            "group_keys",
            "group_cycles",
        ]

        if "all" in strict:
            strict = strict_options
        if not all(s in strict_options for s in strict):
            msg = (
                f"Invalid strict option(s) {set(strict) - set(strict_options)}. "
                f"Valid options are {strict_options}. Please check the documentation for "
                "more details on them."
            )
            raise ValueError(msg)

        self.calculate_dependent_values()

        # TODO: Check for bidirectional links with efficiency < 1.
        # TODO: Warn if any ramp limits are 0.

        # Run before the per-component checks, which index assets by name
        check_scenario_invariant_attributes(self, "scenario_invariant_attrs" in strict)

        # Per component checks
        for c in self.components:
            # Checks all components
            check_for_unknown_buses(self, c, "unknown_buses" in strict)
            check_for_unknown_carriers(self, c, "unknown_carriers" in strict)
            check_time_series(self, c, "time_series" in strict)
            check_static_power_attributes(self, c, "static_power_attrs" in strict)
            check_time_series_power_attributes(
                self, c, "time_series_power_attrs" in strict
            )
            check_nans_for_component_default_attrs(
                self, c, "nans_for_component_default_attrs" in strict
            )
            # Checks passive_branch_components
            check_for_zero_impedances(self, c, "zero_impedances" in strict)
            # Checks transformers
            check_for_zero_s_nom(c, "zero_s_nom" in strict)
            check_phase_shift_bounds(c, "phase_shift_bounds" in strict)
            # Checks generators
            check_generators(c, "generators" in strict)
            check_volume_limits(c, "volume_limits" in strict)
            check_maintenance_attributes(self, c, "maintenance" in strict)
            # Checks cost attributes consistency
            check_cost_consistency(c)
            check_unused_attributes(c, "unused_attributes" in strict)
            check_ramp_costs(c)
            # Checks dispatch delay attributes
            check_dispatch_delays(self, c, "dispatch_delays" in strict)
            # Checks unit commitment support
            check_committable_supported(self, c)

            if check_dtypes:
                check_dtypes_(c, "dtypes" in strict)

        # Combined checks
        check_for_disconnected_buses(self, "disconnected_buses" in strict)
        check_investment_periods(self, "investment_periods" in strict)
        check_shapes(self, "shapes" in strict)
        check_scenarios_sum_to_one(self, "scenarios_sum" in strict)
        check_line_types_consistency(self, "line_types" in strict)
        check_transformer_types_consistency(self, "transformer_types" in strict)
        check_stochastic_slack_bus_consistency(self, "slack_bus_consistency" in strict)
        check_group_registry(self, "group_registry" in strict)
        check_for_unknown_group_labels(self, "unknown_group_labels" in strict)
        check_group_keys(self, "group_keys" in strict)
        check_group_cycles(self, "group_cycles" in strict)

        # Optional runtime verification
        if options.debug.runtime_verification:
            _assert_data_integrity(self)

    def consistency_check_plots(self, strict: Sequence | None = None) -> None:
        """Check network for consistency for plotting functions.

        <!-- md:badge-version v0.34.0 -->

        Parameters
        ----------
        strict : list, optional
            If some checks should raise an error instead of logging a warning, pass a list
            of strings with the names of the checks to be strict about. If 'all' is passed,
            all checks will be strict. The default is no strict checks.

        Raises
        ------
        ConsistencyError
            If any of the checks fail and strict mode is activated.

        See Also
        --------
        [pypsa.Network.consistency_check][], [pypsa.consistency.check_for_unknown_buses][],
        [pypsa.consistency.check_for_unknown_carriers][]

        """
        if strict is None:
            strict = []

        strict_options = ["unknown_carriers", "missing_carrier_colors"]

        if "all" in strict:
            strict = strict_options

        if not all(s in strict_options for s in strict):
            msg = (
                f"Invalid strict option(s) {set(strict) - set(strict_options)}. "
                f"Valid options are {strict_options}. Please check the documentation for "
                "more details on them."
            )
            raise ValueError(msg)

        for c in self.components:
            check_for_unknown_carriers(self, c, strict="unknown_carriers" in strict)
        check_for_missing_carrier_colors(
            self,  # type: ignore
            strict="missing_carrier_colors" in strict,
        )

    def sanitize(self) -> None:
        """Sanitize the network to ensure data integrity.

        <!-- md:badge-version v1.1.0 -->

        This method performs a set of operations to heal the networks data integrity.
        For a full list of operations which are done, check the See Also section below.

        See Also
        --------
        [pypsa.components.Buses.add_missing_buses][],
        [pypsa.components.Carriers.add_missing_carriers][],
        [pypsa.components.Carriers.assign_colors][]

        """
        logger.info("Sanitizing network...")

        self.c.buses.add_missing_buses()

        self.c.carriers.add_missing_carriers()
        self.c.carriers.assign_colors()

        logger.info("Network sanitization complete.")


def check_scenarios_sum_to_one(n: NetworkType, strict: bool = False) -> None:
    """Check if scenarios probabilities sum to 1.

    This check verifies that scenario probabilities have not been modified after
    initialization to break the constraint that they must sum to 1.

    Activate strict mode in general consistency check by passing `['scenarios_sum']`
    to the `strict` argument.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if n.has_scenarios:
        total_weight = n.scenario_weightings["weight"].sum()

        if not np.isclose(total_weight, 1.0, rtol=1e-10, atol=1e-10):
            _log_or_raise(
                strict,
                "Scenario probabilities must sum to 1.0 (got %.10g). "
                "This may indicate scenarios were modified after initialization.",
                total_weight,
            )


def check_scenario_invariant_attributes(n: NetworkType, strict: bool = False) -> None:
    """Check if invariant component attributes are not changed across scenarios.

    There are some component attributes that must remain the same across scenarios.
    These attributes define the topology of the network or the mathematical structure.
    The pointer columns of user groups and to user groups are invariant too.
    We raise an error if user attemps to modify them across scenarios.
    Any difference in values (including NaN vs non-NaN) will trigger an error.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    # This test is for stochastic networks only
    if not n.has_scenarios:
        return

    users = n.groups._user_names
    for component in [*n.components, *n.groups._user_groups()]:
        if component.static.index.nlevels < 2:
            continue  # No scenario dimension

        # Get attributes that exist for this component and are in invariant list
        columns = [] if component.name in users else component.static.columns
        component_invariant_attrs = {
            attr for attr in columns if RE_INVARIANT_ATTRS.fullmatch(attr)
        } | set(_group_pointers(n, component))

        if not component_invariant_attrs:
            continue

        # Group by component name (second level of MultiIndex) and check for differences
        grouped = component.static.groupby(level=1)  # Group by component name

        kind = (
            "Row '%s' of group" if component.name in users else "Component '%s' of type"
        )
        for attr in component_invariant_attrs:
            for comp_name, group in grouped:
                # Check if all scenarios have the same value for this attribute
                unique_values = group[attr].unique()

                # If there's more than one unique value, it's an error - no exceptions
                if len(unique_values) > 1:
                    scenarios_with_diff = (
                        group[group[attr] != group[attr].iloc[0]]
                        .index.get_level_values(0)
                        .tolist()
                    )
                    _log_or_raise(
                        True,
                        kind + " '%s' has attribute '%s' that varies across scenarios. "
                        "This attribute must be identical across all scenarios. "
                        "Scenarios with different values: %s. Values: %s",
                        comp_name,
                        component.name,
                        attr,
                        scenarios_with_diff,
                        group[attr].to_dict(),
                    )


def check_line_types_consistency(n: NetworkType, strict: bool = False) -> None:
    """Check that line_types are identical across all scenarios.

    In stochastic networks, line_types must be identical across all scenarios

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if not n.has_scenarios:
        return

    # Check line_types consistency across scenarios
    if not n.c.line_types.static.empty and len(n.scenarios) > 1:
        # Get reference line_types from first scenario
        reference_scenario = n.scenarios[0]
        reference_line_types = n.c.line_types.static.xs(
            reference_scenario, level="scenario"
        )

        # Check each other scenario
        for scenario in n.scenarios[1:]:
            scenario_line_types = n.c.line_types.static.xs(scenario, level="scenario")

            # Check if DataFrames are equal
            if not reference_line_types.equals(scenario_line_types):
                _log_or_raise(
                    strict,
                    "line_types must be identical across all scenarios. "
                    "Found differences between scenario '%s' and '%s'. "
                    "line_types define physical characteristics and cannot vary across scenarios.",
                    reference_scenario,
                    scenario,
                )


def check_transformer_types_consistency(n: NetworkType, strict: bool = False) -> None:
    """Check that transformer_types are identical across all scenarios.

    In stochastic networks, transformer_types must be identical across all scenarios
    since they define physical characteristics of transformers.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if not n.has_scenarios:
        return

    # Check transformer_types consistency across scenarios
    if not n.c.transformer_types.static.empty and len(n.scenarios) > 1:
        # Get reference transformer_types from first scenario
        reference_scenario = n.scenarios[0]
        reference_transformer_types = n.c.transformer_types.static.xs(
            reference_scenario, level="scenario"
        )

        # Check each other scenario
        for scenario in n.scenarios[1:]:
            scenario_transformer_types = n.c.transformer_types.static.xs(
                scenario, level="scenario"
            )

            # Check if DataFrames are equal
            if not reference_transformer_types.equals(scenario_transformer_types):
                _log_or_raise(
                    strict,
                    "transformer_types must be identical across all scenarios. "
                    "Found differences between scenario '%s' and '%s'. "
                    "transformer_types define physical characteristics and cannot vary across scenarios.",
                    reference_scenario,
                    scenario,
                )


def check_stochastic_slack_bus_consistency(
    n: NetworkType, strict: bool = False
) -> None:
    """Check that the same bus is chosen as slack across all scenarios in stochastic networks.

    Ensure that the same bus is consistently chosen as the slack bus
    to maintain mathematical consistency of the optimization problem.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    # This test is for stochastic networks only
    if not n.has_scenarios:
        return

    # Check that each sub-network has the same slack bus across all scenarios
    if n.has_scenarios and "control" in n.c.buses.static.columns:
        # Extract slack buses for each scenario
        slack_buses_by_scenario = {}

        for scenario in n.scenarios:
            if n.c.buses.static.index.nlevels > 1:
                # MultiIndex case (stochastic network)
                scenario_buses = n.c.buses.static.xs(scenario, level="scenario")
                slack_buses = scenario_buses[scenario_buses.control == "Slack"]
                slack_buses_by_scenario[scenario] = set(slack_buses.index)
            else:
                # Single scenario case, shouldn't reach here for stochastic networks
                slack_buses = n.c.buses.static[n.c.buses.static.control == "Slack"]
                slack_buses_by_scenario[scenario] = set(slack_buses.index)

        # Compare slack buses across scenarios
        if len(slack_buses_by_scenario) > 1:
            scenarios = list(slack_buses_by_scenario.keys())
            reference_slack_buses = slack_buses_by_scenario[scenarios[0]]

            for scenario in scenarios[1:]:
                current_slack_buses = slack_buses_by_scenario[scenario]
                if reference_slack_buses != current_slack_buses:
                    _log_or_raise(
                        strict,
                        "Different slack buses found across scenarios. "
                        "This can cause mathematical inconsistency in stochastic optimization. "
                        "Reference scenario '%s' has slack buses %s, "
                        "but scenario '%s' has slack buses %s",
                        scenarios[0],
                        reference_slack_buses,
                        scenario,
                        current_slack_buses,
                    )


def check_big_m_exceeded(n: Network, strict: bool = False) -> None:
    """Check if optimized capacities exceed big-M bounds for committable extendables.

    For committable+extendable components, the big-M formulation uses p_nom_max
    as an upper bound. If the optimized capacity exceeds this bound, the unit
    commitment constraints may not be binding correctly.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    for c in n.c[["Generator", "Link"]]:
        if c.static.empty:
            continue

        com_i = c.committables.intersection(c.active_assets)
        if com_i.empty:
            continue

        ext_i = c.extendables.intersection(c.active_assets)
        com_ext_i = com_i.intersection(ext_i)
        if com_ext_i.empty:
            continue

        nom_attr = nominal_attrs[c.name]

        p_nom_max_da = c.da[f"{nom_attr}_max"].sel(name=com_ext_i)
        valid_mask = np.isfinite(p_nom_max_da) & (p_nom_max_da > 0)
        if not valid_mask.any().item():
            continue
        p_nom_max_da = p_nom_max_da.where(valid_mask, drop=True)

        p_nom_opt_da = c.da[f"{nom_attr}_opt"].sel(name=p_nom_max_da.coords["name"])

        if p_nom_opt_da.size == 0:
            continue

        _, max_pu_da = c.get_bounds_pu(attr="p")
        max_pu_da = max_pu_da.sel(name=p_nom_max_da.coords["name"])
        reduce_dims = [dim for dim in max_pu_da.dims if dim != "name"]
        if reduce_dims:
            max_pu_da = max_pu_da.max(dim=reduce_dims)

        p_nom_max_series = p_nom_max_da.to_series()
        p_nom_opt_series = p_nom_opt_da.to_series()
        max_pu_series = max_pu_da.to_series()

        max_pu_series = max_pu_series.reindex(p_nom_max_series.index)
        big_m_series = p_nom_max_series * max_pu_series
        big_m_series = big_m_series.dropna()
        if big_m_series.empty:
            continue

        aligned_opt = p_nom_opt_series.reindex(big_m_series.index)
        aligned_opt = aligned_opt.dropna()
        if aligned_opt.empty:
            continue

        exceeded_mask = aligned_opt > big_m_series.loc[aligned_opt.index]
        exceeded_mask &= aligned_opt > 0

        if not exceeded_mask.any():
            continue

        details = []
        for label, exceeded in exceeded_mask.items():
            if not exceeded:
                continue
            limit = big_m_series.loc[label]
            opt_val = aligned_opt.loc[label]
            label = "/".join(str(part) for part in label)
            details.append(f"{label} (p_nom_opt={opt_val:.3g}, big_M={limit:.3g})")

        if details:
            _log_or_raise(
                strict,
                "Optimized capacities exceed big-M bounds for committable extendable %s: %s.",
                c.name.lower(),
                ", ".join(details),
            )


def check_maintenance_attributes(
    n: NetworkType, component: Components, strict: bool = False
) -> None:
    """Check maintainable components have valid maintenance parameters.

    Parameters
    ----------
    n : NetworkType
        The network to check.
    component : Components
        The component to check.
    strict : bool, optional
        If True, raise an error instead of logging a warning.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    if "maintainable" not in component.static:
        return

    maintainable = component.static[component.static.maintainable]
    if maintainable.empty:
        return

    bad_duration = maintainable[maintainable.maintenance_duration <= 0]
    if not bad_duration.empty:
        _log_or_raise(
            strict,
            "The following %s have maintainable=True but maintenance_duration <= 0,"
            " which is invalid for maintenance scheduling:\n%s",
            component.list_name,
            bad_duration.index,
        )

    bad_events = maintainable[maintainable.maintenance_events <= 0]
    if not bad_events.empty:
        _log_or_raise(
            strict,
            "The following %s have maintainable=True but maintenance_events <= 0,"
            " so no maintenance will be scheduled:\n%s",
            component.list_name,
            bad_events.index,
        )

    horizon_hours = n.snapshot_weightings.generators.sum()
    bad_horizon = maintainable[maintainable.maintenance_duration > horizon_hours]
    if not bad_horizon.empty:
        _log_or_raise(
            strict,
            "The following %s have maintenance_duration > total weighted snapshot"
            " hours (%s), which will cause infeasibility:\n%s",
            component.list_name,
            horizon_hours,
            bad_horizon.index,
        )

    total = maintainable.maintenance_duration * maintainable.maintenance_events
    bad_total = maintainable[total > horizon_hours]
    if not bad_total.empty:
        _log_or_raise(
            strict,
            "The following %s have maintenance_duration * maintenance_events > total"
            " weighted snapshot hours (%s), which will cause infeasibility:\n%s",
            component.list_name,
            horizon_hours,
            bad_total.index,
        )

    ext = maintainable[maintainable.p_nom_extendable]
    bad_max = ext[np.isinf(ext.p_nom_max)]
    if not bad_max.empty:
        _log_or_raise(
            strict,
            "The following extendable maintainable %s have infinite p_nom_max,"
            " which is required to be finite for linearizing the maintenance"
            " capacity reduction:\n%s",
            component.list_name,
            bad_max.index,
        )


def check_modular_consistency(n: Network) -> None:
    """Check that `build_mode` is valid and consistent with the module size.

    `build_mode` must be one of `"continuous"`, `"semi_continuous"` or
    `"modular"`. Modular components require a module size (e.g. `p_nom_mod > 0`).
    Extendable semi-continuous components require a finite upper bound (e.g.
    `p_nom_max`), which scales with the binary build decision. Unsupported
    combinations would otherwise fail with an opaque error or a silent big-M
    bound while building the optimization model.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    for c in n.components:
        if "build_mode" not in c.static.columns:
            continue

        build_mode = c._build_mode
        nom_attr = c._operational_attrs["nom"]
        nom_mod = c.static[c._operational_attrs["nom_mod"]]

        implicit = c._implicit_modular
        if implicit.any():
            names = _asset_labels(c._name_index(implicit))
            msg = (
                f'{c.name} components with `{nom_attr}_mod > 0` and `build_mode="continuous"` '
                f'are treated as `build_mode="modular"`: {names}. Set `build_mode="modular"` '
                "explicitly. Deprecated in version 1.5. Will raise an error in version 2.0."
            )
            warnings.warn(msg, FutureWarning, stacklevel=4)

        no_size = (build_mode == "modular") & ~(np.isfinite(nom_mod) & (nom_mod > 0))
        if no_size.any():
            msg = (
                f'Component {c.name} has assets that have `build_mode="modular"` but no '
                f"finite module size `{nom_attr}_mod > 0`: "
                f"{_asset_labels(c._name_index(no_size))}. Set a finite "
                f"`{nom_attr}_mod > 0` or another `build_mode`."
            )
            raise ValueError(msg)

        semi_ext_i = c._semi_continuous.intersection(c.extendables)
        if semi_ext_i.empty:
            continue

        nom_max = c.da[f"{nom_attr}_max"].sel(name=semi_ext_i)
        other_dims = [dim for dim in nom_max.dims if dim != "name"]
        unbounded = (~np.isfinite(nom_max)).any(dim=other_dims)
        if unbounded.any().item():
            msg = (
                f"Component {c.name} has assets that have "
                f'`build_mode="semi_continuous"` and an infinite `{nom_attr}_max`: '
                f"{_asset_labels(semi_ext_i[unbounded.to_numpy()])}. Set a finite "
                f"`{nom_attr}_max`, which bounds the capacity if built."
            )
            raise ValueError(msg)


def check_committable_supported(n: NetworkType, component: Components) -> None:
    """Check that only components supporting unit commitment are committable.

    Raises if a component whose defaults do not declare `committable` carries a
    true `committable` value, e.g. a column set on the static table or imported
    from a file. False, NaN or non-boolean values are ignored.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.
    component : pypsa.Components
        The component to check.

    Raises
    ------
    ConsistencyError
        If any asset of an unsupported component is committable.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    static = component.static
    if (
        "committable" in component.defaults.index
        or "committable" not in static
        or static.empty
    ):
        return

    bad = static.index[static["committable"].eq(True)]
    if bad.empty:
        return

    if isinstance(bad, pd.MultiIndex):
        bad = bad.get_level_values("name")
    names = bad.drop_duplicates().astype(str).tolist()
    assets = ", ".join(names[:5])
    if len(names) > 5:
        assets += f", ... ({len(names)} total)"

    supported = [
        c.name for c in n.components.values() if "committable" in c.defaults.index
    ]
    supported_str = " or ".join(
        [", ".join(supported[:-1]), supported[-1]] if len(supported) > 1 else supported
    )
    msg = (
        f"Unit commitment is not supported for {component.name} (assets: {assets}). "
        f"Set 'committable' only on {supported_str}, or remove the column."
    )
    raise ConsistencyError(msg)


def check_no_modular_committables(n: Network) -> None:
    """Check that no modular committable components exist if linearized_unit_commitment is used.

    Raises ValueError if linearized_unit_commitment is used with modular
    committable components, as this combination is semantically invalid.

    Parameters
    ----------
    n : pypsa.Network
        The network to check.

    See Also
    --------
    [pypsa.Network.consistency_check][]

    """
    modular_committables: list[str] = []

    for c in n.components:
        com_i = c.committables
        if com_i.empty:
            continue
        com_i = com_i.intersection(c.active_assets)
        mod_com_i = com_i.intersection(c.modulars)
        if not mod_com_i.empty:
            modular_committables.extend(f"{c.name}:{name}" for name in mod_com_i)

    if modular_committables:
        components_str = ", ".join(modular_committables[:5])
        if len(modular_committables) > 5:
            components_str += f", ... ({len(modular_committables)} total)"
        msg = (
            f"linearized_unit_commitment=True cannot be used with modular "
            f"committable components: {components_str}. "
            f"Modular components use integer status variables representing the "
            f"number of committed modules, which cannot be meaningfully relaxed "
            f"to continuous values. Use standard unit commitment "
            f"(linearized_unit_commitment=False) or remove modular sizing "
            f'(set build_mode="continuous" and p_nom_mod=0). '
            f"See https://go.pypsa.org/modular-committable"
        )
        raise ValueError(msg)
