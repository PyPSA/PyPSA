# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build PyPSA's linopy model from the spec and the network's data."""

from __future__ import annotations

import functools
import importlib.util
import logging
import warnings
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from linopy import Model

from pypsa._future import _user_stacklevel
from pypsa._options import options
from pypsa.components.common import as_components
from pypsa.descriptors import nominal_attrs
from pypsa.optimization.global_constraints import (
    define_nominal_constraints_per_bus_carrier,
)
from pypsa.optimization.spec.checks import check
from pypsa.optimization.spec.layers import build_spec, spec_rules
from pypsa.optimization.spec.naming import pypsa_renamer, relabel, split_by_label
from pypsa.optimization.spec.render import unit_dims
from pypsa.optimization.spec.scaling import scale, scaling_rules
from pypsa.optimization.spec.sources import NetworkSources

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from pypsa import Network
    from pypsa.optimization.piecewise import PiecewiseOptions
    from pypsa.optimization.spec.layers import Override

logger = logging.getLogger(__name__)

SWITCH = "formulation='spec'"


class ExperimentalWarning(UserWarning):
    """The spec formulation is experimental and may change before PyPSA 2.0."""


@functools.cache
def _warn_experimental() -> None:
    warnings.warn(
        f"The spec formulation ({SWITCH}) is experimental. Its keys, its "
        "overrides and the layout of `n.model` may change before PyPSA 2.0.",
        ExperimentalWarning,
        stacklevel=_user_stacklevel(),
    )


def require_spec() -> None:
    """Refuse the spec formulation without its optional dependencies, and warn once that it is experimental.

    Raises
    ------
    ImportError
        mathspec, pyyaml or a linopy with `Model.from_spec` is missing.

    """
    missing = [m for m in ("mathspec", "yaml") if importlib.util.find_spec(m) is None]
    if not hasattr(Model, "from_spec"):
        missing.append("linopy with `Model.from_spec`")
    if missing:
        msg = (
            f"{SWITCH} needs the optional dependencies of the `spec` extra, "
            f"missing: {', '.join(missing)}. Install them with "
            "`pip install 'pypsa[spec]'` on Python 3.12 or later."
        )
        raise ImportError(msg)
    _warn_experimental()


#: The log of `record.direct()` while it is active: builds then read plain keys off the record.
DIRECT: ContextVar[Any] = ContextVar("DIRECT", default=None)


def build_model(
    n: Network,
    network_index: pd.Index,
    model_index: pd.Index,
    *,
    linearized_unit_commitment: bool = False,
    model_kwargs: dict | None = None,
    multi_invest: bool = False,
    transmission_losses: dict | None = None,
    piecewise_options: Sequence[PiecewiseOptions] = (),
    overrides: Sequence[Override] = (),
    objective_scaling: float = 1.0,
    include_expressions: bool = False,
    **options: Any,
) -> Model:
    """Build the model of `n` over the build's snapshots from the spec, with its composites, its stored overrides and then *overrides* laid over it.

    Raises
    ------
    mathspec.errors.LanguageError
        A layer does not hold, as where an override in *overrides* removes an
        entry a stored override removes already.

    """
    from pypsa.composites import providers  # noqa: PLC0415

    reads = DIRECT.get()
    check(
        n,
        network_index,
        multi_invest=multi_invest,
        linearized_unit_commitment=linearized_unit_commitment,
        piecewise_options=piecewise_options,
        probe=None if reads is None else reads.probe,
    )
    model_kwargs = model_kwargs or {}
    n.calculate_dependent_values()
    s, expanded = build_spec(
        n, linearized_unit_commitment, piecewise_options, overrides
    )
    if stored := list(n.optimize.overrides):
        logger.info("The build applies the stored overrides %s.", stored)
    sources = NetworkSources(
        n,
        s,
        network_index,
        model_index,
        multi_invest=multi_invest,
        transmission_losses=transmission_losses,
        providers=providers(n),
        **options,
    )
    mode = (transmission_losses or {}).get("mode")
    names, scalings = spec_rules(linearized_unit_commitment)
    rename = pypsa_renamer(s, names, mode)
    m = Model.from_spec(
        expanded,
        sources if reads is None else reads.serve(sources),
        expressions=include_expressions,
        rename=rename,
        dim_order=unit_dims(),
        **model_kwargs,
    )
    relabel(m, model_index=model_index, network_index=network_index)
    scale(m, n, sources, scaling_rules(scalings, rename), objective_scaling)
    split_by_label(m)
    return m


_SECANT_DEFAULTS = {"atol": 1, "rtol": 0.1, "max_segments": 20}


def _check_secants(config: dict) -> None:
    """Refuse secant options out of their range."""
    if config["atol"] <= 0:
        msg = f"'atol' must be positive, got {config['atol']}"
        raise ValueError(msg)
    if config["rtol"] < 0:
        msg = f"'rtol' must be non-negative, got {config['rtol']}"
        raise ValueError(msg)
    if config["max_segments"] < 1:
        msg = f"'max_segments' must be >= 1, got {config['max_segments']}"
        raise ValueError(msg)


def _check_tangents(config: dict) -> None:
    """Refuse a tangent configuration without a positive number of segments."""
    if "segments" not in config:
        msg = (
            "The 'tangents' mode requires a 'segments' key, e.g. "
            "transmission_losses={'mode': 'tangents', 'segments': 3}"
        )
        raise ValueError(msg)
    segments = config["segments"]
    if not isinstance(segments, int) or segments < 1:
        msg = f"'segments' must be a positive integer, got {segments!r}"
        raise ValueError(msg)


def _normalize_transmission_losses(
    transmission_losses: bool | int | dict,
) -> dict | None:
    """Return the checked loss configuration with its `mode`, or None for a lossless run.

    A secant configuration holds `atol`, `rtol` and `max_segments`, a tangent
    configuration holds `segments`.
    """
    if not transmission_losses:
        return None
    if isinstance(transmission_losses, bool):
        config: dict = {"mode": "secants"}
    elif isinstance(transmission_losses, int):
        config = {"mode": "tangents", "segments": transmission_losses}
        warnings.warn(
            "Passing an int for `transmission_losses` is deprecated "
            "and will be removed in PyPSA 2.0. Explicitly pass "
            f"{config} (current behavior) or use the new "
            "secant-based losses via `transmission_losses=True`.",
            FutureWarning,
            stacklevel=_user_stacklevel(),
        )
    else:
        config = dict(transmission_losses)
    mode = config.setdefault("mode", "secants")
    if mode == "tangents":
        _check_tangents(config)
    elif mode == "secants":
        config = {**_SECANT_DEFAULTS, **config}
        _check_secants(config)
    else:
        msg = f"Unknown transmission_losses mode: {mode!r}"
        raise ValueError(msg)
    return config


def _warn_meshed_thresholds(
    meshed_thresholds: Sequence[int] | None, kwargs: dict[str, Any]
) -> None:
    """Warn that the meshed thresholds have no effect, and pop `meshed_threshold` from *kwargs*."""
    if meshed_thresholds is not None or "meshed_threshold" in kwargs:
        kwargs.pop("meshed_threshold", None)
        warnings.warn(
            f"`meshed_thresholds` and `meshed_threshold` have no effect with {SWITCH}. "
            "The spec build is sparse, so one nodal balance holds every bus.",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )


def _check_snapshot_index() -> None:
    """Refuse a `model_snapshot_index` the spec build does not support."""
    snapshot_index = options.optimization.model_snapshot_index
    if snapshot_index not in ("auto", "flat"):
        msg = (
            f"{SWITCH} builds multi-period models over a flat `snapshot` "
            f"dimension, but `pypsa.options.optimization.model_snapshot_index` "
            f"is {snapshot_index!r}. Set it to 'auto' or 'flat'."
        )
        raise ValueError(msg)


def _built_capex(n: Network) -> xr.DataArray | float:
    """Return the capex of the nominal capacity extendable components already have."""
    if n._multi_invest:
        periods = n.optimize._window.periods
        period_weight = xr.DataArray(n.investment_period_weightings.objective[periods])
    terms = []
    for c_name, attr in nominal_attrs.items():
        c = as_components(n, c_name)
        ext_i = c.extendables.intersection(c.active_assets)
        periodic_cost = c.periodized_cost.sel(name=ext_i)
        if periodic_cost.size == 0:
            continue
        active = c.da.active.sel(name=ext_i)
        if n._multi_invest:
            by_period = active.groupby("period").any("snapshot")
            weight = (by_period * period_weight).sum("period")
        else:
            weight = active.any(dim="snapshot")
        nominal = c.da[attr].sel(name=ext_i)
        terms.append((weight * periodic_cost * nominal).sum(dim=["name"]))
    return sum(terms)


def _set_objective_constant(n: Network, include_objective_constant: bool) -> None:
    """Store the capex of built capacity and, on request, take it off the objective.

    The constant is the capex of the nominal capacity extendable components
    already have. With `include_objective_constant`, a fixed variable
    `objective_constant` carries it and the objective subtracts it.
    """
    n._objective_constant = 0.0
    if not include_objective_constant:
        return
    constant = _built_capex(n)
    stochastic = "scenario" in getattr(constant, "dims", ())
    if stochastic:
        weight = xr.DataArray(
            n.scenario_weightings["weight"].to_numpy(),
            coords={"scenario": n.scenarios},
            dims="scenario",
        )
        n._objective_constant = float((constant * weight).sum("scenario"))
    else:
        n._objective_constant = float(constant)
    if not np.any(constant):
        return
    m = n.model
    variable = m.add_variables(
        constant, constant, name="objective_constant", scaling=m.objective.scaling
    )
    term = (variable * weight).sum("scenario") if stochastic else variable
    m.add_objective(
        m.objective.expression - term,
        overwrite=True,
        scaling=m.objective.scaling,
    )


def create_spec_model(
    n: Network,
    sns: pd.Index,
    *,
    multi_investment_periods: bool,
    transmission_losses: bool | int | dict,
    linearized_unit_commitment: bool,
    include_objective_constant: bool,
    committable_big_m: float | None,
    meshed_thresholds: Sequence[int] | None,
    piecewise_options: Sequence[PiecewiseOptions],
    cycle_basis_method: str,
    objective_scaling: float,
    branch_outages: pd.MultiIndex | None,
    overrides: Sequence[Override],
    include_expressions: bool,
    model_kwargs: dict[str, Any],
) -> Model:
    """Build `n.model` from the spec, the body of `n.optimize.create_model` with `formulation='spec'`."""
    from pypsa.optimization.window import SnapshotWindow  # noqa: PLC0415

    _warn_meshed_thresholds(meshed_thresholds, model_kwargs)
    _check_snapshot_index()
    model_kwargs = {"force_dim_names": True, "sparse": True, **model_kwargs}
    window = SnapshotWindow.build(n, sns, "flat")
    n._optimize_window = window
    sns = window.model_index
    n._model = build_model(
        n,
        window.network_index,
        sns,
        linearized_unit_commitment=linearized_unit_commitment,
        model_kwargs=model_kwargs,
        multi_invest=multi_investment_periods,
        transmission_losses=_normalize_transmission_losses(transmission_losses),
        committable_big_m=committable_big_m,
        cycle_basis_method=cycle_basis_method,
        branch_outages=branch_outages,
        piecewise_options=piecewise_options,
        overrides=overrides,
        objective_scaling=objective_scaling,
        include_expressions=include_expressions,
    )
    define_nominal_constraints_per_bus_carrier(n, sns)
    n.model.parameters = n.model.parameters.assign(snapshots=sns)
    _set_objective_constant(n, include_objective_constant)
    return n.model
