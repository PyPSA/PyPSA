# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build optimisation problems from PyPSA networks with Linopy."""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from linopy.constants import BREAKPOINT_DIM, LP_PIECE_DIM, PWL_LINK_DIM, SEGMENT_DIM
from linopy.solvers import available_solvers
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from pypsa._future import future_flag
from pypsa._options import options
from pypsa._resolve import _table
from pypsa.common import as_index
from pypsa.components.array import _from_xarray
from pypsa.components.common import as_components
from pypsa.components.components import Components
from pypsa.components.groups import Group, duals
from pypsa.components.types import component_types_df
from pypsa.consistency import (
    OPTIMIZE_STRICT_CHECKS,
    check_big_m_exceeded,
)
from pypsa.descriptors import nominal_attrs
from pypsa.guards import _assert_data_integrity
from pypsa.optimization._removed import removed_names
from pypsa.optimization.abstract import OptimizationAbstractMixin
from pypsa.optimization.common import (  # noqa: F401
    _set_dynamic_data,
    cost_variables,
    linear_cost_types,
)
from pypsa.optimization.expressions import StatisticExpressionsAccessor
from pypsa.optimization.flow_based import (
    NET_POSITION,
    flow_based_net_position,
)
from pypsa.optimization.global_constraints import (
    define_nominal_constraints_per_bus_carrier,
)
from pypsa.optimization.overrides import Overrides
from pypsa.optimization.piecewise import PiecewiseOptions
from pypsa.optimization.spec import build_model
from pypsa.optimization.spec.layers import build_spec
from pypsa.optimization.spec.naming import TABLE, owner, split_name, table_of
from pypsa.optimization.window import SnapshotWindow

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from linopy import Model
    from linopy.constraints import Constraint
    from mathspec.spec import Spec

    from pypsa import Network, SubNetwork
    from pypsa.components import Links, Processes
    from pypsa.optimization.spec import Override
logger = logging.getLogger(__name__)

#: The duals the built model writes to another attribute than `mu_<name>`, the constraint name without its table.
DUAL_ATTRS = {
    "buses_nodal_balance": "marginal_price",
    "global_constraints_upper": "mu",
    "global_constraints_lower": "mu",
    "global_constraints_equal": "mu",
}


def _apply_delay_shift(
    port_df: pd.DataFrame,
    c: Links | Processes,
    delay_col: str,
    cyclic_col: str,
    sns: pd.Index,
    n: Network,
) -> None:
    """Time-shift port_df values in-place for delayed components."""
    static = c.static
    if delay_col not in static.columns:
        return
    delayed = static[static[delay_col] > 0]
    if delayed.empty:
        return
    if cyclic_col in static.columns:
        grp_cols = [delay_col, cyclic_col]
    else:
        delayed = delayed.assign(_cyclic=True)
        grp_cols = [delay_col, "_cyclic"]
    delay_weightings = n.snapshot_weightings.generators.loc[sns]
    for (d, cyc), grp in delayed.groupby(grp_cols):
        cols = grp.index
        src_pos, valid = c.get_delay_source_indexer(
            sns,
            delay_weightings,
            int(d),
            bool(cyc),
        )
        delayed_values = port_df[cols].to_numpy()[src_pos, :]
        delayed_values[~valid, :] = 0.0
        port_df[cols] = delayed_values


def _resolve_include_objective_constant(value: bool | None) -> bool:
    """Resolve include_objective_constant from explicit value or future flag."""
    if value is None:
        return not future_flag("exclude_objective_constant")
    return value


def _piecewise_options(
    piecewise_options: list[PiecewiseOptions | dict] | None,
) -> list[PiecewiseOptions]:
    """Return the piecewise options as `PiecewiseOptions`, each once."""
    opts = [
        PiecewiseOptions(**opt) if isinstance(opt, dict) else opt
        for opt in (piecewise_options or [])
    ]
    return list(dict.fromkeys(opts))


#: The variables that share out a commitment decision between strict and relaxed units.
_COMMITMENT_PART = re.compile(r"(status|start_up|shut_down)_(strict|linearized)")
#: The folder of the package, whose frames a warning skips to point at the caller.
_PACKAGE = Path(__file__).parents[1]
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
            stacklevel=3,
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
            "`meshed_thresholds` and `meshed_threshold` have no effect and will "
            "be removed in PyPSA 2.0. The model is built sparse, so the nodal "
            "balance is no longer split by how meshed a bus is.",
            FutureWarning,
            stacklevel=3,
        )


def _warn_linearized_unit_commitment(linearized_unit_commitment: bool) -> None:
    """Warn that `linearized_unit_commitment` is deprecated."""
    if linearized_unit_commitment:
        warnings.warn(
            "`linearized_unit_commitment` is deprecated and will be removed in "
            "a future release. Set the attribute `committable_linearized=True` "
            "on the committable components to relax instead.",
            FutureWarning,
            skip_file_prefixes=(str(_PACKAGE),),
        )


def _check_snapshot_index() -> None:
    """Refuse an unknown `model_snapshot_index` option, and warn that `"flat"` has no effect."""
    snapshot_index = options.optimization.model_snapshot_index
    if snapshot_index not in ("auto", "flat"):
        msg = (
            f"Invalid snapshot representation {snapshot_index!r}. Multi-period "
            "models are always built over a flat `snapshot` dimension. Set "
            "`pypsa.options.optimization.model_snapshot_index` to 'auto'."
        )
        raise ValueError(msg)
    if snapshot_index == "flat":
        warnings.warn(
            "`pypsa.options.optimization.model_snapshot_index` has no effect "
            "and will be removed in PyPSA 2.0. Multi-period models are always "
            "built over a flat `snapshot` dimension.",
            FutureWarning,
            stacklevel=3,
        )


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


def _custom_owner(constraint: Constraint) -> str | None:
    """Return the list name of the component a custom constraint `<list_name>_<name>` over `name` belongs to."""
    owned = split_name(constraint.name)
    if (
        owned is None
        or owned[0] == "global_constraints"
        or "name" not in constraint.dims
    ):
        return None
    return owned[0]


def _groups_of(constraint: Constraint, groups: Collection[str]) -> set[str]:
    """Return the user groups among *groups* a constraint spans: by their dim, or by `name` under their prefix."""
    found = set(constraint.dims) & set(groups)
    if "name" in constraint.dims and (table := owner(constraint.name, groups)):
        found.add(table)
    return found


class OptimizationAccessor(OptimizationAbstractMixin):
    """Optimization accessor for building and solving models using linopy.

    <!-- md:guide network-optimization.md -->
    """

    def __init__(self, n: Network) -> None:
        """Initialize the optimization accessor."""
        self._n = n
        self.expressions = StatisticExpressionsAccessor(self._n)
        self.overrides = Overrides(self._n)
        """
        Network [stored overrides][pypsa.optimization.overrides.Overrides], which every build applies to the formulation.
        """

    @property
    def _window(self) -> SnapshotWindow:
        """Snapshot window of the live model build.

        Maps between `n.snapshots` and the labels of the model's `snapshot`
        dimension. Available from `create_model` onwards.
        """
        window = self._n._snapshot_window
        if window is None:
            msg = "No model has been built yet; call `n.optimize.create_model` first."
            raise AttributeError(msg)
        return window

    def __call__(
        self,
        snapshots: Sequence | None = None,
        multi_investment_periods: bool = False,
        transmission_losses: bool | int | dict = False,
        linearized_unit_commitment: bool = False,
        model_kwargs: dict | None = None,
        extra_functionality: Callable | None = None,
        assign_all_duals: bool = False,
        solver_name: str | None = None,
        solver_options: dict | None = None,
        log_to_console: bool | None = None,
        compute_infeasibilities: bool = False,
        include_objective_constant: bool | None = None,
        committable_big_m: float | None = None,
        meshed_thresholds: Sequence[int] | None = None,
        piecewise_options: list[PiecewiseOptions | dict] | None = None,
        cycle_basis_method: str = "bfs-refined",
        objective_scaling: float = 1.0,
        consistency_check: bool = True,
        *,
        overrides: Sequence[Override] | None = None,
        include_expressions: bool = False,
        **kwargs: Any,
    ) -> tuple[str, str]:
        """Optimize the pypsa network using linopy.

        Parameters
        ----------
        snapshots : list or index slice
            A list of snapshots to optimise, must be a subset of
            n.snapshots, defaults to n.snapshots
        multi_investment_periods : bool, default False
            Whether to optimise as a single investment period or to optimise in multiple
            investment periods. Then, snapshots should be a `pd.MultiIndex`.
        transmission_losses : bool | int | dict, default False
            Include piecewise linear approximation of transmission losses for
            passive branches:

            - ``True``: secant-based approximation with default tolerances
            - ``int``: *(deprecated)* tangent-based with that many segments
            - ``dict``: explicit config with key ``mode`` ("secants" or
              "tangents") and mode-specific options. Secant options:
              ``atol`` (default 1), ``rtol`` (default 0.1),
              ``max_segments`` (default 20). Tangent options: ``segments``
              (required).

            See `https://go.pypsa.org/transmission-losses` for details.
        linearized_unit_commitment : bool, default False
            *(deprecated)* Whether to relax the unit commitment of every
            committable component. Set the attribute `committable_linearized`
            on the components to relax instead.
        model_kwargs : dict, optional
            Keyword arguments used by `linopy.Model`, such as `solver_dir`.
            Defaults to module wide option (default: {}). See
            `https://go.pypsa.org/options-params` for more information.
        extra_functionality : callable
            This function must take two arguments
            `extra_functionality(n, snapshots)` and is called after
            the model building is complete, but before it is sent to the
            solver. It allows the user to
            add/change constraints and add/change the objective function.
        assign_all_duals : bool, default False
            Whether to assign all dual values or only those that already
            have a designated place in the network.
        solver_name : str, optional
            Name of the solver to use. Defaults to module wide option
            (default: 'highs'). See `https://go.pypsa.org/options-params` for more
            information.
        solver_options : dict, optional
            Keyword arguments used by the solver. Can also be passed via `**kwargs`.
            Defaults to module wide option (default: {}). See
            `https://go.pypsa.org/options-params` for more information.
        log_to_console : bool, optional
            Whether the solver prints its progress to the console. Passed as a
            solver option to linopy's `Model.solve()` method. When None,
            solver default behavior is used. Note: not all solvers support
            this option (e.g. HiGHS does, CPLEX does not). See
            `https://go.pypsa.org/options-params` for more information.
        compute_infeasibilities : bool, default False
            Whether to compute and print Irreducible Inconsistent Subsystem (IIS) in case
            of an infeasible solution. Requires Gurobi.
        include_objective_constant : bool | None, default None
            Whether to include the objective constant (capital costs of existing
            infrastructure) as a variable in the objective function. Setting to False
            improves LP numerical conditioning. If None, follows
            `pypsa.options.future.exclude_objective_constant`.
        committable_big_m : float | None, default None
            Big-M value for committable+extendable constraints. If None, PyPSA infers
            a scale from the network (e.g. peak load). Otherwise this numeric bound
            is used when no component-specific limit (p_nom_max) is available.
        meshed_thresholds : Sequence[int] | None, default: None
            Deprecated and without effect. The model is built sparse, so one
            nodal balance holds every bus without padding its rows.
        piecewise_options : list[PiecewiseOptions | dict], optional
            Options to override defaults in piecewise constraint formulation.
            Each operator is interpreted as ``y operator f(x)``. One option
            per component and attribute applies to all its units; the
            ``name`` filter and ``method='sos2'`` are not supported.
        cycle_basis_method : str, default "bfs-refined"
            Method used to construct the cycle basis for the Kirchhoff voltage
            law constraints, either ``"bfs-refined"`` or ``"paton"``. The
            default ``"bfs-refined"`` yields sparser constraints.
        objective_scaling : float, default 1.0
            Factor applied to all objective coefficients in the solver. The
            objective value and duals are reported in original units. Column
            and row factors are set via `Bus.scaling` and
            `GlobalConstraint.scaling`.
        consistency_check : bool, default True
            Whether to run the consistency check before building the model.
        overrides : list[Override], optional
            Changes to the optimisation problem, see `n.optimize.create_model`.
        include_expressions : bool, default False
            Whether to build the named expressions, see `n.optimize.create_model`.
        **kwargs:
            Keyword argument used by `linopy.Model.solve`, such as `solver_name`,
            `problem_fn` or solver options directly passed to the solver.

        Returns
        -------
        status : str
            The status of the optimization, either "ok" or one of the codes listed
            in [linopy.constants.SolverStatus](https://linopy.readthedocs.io/en/latest/generated/linopy.constants.SolverStatus.html)
        condition : str
            The termination condition of the optimization, either
            "optimal" or one of the codes listed in
            [linopy.constants.TerminationCondition](https://linopy.readthedocs.io/en/latest/generated/linopy.constants.TerminationCondition.html)

        Examples
        --------
        Remove a constraint for this call and read an expression of the spec:

        >>> n = pypsa.Network()
        >>> n.add("Bus", "bus")
        >>> n.add("Generator", "gas", bus="bus", p_nom=10, marginal_cost=50)
        >>> n.add("Load", "load", bus="bus", p_set=5)
        >>> no_upper = {"constraints": {"generators_p_upper": None}}
        >>> n.optimize(overrides=[no_upper], include_expressions=True, log_to_console=False)
        ('ok', 'optimal')
        >>> float(n.model.expressions["total_cost"].solution)
        250.0

        """
        # Handle default parameters from options
        if model_kwargs is None:
            model_kwargs = options.params.optimize.model_kwargs.copy()
        if solver_name is None:
            solver_name = options.params.optimize.solver_name
        if solver_options is None:
            solver_options = options.params.optimize.solver_options.copy()
        if log_to_console is None:
            log_to_console = options.params.optimize.log_to_console

        include_objective_constant = _resolve_include_objective_constant(
            include_objective_constant
        )

        n = self._n
        n._multi_invest = int(multi_investment_periods)

        if consistency_check:
            n.consistency_check(strict=OPTIMIZE_STRICT_CHECKS)
        m = n.optimize.create_model(
            snapshots,
            multi_investment_periods,
            transmission_losses,
            linearized_unit_commitment,
            consistency_check=False,
            include_objective_constant=include_objective_constant,
            committable_big_m=committable_big_m,
            meshed_thresholds=meshed_thresholds,
            piecewise_options=piecewise_options,
            overrides=overrides,
            cycle_basis_method=cycle_basis_method,
            objective_scaling=objective_scaling,
            include_expressions=include_expressions,
            **model_kwargs,
        )
        if extra_functionality:
            extra_functionality(n, self._window.model_index)
        if log_to_console is not None:
            kwargs["log_to_console"] = log_to_console
        status, condition = m.solve(
            solver_name=solver_name,
            **solver_options,
            **kwargs,
        )

        if status == "ok":
            n.optimize.assign_solution()
            n.optimize.assign_duals(assign_all_duals)
            n.optimize.post_processing()

        if (
            condition == "infeasible"
            and compute_infeasibilities
            and "gurobi" in available_solvers
        ):
            logger.info(n.model.format_infeasibilities())

        return status, condition

    def create_model(
        self,
        snapshots: Sequence | None = None,
        multi_investment_periods: bool = False,
        transmission_losses: int | dict | bool = False,
        linearized_unit_commitment: bool = False,
        consistency_check: bool = True,
        include_objective_constant: bool | None = None,
        committable_big_m: float | None = None,
        meshed_thresholds: Sequence[int] | None = None,
        piecewise_options: list[PiecewiseOptions | dict] | None = None,
        cycle_basis_method: str = "bfs-refined",
        objective_scaling: float = 1.0,
        *,
        branch_outages: pd.MultiIndex | None = None,
        overrides: Sequence[Override] | None = None,
        include_expressions: bool = False,
        **kwargs: Any,
    ) -> Model:
        """Create a linopy.Model instance from a pypsa network.

        The model is stored at `n.model`.

        Parameters
        ----------
        snapshots : list or index slice
            A list of snapshots to optimise, must be a subset of
            n.snapshots, defaults to n.snapshots
        multi_investment_periods : bool, default: False
            Whether to optimise as a single investment period or to optimize in multiple
            investment periods. Then, snapshots should be a `pd.MultiIndex`.
        transmission_losses : bool | int | dict, default False
            Include piecewise linear approximation of transmission losses for
            passive branches:
            - ``True``: secant-based approximation with default tolerances
            - ``int``: *(deprecated)* tangent-based with that many segments
            - ``dict``: explicit config with key ``mode`` ("secants" or
              "tangents") and mode-specific options. Secant options:
              ``atol`` (default 1), ``rtol`` (default 0.1),
              ``max_segments`` (default 20). Tangent options: ``segments``
              (required).

            See `https://go.pypsa.org/transmission-losses` for details.
        linearized_unit_commitment : bool, default: False
            *(deprecated)* Whether to relax the unit commitment of every
            committable component. Set the attribute `committable_linearized`
            on the components to relax instead.
        consistency_check : bool, default: True
            Whether to run the consistency check before building the model.
        include_objective_constant : bool | None, default: None
            Whether to include the objective constant (capital costs of existing
            infrastructure) as a variable in the objective function. Setting to False
            improves LP numerical conditioning. If None, follows
            `pypsa.options.future.exclude_objective_constant`.
        committable_big_m : float | None, default: None
            Big-M value for committable+extendable constraints. If None, PyPSA infers
            a scale from the network (e.g. peak load). Otherwise this numeric bound
            is used when no component-specific limit (p_nom_max) is available.
        meshed_thresholds : Sequence[int] | None, default: None
            Deprecated and without effect. The model is built sparse, so one
            nodal balance holds every bus without padding its rows.
        piecewise_options : list[PiecewiseOptions | dict], optional
            Options to override defaults in piecewise constraint formulation.
            Each operator is interpreted as ``y operator f(x)``. One option
            per component and attribute applies to all its units; the
            ``name`` filter and ``method='sos2'`` are not supported.
        cycle_basis_method : str, default "bfs-refined"
            Method used to construct the cycle basis for the Kirchhoff voltage
            law constraints, either ``"bfs-refined"`` or ``"paton"``. The
            default ``"bfs-refined"`` yields sparser constraints.
        objective_scaling : float, default 1.0
            Factor applied to all objective coefficients in the solver. The
            objective value and duals are reported in original units. Column
            and row factors are set via `Bus.scaling` and
            `GlobalConstraint.scaling`.
        branch_outages : pandas.MultiIndex, optional
            Passive branches, as (component, name), whose outage the flows must
            survive. Set by `optimize_security_constrained`.
        overrides : list[Override], optional
            Changes to the optimisation problem, each a YAML file, YAML text or
            mapping written as a `mathspec.override` patch over the spec of
            `pypsa.optimization.spec.spec()`. They apply in turn, after the
            composites and the stored overrides of `n.optimize.overrides`, so a
            later one wins. A patch edits, removes (``null``) or adds entries
            under their spec keys, which are their names in the model. They
            apply to this call only. A `Path`, or a `str` that names an existing
            file, is read as a file; any other `str` is read as YAML text.
            `n.optimize.spec()` returns the specification they give.
        include_expressions : bool, default False
            Whether to add the named expressions of the specification that
            hold a variable term and read no dual to `n.model.expressions`,
            with the dims of the variables they read. Read one after the
            solve as `n.model.expressions[name].solution`.
        **kwargs:
            Keyword arguments used by `linopy.Model()`, such as `solver_dir`.
            They extend and override `options.params.optimize.model_kwargs`.
            The model is always built sparse.

        Returns
        -------
        linopy.model

        Examples
        --------
        >>> n = pypsa.Network()
        >>> n.add("Bus", "bus")
        >>> n.add("Generator", "gas", bus="bus", p_nom=10, marginal_cost=50)
        >>> no_upper = {"constraints": {"generators_p_upper": None}}
        >>> m = n.optimize.create_model(overrides=[no_upper], include_expressions=True)
        >>> list(m.constraints)
        ['buses_nodal_balance', 'generators_p_lower']
        >>> "total_cost" in m.expressions
        True

        """
        n = self._n
        sns = as_index(n, snapshots, "snapshots")
        n._multi_invest = int(multi_investment_periods)
        n._committable_big_m = committable_big_m
        piecewise_opts = _piecewise_options(piecewise_options)
        _warn_linearized_unit_commitment(linearized_unit_commitment)

        if consistency_check:
            n.consistency_check()

        include_objective_constant = _resolve_include_objective_constant(
            include_objective_constant
        )

        _warn_meshed_thresholds(meshed_thresholds, kwargs)
        _check_snapshot_index()
        kwargs = {
            "force_dim_names": True,
            "sparse": True,
            **options.params.optimize.model_kwargs,
            **kwargs,
        }
        window = SnapshotWindow.build(n, sns)
        n._optimize_window = window
        sns = window.model_index
        n._model = build_model(
            n,
            window.network_index,
            sns,
            linearized_unit_commitment=bool(linearized_unit_commitment),
            model_kwargs=kwargs,
            multi_invest=bool(multi_investment_periods),
            transmission_losses=_normalize_transmission_losses(transmission_losses),
            committable_big_m=committable_big_m,
            cycle_basis_method=cycle_basis_method,
            branch_outages=branch_outages,
            piecewise_options=piecewise_opts,
            overrides=overrides or (),
            objective_scaling=objective_scaling,
            include_expressions=include_expressions,
        )
        define_nominal_constraints_per_bus_carrier(n, sns)
        n.model.parameters = n.model.parameters.assign(snapshots=sns)
        _set_objective_constant(n, include_objective_constant)

        return n.model

    def spec(
        self,
        *,
        overrides: Sequence[Override] | None = None,
        linearized_unit_commitment: bool = False,
        piecewise_options: list[PiecewiseOptions | dict] | None = None,
    ) -> Spec:
        """Return the specification that `n.optimize()` builds the model from.

        It is the default specification with, in turn, the piecewise options,
        the user groups of `n.groups`, the composite types, the stored
        overrides of `n.optimize.overrides` and then *overrides* applied. The arguments mean what they mean in
        `n.optimize()`, and their defaults are the same.

        Parameters
        ----------
        overrides : list[Override], optional
            Changes to the optimisation problem, see `n.optimize.create_model`.
        linearized_unit_commitment : bool, default False
            *(deprecated)* Has no effect: the specification is the same with
            and without it.
        piecewise_options : list[PiecewiseOptions | dict], optional
            Options of the piecewise constraint formulation, see
            `n.optimize.create_model`. None, the default, lays no options
            over the specification, as in `n.optimize()`.

        Returns
        -------
        mathspec.spec.Spec
            The specification. Each kind of entry, as `constraints`,
            `variables` or `expressions`, maps keys to entries;
            `to_dict()` and `to_yaml()` write it out.

        Raises
        ------
        mathspec.errors.LanguageError
            An override or a composite type does not fit the specification,
            as when it removes an entry that does not exist.

        Examples
        --------
        List the keys of one kind:

        >>> list(n.optimize.spec().constraints)  # doctest: +ELLIPSIS
        ['buses_nodal_balance', ...]

        Show one entry as the build reads it:

        >>> n.optimize.spec().constraints["buses_nodal_balance"]  # doctest: +ELLIPSIS
        ConstraintSpec(dims=('bus', 'scenario', 'snapshot'), ...)

        An override that removes an entry:

        >>> s = n.optimize.spec(
        ...     overrides=[{"constraints": {"generators_p_upper": None}}]
        ... )
        >>> "generators_p_upper" in s.constraints
        False

        """
        _warn_linearized_unit_commitment(linearized_unit_commitment)
        return build_spec(
            self._n,
            _piecewise_options(piecewise_options),
            overrides or (),
        )[0]

    def solve_model(
        self,
        extra_functionality: Callable | None = None,
        solver_name: str | None = None,
        solver_options: dict | None = None,
        log_to_console: bool | None = None,
        assign_all_duals: bool = False,
        **kwargs: Any,
    ) -> tuple[str, str]:
        """Solve an already created model and assign its solution to the network.

        Scaling factors are fixed when the model is created, see the
        `objective_scaling` argument of `create_model`.

        Parameters
        ----------
        extra_functionality : callable
            This function must take two arguments
            `extra_functionality(n, snapshots)` and is called after
            the model building is complete, but before it is sent to the
            solver. It allows the user to
            add/change constraints and add/change the objective function.
        solver_name : str | None, default=None
            Name of the solver to use. Defaults to module wide option
            (default: 'highs'). See `https://go.pypsa.org/options-params` for more
            information.
        solver_options : dict | None, default=None
            Keyword arguments used by the solver. Defaults to module wide option
            (default: {}). Can also be passed via `**kwargs`. See
            `https://go.pypsa.org/options-params` for more information.
        log_to_console : bool, optional
            Whether the solver prints its progress to the console. Passed as a
            solver option to linopy's `Model.solve()` method. When None,
            solver default behavior is used. Note: not all solvers support
            this option (e.g. HiGHS does, CPLEX does not). See
            `https://go.pypsa.org/options-params` for more information.
        assign_all_duals : bool, default False
            Whether to assign all dual values or only those that already
            have a designated place in the network.
        **kwargs:
            Keyword argument used by `linopy.Model.solve`, such as `solver_name`,
            `problem_fn` or solver options directly passed to the solver.

        Returns
        -------
        status : str
            The status of the optimization, either "ok" or one of the
            codes listed in
            [linopy.constants.SolverStatus](https://linopy.readthedocs.io/en/latest/generated/linopy.constants.SolverStatus.html)
        condition : str
            The termination condition of the optimization, either
            "optimal" or one of the codes listed in
            [linopy.constants.TerminationCondition](https://linopy.readthedocs.io/en/latest/generated/linopy.constants.TerminationCondition.html)

        """
        # Handle default parameters from options
        if solver_options is None:
            solver_options = options.params.optimize.solver_options.copy()
        if solver_name is None:
            solver_name = options.params.optimize.solver_name
        if log_to_console is None:
            log_to_console = options.params.optimize.log_to_console

        n = self._n
        if extra_functionality:
            extra_functionality(n, self._window.model_index)
        m = n.model
        if log_to_console is not None:
            kwargs["log_to_console"] = log_to_console
        status, condition = m.solve(
            solver_name=solver_name,
            **solver_options,
            **kwargs,
        )

        if status == "ok":
            self._n.optimize.assign_solution()
            self._n.optimize.assign_duals(assign_all_duals)
            self._n.optimize.post_processing()

        # Optional runtime verification
        if options.debug.runtime_verification:
            _assert_data_integrity(self._n)

        return status, condition

    def assign_solution(self) -> None:
        """Map solution to network components."""
        n = self._n
        m = n.model
        sns = self._window.network_index

        if not n.c.transformers.empty:
            setpoint = n.get_switchable_as_dense("Transformer", "phase_shift", sns)
            _set_dynamic_data(n, "Transformer", "phase_shift_opt", setpoint)

        for name, variable in m.variables.items():
            sol = variable.solution
            if name == "objective_constant":
                continue

            # Skip auxiliary CVaR variables
            if name == "cvar" or name.startswith("cvar_"):
                continue
            # The flow-based net position is written in `post_processing`
            if name == NET_POSITION:
                continue
            if any(
                i in variable.dims
                for i in [BREAKPOINT_DIM, SEGMENT_DIM, LP_PIECE_DIM, PWL_LINK_DIM]
            ):
                continue

            owned = split_name(name)
            if owned is None:
                logger.info(
                    "The variable '%s' could not be mapped to the network component because its name has no component prefix.",
                    name,
                )
                continue

            _c_name, attr = owned
            if part := _COMMITMENT_PART.fullmatch(attr):
                attr = part[1]

            # Skip auxiliary McCormick linearization variables
            if attr in ("maintenance_capacity", "maintenance_status"):
                continue

            if not hasattr(n.c, _c_name):
                # Custom variables might correspond to a designated component
                logger.info(
                    "The variable '%s' could not be mapped to the network component because the component '%s' does not exist.",
                    name,
                    _c_name,
                )
                continue
            c = n.c[_c_name]
            rows = c._piecewise_attrs
            pw_schema = rows[(rows.aux_variable == attr) & ~rows.per_port].squeeze()
            if pw_schema.empty and attr.endswith("_piecewise"):
                # We deal with these variables below when processing the `p` attr.
                continue
            # Piecewise variables are auxiliary and need to be processed before being passed back as a solution.
            if not pw_schema.empty:
                x_var = m.variables[c._piecewise_x_var(pw_schema.y)]
                sol = sol / x_var.solution
                if "snapshot" in sol.dims:
                    attr += "_opt"

            df = _from_xarray(sol, c)

            if "snapshot" in sol.dims:
                if c.name in n.passive_branch_components and attr == "s":
                    _set_dynamic_data(n, c.name, "p0", df)
                    _set_dynamic_data(n, c.name, "p1", -df)

                elif c.name == "Transformer" and attr == "phase_shift":
                    _set_dynamic_data(n, c.name, "phase_shift_opt", df)

                elif c.name in ("Link", "Process") and attr == "p":
                    _set_dynamic_data(n, c.name, "p", df)
                    if c.name == "Link":
                        _set_dynamic_data(n, c.name, "p0", df)
                        ports = ["1"] + c.additional_ports
                    elif c.name == "Process":
                        ports = c.ports

                    for i in ports:
                        i_suffix = c._port_suffix(i)
                        eff_attr = c._port_coefficient_attr(i)
                        eff = n.get_switchable_as_dense(c.name, eff_attr, sns)
                        port_df = -df * eff
                        if c.has_piecewise(eff_attr):
                            pw = m.variables[c._piecewise_aux_var(eff_attr)]
                            df_piecewise = _from_xarray(
                                pw.solution.sel(port=int(i), drop=True), c
                            )
                            port_df.update(-df_piecewise)
                        _apply_delay_shift(
                            port_df,
                            c,
                            f"delay{i_suffix}",
                            f"cyclic_delay{i_suffix}",
                            sns,
                            n,
                        )
                        _set_dynamic_data(n, c.name, f"p{i}", port_df)
                        c.dynamic[f"p{i}"].loc[
                            sns, c.static.index[c.static[f"bus{i}"] == ""]
                        ] = float(c.defaults.loc[f"p{i}", "default"])

                else:
                    _set_dynamic_data(n, c.name, attr, df)
            else:
                c.static.update(
                    df.replace(-0.0, 0.0).rename(attr + "_opt"), overwrite=True
                )

        # If nominal capacity was no variable set optimal value to nominal
        for c_name, attr in nominal_attrs.items():
            c = n.components[c_name]
            fix_i = c.fixed
            if n.has_scenarios:
                fix_i = pd.MultiIndex.from_product([n.scenarios, fix_i])
            if not fix_i.empty:
                c.static.loc[fix_i, f"{attr}_opt"] = c.static.loc[fix_i, attr]

        # Recalculate storageunit net dispatch
        storage_units = n.c.storage_units
        if not storage_units.empty:
            for attr in ("p_dispatch", "p_store"):
                if storage_units.dynamic[attr].empty:
                    _set_dynamic_data(n, "StorageUnit", attr, pd.DataFrame(index=sns))
            storage_units.dynamic["p"] = (
                storage_units.dynamic["p_dispatch"] - storage_units.dynamic["p_store"]
            )

        # Split store net dispatch by sign where charging and discharging net out
        stores = n.c.stores
        if not stores.empty:
            split = stores.split_dispatch(cycles=False).to_series()
            p, p_store = stores.dynamic["p"], stores.dynamic["p_store"]
            single = p.columns.intersection(split.index[~split])
            p_store.loc[:, single] = -p[single].clip(upper=0)
            stores.dynamic["p_dispatch"] = p + p_store

        n._objective = m.objective.value

    def _assign_table_dual(
        self,
        constraint: Constraint,
        assign_all_duals: bool,
        written: set[tuple[str, str]],
    ) -> bool:
        """Write the dual of a constraint over the rows of one table to that table.

        The table is a user group, a built-in group or a component. A custom
        constraint `<list_name>_<name>` over `name` is over the rows of the
        component. The dual
        is the attribute `mu_<constraint name>`, the name without the prefix
        `<table>_`, or the one `DUAL_ATTRS` names: static, or dynamic for a
        constraint over snapshots. A user group and the attributes of
        `DUAL_ATTRS` always take it. A component takes it with
        `assign_all_duals`, or where it declares or has the attribute. Constraints
        that share an attribute fill in each other's rows of it. A dual over a
        dim besides the rows, `scenario` and `snapshot` has no place in the
        table and is not written.

        Returns
        -------
        bool
            Whether the dual was written.

        """
        n = self._n
        dim = constraint.attrs.get(TABLE)
        name = table_of(dim) if dim else _custom_owner(constraint)
        if name is None or name not in {
            *n.groups._user_names,
            *component_types_df.index,
            *component_types_df.list_name,
        }:
            return False
        c = _table(n, name)
        attr = DUAL_ATTRS.get(
            constraint.name, "mu_" + constraint.name.removeprefix(f"{c.list_name}_")
        )
        designated = (
            constraint.name in DUAL_ATTRS
            or isinstance(c, Group)
            or attr in c.static
            or (isinstance(c, Components) and attr in c.defaults.index)
        )
        if not (assign_all_duals or designated):
            return False
        dual = constraint.dual
        if dim in dual.dims:
            dual = dual.rename({dim: "name"})
        if not set(dual.dims) <= {"name", "scenario", "snapshot"}:
            return False
        values = _from_xarray(dual, c)
        if "snapshot" in dual.dims:
            _set_dynamic_data(n, c, attr, values)
        else:
            values = values.reindex(c.static.index)
            if (name, attr) in written:
                values = values.combine_first(c.static[attr])
            c.static[attr] = values
        written.add((name, attr))
        return True

    def _assign_global_dual(self, constraint: Constraint) -> bool:
        """Write the dual of a custom constraint `global_constraints_<label>` without a table to the global constraint `<label>`.

        A constraint without dims adds the row `<label>` with its dual as
        `mu`, one over snapshots the dynamic attribute `mu_<label>`.

        Returns
        -------
        bool
            Whether the dual was written.

        Raises
        ------
        NotImplementedError
            The network has scenarios.

        """
        owned = split_name(constraint.name)
        if owned is None or owned[0] != "global_constraints":
            return False
        c = self._n.c.global_constraints
        if c.has_scenarios:
            msg = (
                "Dual values for custom constraints with scenarios are not "
                "yet supported for stochastic optimization."
            )
            raise NotImplementedError(msg)
        dual = constraint.dual
        if "snapshot" in dual.dims:
            _set_dynamic_data(self._n, c.name, f"mu_{owned[1]}", _from_xarray(dual, c))
        else:
            c.static.loc[owned[1], "mu"] = dual.item()
        return True

    def _clear_group_duals(self) -> None:
        """Remove the duals an earlier solve wrote to the user groups, the dynamic ones over the snapshots of this build."""
        window = self._window.network_index
        for group in self._n.groups._user_groups():
            group.static.drop(columns=duals(group.static.columns), inplace=True)
            for attr in duals(group.dynamic):
                df = group.dynamic[attr]
                df.loc[df.index.isin(window)] = np.nan
                if df.isna().all().all():
                    del group.dynamic[attr]

    def assign_duals(self, assign_all_duals: bool = False) -> None:
        """Map dual values i.e. shadow prices to network components.

        A constraint goes by its dimensions: over the rows of one table,
        besides `scenario` and `snapshot`, it is written to that table as
        `mu_<constraint name>`, the name without the prefix `<table>_`, as
        `mu_p_upper` for `generators_p_upper`. `buses_nodal_balance` writes
        `marginal_price`, the global constraints by sense write `mu`. A user
        group always takes its dual, as `n.groups.ccl.static["mu_max"]` for
        the constraint `ccl_max` over `ccl`. With `assign_all_duals`, a custom
        constraint `global_constraints_<label>` without a table writes to the
        global constraint `<label>`.

        Parameters
        ----------
        assign_all_duals : bool, default False
            Whether to assign all dual values or only those that already
            have a designated place in the network.

        """
        m = self._n.model
        self._clear_group_duals()

        if all("dual" not in constraint for _, constraint in m.constraints.items()):
            logger.info("No shadow prices were assigned to the network.")
            return

        written: set[tuple[str, str]] = set()
        unassigned = []
        for name, constraint in m.constraints.items():
            if self._assign_table_dual(constraint, assign_all_duals, written):
                continue
            if (
                TABLE not in constraint.attrs
                and assign_all_duals
                and self._assign_global_dual(constraint)
            ):
                continue
            if grouped := _groups_of(constraint, self._n.groups._user_names):
                logger.warning(
                    "The shadow-prices of the constraint %s over the groups %s have no place in the network: a group takes those over its rows alone, besides `scenario` and `snapshot`.",
                    name,
                    sorted(grouped),
                )
            else:
                unassigned.append(name)

        if unassigned:
            logger.info(
                "The shadow-prices of the constraints %s were not assigned to the network.",
                ", ".join(unassigned),
            )

    def post_processing(self) -> None:
        """Post-process the optimized network.

        This calculates quantities derived from the optimized values such as
        power injection per bus and snapshot, voltage angle.
        """
        n = self._n
        sns = self._window.network_index

        check_big_m_exceeded(n)

        # correct prices with objective weightings
        objective = n.snapshot_weightings.objective
        if n._multi_invest:
            period_weighting = n.investment_period_weightings.objective
            objective = objective.mul(period_weighting, level=0, axis=0)
        weightings = objective.loc[sns]

        n.c.buses.dynamic.marginal_price.loc[sns] = (
            n.c.buses.dynamic.marginal_price.loc[sns].divide(weightings, axis=0)
        )

        # load
        if len(n.c.loads.static):
            _set_dynamic_data(
                n, "Load", "p", n.get_switchable_as_dense("Load", "p_set", sns)
            )

        # line losses
        if "lines_loss" in n.model.variables:
            losses = _from_xarray(n.model["lines_loss"].solution, n.c["Line"])
            n.c.lines.dynamic.p0 += losses / 2
            n.c.lines.dynamic.p1 += losses / 2

        # recalculate injection
        ca = [
            ("Generator", "p", "bus"),
            ("Store", "p", "bus"),
            ("Load", "p", "bus"),
            ("StorageUnit", "p", "bus"),
        ]
        for c in n.controllable_branch_components:
            ca.extend([(c, f"p{i}", f"bus{i}") for i in n.c[c].ports])

        def sign(c: str) -> int:
            return n.c[c].static.get("sign", -1)  # -1 is the sign for 'Link'

        n.c.buses.dynamic.p = (
            pd.concat(
                [
                    n.c[c]
                    .dynamic[attr]
                    .mul(sign(c))
                    .rename(columns=n.c[c].static[group], level="name")
                    for c, attr, group in ca
                ],
                axis=1,
            )
            .T.groupby(level=0)
            .sum()
            .T.reindex(columns=n.c.buses.static.index, fill_value=0.0)
        )

        if (net_position := flow_based_net_position(n)) is not None:
            _set_dynamic_data(n, "Bus", "net_position", net_position)

        if not n.has_scenarios:

            def v_ang_for_(sub: SubNetwork) -> pd.DataFrame:
                buses_i = sub.buses_o
                if len(buses_i) == 1:
                    return pd.DataFrame(
                        0.0, index=n.c.buses.dynamic.p.index, columns=buses_i
                    )
                sub.calculate_B_H(skip_pre=True)
                B = sub.B.tocsc()
                B.eliminate_zeros()
                _, labels = connected_components(B, directed=False)
                keep = np.ones(len(buses_i), dtype=bool)
                keep[np.unique(labels, return_index=True)[1]] = False
                p = n.c.buses.dynamic.p.reindex(columns=buses_i).to_numpy()
                theta = np.zeros_like(p)
                if keep.any():
                    lu = splu(B[keep][:, keep])
                    theta[:, keep] = lu.solve(p[:, keep].T).T
                return pd.DataFrame(theta, n.c.buses.dynamic.p.index, buses_i)

            # TODO: if multi investment optimization, the network topology is not the necessarily the same,
            # i.e. one has to iterate over the periods in order to get the correct angles.

            # Determine_network_topology is not necessarily called (only if KVL was assigned)
            has_passive_branches = any(
                not n.c[c].static.empty for c in n.passive_branch_components
            )
            if n.c.sub_networks.static.empty and has_passive_branches:
                n.determine_network_topology()

            # Calculate voltage angles (only needed for power flow)
            v_ang = pd.DataFrame(
                0.0, index=n.c.buses.dynamic.p.index, columns=n.c.buses.static.index
            )
            for sub in n.c.sub_networks.static.get("obj", []):
                angles = v_ang_for_(sub)
                v_ang[angles.columns] = angles
            n.c.buses.dynamic.v_ang = v_ang

    def fix_optimal_capacities(self) -> None:
        """Fix capacities of extendable assets to optimized capacities.

        Use this function when a capacity expansion optimization was
        already performed and a operational optimization should be done
        afterwards.
        """
        n = self._n
        for c, attr in nominal_attrs.items():
            c = n.components[c]
            ext_i = c.extendables.intersection(c.active_assets)
            ext_b = c.static.index.get_level_values("name").isin(ext_i)
            c.static.loc[ext_b, attr] = c.static.loc[ext_b, attr + "_opt"]
            c.static[attr + "_extendable"] = False

    def fix_optimal_dispatch(self) -> None:
        """Fix dispatch of all assets to optimized values.

        Use this function when the optimal dispatch should be used as an
        starting point for power flow calculation (`Network.pf`).
        """
        for c in self._n.one_port_components:
            self._n.components[c].dynamic.p_set = self._n.components[c].dynamic.p
        for c in self._n.controllable_branch_components:
            self._n.components[c].dynamic.p_set = self._n.components[c].dynamic.p0

    def add_load_shedding(
        self,
        suffix: str = " load shedding",
        buses: pd.Index | None = None,
        sign: float | pd.Series = 1e-3,
        marginal_cost: float | pd.Series = 1e2,
        p_nom: float | pd.Series = 1e9,
        carrier: str = "load",
    ) -> pd.Index:
        """Add load shedding in form of generators to all or a subset of buses.

        For more information on load shedding see
        http://journal.frontiersin.org/article/10.3389/fenrg.2015.00055/full

        Parameters
        ----------
        suffix : str, default: " load shedding"
            Suffix of the load shedding generators. See suffix parameter of
            [pypsa.Network.add].
        buses : pandas.Index, optional
            Subset of buses where load shedding should be available.
            Defaults to all buses.
        sign : float/Series, optional
            Scaling of the load shedding. This is used to scale the price of the
            load shedding. The default is 1e-3 which translates to a measure in kW instead
            of MW.
        marginal_cost : float/Series, optional
            Price of the load shedding. The default is 1e2.
        p_nom : float/Series, optional
            Maximal load shedding. The default is 1e9 (kW).
        carrier : str, default: "load"
            Carrier assigned to the load shedding generators. Created if missing.

        """
        if carrier not in self._n.c.carriers.static.index:
            self._n.add("Carrier", carrier)
        if buses is None:
            buses = self._n.c.buses.static.index

        return self._n.add(
            "Generator",
            buses,
            suffix,
            bus=buses,
            carrier=carrier,
            sign=sign,
            marginal_cost=marginal_cost,
            p_nom=p_nom,
        )


if not TYPE_CHECKING:
    __getattr__ = removed_names(__name__)
