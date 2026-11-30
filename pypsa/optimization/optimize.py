# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build optimisation problems from PyPSA networks with Linopy."""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import numpy as np
import pandas as pd
import xarray as xr
from linopy import Model, merge
from linopy.constants import BREAKPOINT_DIM, LP_PIECE_DIM, PWL_LINK_DIM, SEGMENT_DIM
from linopy.solvers import available_solvers
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from pypsa._future import future_flag
from pypsa._linopy_compat import suppress_semantics_warnings
from pypsa._options import options
from pypsa.common import (
    UnexpectedError,
    as_index,
)
from pypsa.components.array import _from_xarray
from pypsa.components.common import as_components
from pypsa.consistency import (
    OPTIMIZE_STRICT_CHECKS,
    check_big_m_exceeded,
    check_no_modular_committables,
)
from pypsa.constants import PYPSA_DATA_DIR
from pypsa.descriptors import nominal_attrs
from pypsa.guards import _assert_data_integrity
from pypsa.optimization.abstract import (
    OptimizationAbstractMixin,
    add_security_constraints,
)
from pypsa.optimization.common import (
    _set_dynamic_data,
    get_bus_counts,
    is_spec_model,
    piecewise_aux,
)
from pypsa.optimization.constraints import (
    define_committability_variables_constraints_with_fixed_upper_limit,
    define_committability_variables_constraints_with_variable_upper_limit,
    define_fixed_nominal_constraints,
    define_fixed_operation_constraints,
    define_kirchhoff_voltage_constraints,
    define_maintenance_constraints,
    define_modular_constraints,
    define_nodal_balance_constraints,
    define_nominal_constraints_for_extendables,
    define_operational_constraints_for_committables,
    define_operational_constraints_for_extendables,
    define_operational_constraints_for_non_extendables,
    define_ramp_limit_constraints,
    define_secant_loss_constraints,
    define_storage_unit_constraints,
    define_store_constraints,
    define_store_cycle_constraints,
    define_tangent_loss_constraints,
    define_total_supply_constraints,
    define_voltage_angle_constraints,
)
from pypsa.optimization.expressions import StatisticExpressionsAccessor
from pypsa.optimization.flow_based import (
    NET_POSITION,
    define_flow_based_constraints,
    define_flow_based_variables,
    flow_based_net_position,
)
from pypsa.optimization.global_constraints import (
    define_growth_limit,
    define_nominal_constraints_per_bus_carrier,
    define_operational_limit,
    define_primary_energy_limit,
    define_tech_capacity_expansion_limit,
    define_transmission_expansion_cost_limit,
    define_transmission_volume_expansion_limit,
)
from pypsa.optimization.overrides import Overrides
from pypsa.optimization.piecewise import PiecewiseOptions, define_piecewise
from pypsa.optimization.variables import (
    define_cvar_variables,
    define_loss_variables,
    define_maintenance_capacity_variables,
    define_maintenance_start_variables,
    define_maintenance_status_variables,
    define_maintenance_variables,
    define_modular_variables,
    define_nominal_variables,
    define_operational_variables,
    define_phase_shift_variables,
    define_shut_down_variables,
    define_spillage_variables,
    define_start_up_variables,
    define_status_variables,
)
from pypsa.optimization.window import SnapshotWindow, apply_period_weighting

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mathspec.spec import Spec

    from pypsa import Network, SubNetwork
    from pypsa.components import Links, Processes
    from pypsa.optimization.spec import Override
logger = logging.getLogger(__name__)

lookup = pd.read_csv(
    PYPSA_DATA_DIR / "variables.csv",
    index_col=["component", "variable"],
)
linear_cost_types = [
    "marginal_cost",
    "marginal_cost_dispatch",
    "marginal_cost_store",
    "marginal_cost_storage",
    "spill_cost",
]


def cost_variables(component: str, cost_type: str) -> pd.Index:
    """Get the operational variables of a component a cost type applies to."""
    rows = lookup.query(f"component == @component and {cost_type}")
    return rows.index.get_level_values("variable")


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


FORMULATIONS = ("classic", "spec")


def _resolve_formulation(formulation: str | None) -> str:
    """Resolve the formulation from an explicit value or `pypsa.options.params.optimize.formulation`."""
    if formulation is None:
        formulation = options.params.optimize.formulation
    if formulation not in FORMULATIONS:
        msg = f"Unknown formulation {formulation!r}, choose one of {FORMULATIONS}."
        raise ValueError(msg)
    return formulation


def _spec_only(feature: str) -> NoReturn:
    """Refuse a feature of the spec formulation used with the classic one."""
    msg = (
        f"{feature} needs the experimental spec formulation. Pass "
        "`formulation='spec'` or set `pypsa.options.params.optimize.formulation "
        "= 'spec'`."
    )
    raise ValueError(msg)


def _refuse_spec_features(
    n: Network, overrides: Sequence[Override] | None, include_expressions: bool
) -> None:
    """Refuse the features of the spec formulation in a classic build."""
    if overrides:
        _spec_only("`overrides`")
    if include_expressions:
        _spec_only("`include_expressions`")
    if len(n.optimize.overrides):
        _spec_only(f"The stored overrides {list(n.optimize.overrides)}")
    if len(n.composites):
        _spec_only(f"The composite types {list(n.composites)}")


def _resolve_include_objective_constant(value: bool | None) -> bool:
    """Resolve include_objective_constant from explicit value or future flag."""
    if value is None:
        return not future_flag("exclude_objective_constant")
    return value


def define_objective(
    n: Network,
    sns: pd.Index,
    include_objective_constant: bool,
    piecewise_options: list[PiecewiseOptions],
) -> None:
    """Define and write the optimization objective function.

    Builds the (linear or quadratic) objective by assembling the following terms:

    1. **Constant term** for already-built capacity
       Calculates capex of existing assets and stores it in `n.objective_constant`.
    2. **Operating costs**
       Marginal generation costs, storage operation costs, and spill costs weighted by snapshot durations.
    3. **Quadratic costs**
       If present, adds second-order marginal cost terms to convex quadratic objective.
    4. **Stand-by costs**
       Fixed costs for committed assets (e.g. generators and links) when online.
    5. **Investment costs**
       Capex for new capacity, weighted by investment periods if `n._multi_invest` is True.
    6. **Unit-commitment costs**
       Start-up and shut-down costs for committable components.
    7. **Conditional CVaR terms**
        Define auxiliary CVaR constraints for stochastic risk-averse optimization.

    Parameters
    ----------
    n : pypsa.Network
        Network instance containing the Linopy model and component data.
    sns : pandas.Index
        Snapshots (and, for multi-investment, periods) over which to build the objective.
    include_objective_constant : bool
        Whether to include the objective constant as a variable in the objective function.
    piecewise_options : list[PiecewiseOptions]
        Options to override defaults in piecewise constraint formulation.
        List is of the form ``[PiecewiseOptions(...), ...]``.

    Notes
    -----
    - The final objective expression is assigned to `n.model.objective`.
    - Applies snapshot and investment-period weightings to operational and capex terms.
    - For a stochastic problem, scenario probabilities are applied as weightings to all cost (includes *both* investment terms).

    """
    weighted_cost: xr.DataArray
    m = n.model
    # Separate lists to distinguish CAPEX and OPEX terms
    capex_terms = []
    opex_terms = []
    is_quadratic = False

    window = n.optimize._window.subset(sns)
    if n._multi_invest:
        period_weighting = n.investment_period_weightings.objective[window.periods]
        period_weight = xr.DataArray(period_weighting)

    # constant for already done investment
    if include_objective_constant:
        nom_attr = nominal_attrs.items()
        constant: xr.DataArray | float = 0
        terms = []

        for c_name, attr in nom_attr:
            c = as_components(n, c_name)
            ext_i = c.extendables.intersection(c.active_assets)

            if ext_i.empty:
                continue

            periodic_cost = c.periodized_cost.sel(name=ext_i)
            if periodic_cost.size == 0:
                continue

            nominal = c.da[attr].sel(name=ext_i)

            if n._multi_invest:
                active_by_period = (
                    c.da.active.sel(name=ext_i).groupby("period").any("snapshot")
                )
                active_weight = (active_by_period * period_weight).sum("period")
                weighted_cost = active_weight * periodic_cost
            else:
                active = c.da.active.sel(name=ext_i).any(dim="snapshot")
                weighted_cost = active * periodic_cost

            terms.append((weighted_cost * nominal).sum(dim=["name"]))

        constant += sum(terms)

        # Handle constant for stochastic vs deterministic networks
        if n.has_scenarios and isinstance(constant, xr.DataArray):
            # For stochastic networks, weight constant by scenario probabilities
            weighted_constant = sum(
                constant.sel(scenario=s, drop=True)
                * n.scenario_weightings.loc[s, "weight"]
                for s in n.scenarios
            )
            n._objective_constant = float(weighted_constant)
            has_const = (constant != 0).any().item()
        else:
            n._objective_constant = float(constant)
            has_const = constant != 0
        if has_const:
            object_const = m.add_variables(
                constant,
                constant,
                name="objective_constant",
                scaling=m.objective.scaling,
            )
            capex_terms.append(-1 * object_const)
    else:
        n._objective_constant = 0.0

    # Weightings
    weight = window.snapshot_weightings("objective")
    if n._multi_invest:
        # start-up and shut-down costs are paid per event, not per elapsed hour
        event_weight = apply_period_weighting(xr.ones_like(weight), period_weighting)
        weight = apply_period_weighting(weight, period_weighting)

    # marginal costs, marginal storage cost, and spill cost

    for cost_type in linear_cost_types:
        for c_name, attr in lookup.query(cost_type).index:
            c = as_components(n, c_name)

            if c.static.empty:
                continue
            active_names = c.active_assets
            if c.has_piecewise(cost_type):
                x_var = m[c._piecewise_x_var(cost_type)].sel(snapshot=sns)
                extra_options = filter(
                    lambda p: p.component == c.name and p.attribute == cost_type,
                    piecewise_options,
                )
                status = (
                    None
                    if c.committables.intersection(active_names).empty
                    else m[f"{c.name}-status"]
                )
                pw_cost_var = define_piecewise(
                    m,
                    c,
                    x_var=x_var,
                    y_var=None,
                    pw_attr=cost_type,
                    aux_var_name=c._piecewise_aux_var(cost_type),
                    active_names=active_names,
                    sign=">=",
                    cumulative_attr=True,
                    extra_options=extra_options,
                    scaling=m.objective.scaling,
                    status=status,
                )
                if pw_cost_var is not None:
                    opex_terms.append(
                        (pw_cost_var * weight).sum(dim=["name", "snapshot"])
                    )
                    active_names = active_names.difference(pw_cost_var.indexes["name"])

            var_name = f"{c.name}-{attr}"
            if var_name not in m.variables and cost_type == "spill_cost":
                continue

            cost = c.da[cost_type].sel(snapshot=sns, name=active_names)
            if cost.size > 0 and not (cost == 0).all():
                operation = m[var_name].sel(snapshot=sns, name=active_names)
                opex_terms.append(
                    (operation * cost * weight).sum(dim=["name", "snapshot"])
                )

    # marginal cost quadratic
    for c_name, attr in lookup.query("marginal_cost_quadratic").index:
        c = as_components(n, c_name)

        if c.static.empty or "marginal_cost_quadratic" not in c.static.columns:
            continue

        cost = c.da.marginal_cost_quadratic.sel(snapshot=sns, name=c.active_assets)
        if cost.size == 0 or (cost == 0).all():
            continue

        cost = cost * weight

        operation = m[f"{c.name}-{attr}"].sel(
            snapshot=sns, name=cost.coords["name"].values
        )
        opex_terms.append((operation * operation * cost).sum(dim=["name", "snapshot"]))
        is_quadratic = True

    # stand-by cost
    for c_name in ["Generator", "Link", "Process"]:
        c = as_components(n, c_name)
        com_i = c.committables.intersection(c.active_assets)

        if com_i.empty:
            continue

        stand_by_cost = c.da.stand_by_cost.sel(name=com_i, snapshot=sns)
        if stand_by_cost.size == 0 or (stand_by_cost == 0).all():
            continue

        stand_by_cost = stand_by_cost * weight

        status = m[f"{c.name}-status"].sel(
            snapshot=sns, name=stand_by_cost.coords["name"].values
        )
        opex_terms.append((status * stand_by_cost).sum(dim=["name", "snapshot"]))

    # investment
    for c_name, attr in nominal_attrs.items():
        c = as_components(n, c_name)
        ext_i = c.extendables.intersection(c.active_assets)

        if ext_i.empty:
            continue

        active_ext = c.da.active.sel(name=ext_i)
        if n._multi_invest:
            sum_dim = ["name", "period"]
            cost_weight = active_ext.groupby("period").any("snapshot") * period_weight
        else:
            sum_dim = ["name"]
            cost_weight = active_ext.any(dim="snapshot")

        y_attr = "capital_cost"
        pw_attr = c._piecewise_schema(y_attr)
        if not pw_attr.empty:
            x_var = m[f"{c.name}-{pw_attr.x}"]
            extra_options = filter(
                lambda p: p.component == c.name and p.attribute == y_attr,
                piecewise_options,
            )
            piecewise_var = define_piecewise(
                m,
                c,
                x_var=x_var,
                pw_attr=y_attr,
                aux_var_name=f"{c.name}-{pw_attr.aux_variable}",
                active_names=ext_i,
                sign=">=",
                cumulative_attr=True,
                extra_options=extra_options,
                scaling=m.objective.scaling,
            )
            if piecewise_var is not None:
                pw_names = piecewise_var.indexes["name"]
                overnight = c.static["overnight_cost"].loc[pw_names]
                if overnight.notna().any():
                    bad = overnight[overnight.notna()].index.tolist()
                    msg = (
                        f"Components {bad} of type {c.name} define both a piecewise "
                        "'capital_cost' curve and 'overnight_cost'. The piecewise "
                        "curve must already be periodized; remove 'overnight_cost'."
                    )
                    raise ValueError(msg)
                ext_i = ext_i.difference(pw_names)
                pw_weight = cost_weight.sel(name=pw_names)
                capex_terms.append((piecewise_var * pw_weight).sum(dim=sum_dim))

        periodic_cost = c.periodized_cost.sel(name=ext_i)
        # Linear capital cost for non-piecewise components
        if not ext_i.empty and (
            periodic_cost.size > 0 and not (periodic_cost == 0).all()
        ):
            caps_lin = m[f"{c.name}-{attr}"].sel(name=ext_i)
            lin_weight = cost_weight.sel(name=ext_i)
            capex_terms.append((caps_lin * lin_weight * periodic_cost).sum(dim=sum_dim))

    # unit commitment
    keys = ["start_up", "shut_down"]  # noqa: F841
    for c_name, attr in lookup.query("variable in @keys").index:
        c = as_components(n, c_name)
        com_i = c.committables.intersection(c.active_assets)

        if com_i.empty:
            continue

        cost = c.da[attr + "_cost"].sel(name=com_i)
        if "snapshot" in cost.dims:
            cost = cost.sel(snapshot=sns)

        if cost.size == 0 or cost.sum().item() == 0:
            continue

        if n._multi_invest:
            cost = cost * event_weight

        var = m[f"{c.name}-{attr}"].sel(name=com_i)
        opex_terms.append((var * cost).sum(dim=["name", "snapshot"]))

    if not (capex_terms or opex_terms):
        msg = (
            "Objective function could not be created. "
            "Please make sure the components have assigned costs."
        )
        raise ValueError(msg)

    # Build expected CAPEX and expected OPEX (scenario-weighted if stochastic)
    def _combine(exprs: list) -> Any:
        if not exprs:
            return 0
        # If quadratic terms exist, avoid merge (which is linear-only) and sum instead
        return sum(exprs) if is_quadratic else merge(exprs)

    def _combine_scenario(exprs: list, s: Any) -> Any:
        return _combine([e.sel(scenario=s, drop=True) for e in exprs])

    def _expected(exprs: list) -> Any:
        if not exprs or not n.has_scenarios:
            return _combine(exprs)
        weights = n.scenario_weightings["weight"]
        return _combine([_combine_scenario(exprs, s) * p for s, p in weights.items()])

    expected_capex = _expected(capex_terms)
    expected_opex = _expected(opex_terms)

    # CVaR augmentation if enabled
    if n.has_risk_preference:
        rp = n.risk_preference
        if rp is None:  # mypy type guard
            msg = "risk_preference is None when has_risk_preference is True"
            raise UnexpectedError(msg)
        alpha = rp["alpha"]
        omega = rp["omega"]

        # Guard: quadratic OPEX would make CVaR constraints quadratic
        if is_quadratic:
            msg_q = (
                "CVaR with quadratic operational costs yields quadratic constraints. "
                "So a(s) >= OPEX(s) - theta becomes a quadratic inequality. "
                "Remove/approximate quadratic costs (e.g. set 'marginal_cost_quadratic=0' "
                "or use a piecewise-linear approximation)."
            )
            raise ValueError(msg_q)

        # Create per-scenario OPEX expressions to use in constraints
        scen_opex_exprs = {s: _combine_scenario(opex_terms, s) for s in n.scenarios}

        # Retrieve CVaR auxiliary variables
        a = m["CVaR-a"]
        theta = m["CVaR-theta"]
        cvar = m["CVaR"]

        for s in n.scenarios:
            lhs = a.sel(scenario=s, drop=True) - scen_opex_exprs[s] + theta
            m.add_constraints(
                lhs, ">=", 0, name=f"CVaR-excess-{s}", scaling=m.objective.scaling
            )

        inv_tail = 1.0 / (1.0 - alpha)
        weighted_a = None
        for s, p in n.scenario_weightings["weight"].items():
            term = a.sel(scenario=s, drop=True) * float(p)
            weighted_a = term if weighted_a is None else weighted_a + term
        if weighted_a is None:  # mypy type guard
            msg = "No scenarios found in scenario_weightings"
            raise UnexpectedError(msg)
        m.add_constraints(
            theta + inv_tail * weighted_a,
            "<=",
            cvar,
            name="CVaR-def",
            scaling=m.objective.scaling,
        )

        # Final objective: CAPEX + (1-omega) * E[OPEX] + omega * CVaR
        obj_expr = expected_capex + (1 - omega) * expected_opex + omega * cvar
    else:
        # Deterministic or no risk: CAPEX + OPEX
        obj_expr = expected_capex + expected_opex

    m.add_objective(obj_expr, overwrite=True, scaling=m.objective.scaling)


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
        Network [stored overrides][pypsa.optimization.overrides.Overrides], which every build with `formulation='spec'` applies to the formulation.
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
        formulation: Literal["classic", "spec"] | None = None,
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
            Whether to optimise using the linearised unit commitment formulation or not.
        model_kwargs : dict, optional
            Keyword arguments used by `linopy.Model`, such as `solver_dir` or `chunk`.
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
            Thresholds for splitting buses into nodal-balance constraint groups by
            bus connectivity count. Defaults to ``[30, 100, 400]``.
        piecewise_options : list[PiecewiseOptions | dict], optional
            Options to override defaults in piecewise constraint formulation.
            Each operator is interpreted as ``y operator f(x)``.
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
        formulation : {"classic", "spec"} | None, default None
            How to build the model. ``"classic"`` builds it in code.
            ``"spec"`` builds it from the YAML specification of
            `n.optimize.spec()`; it is experimental, its keys, overrides and
            model layout may change before PyPSA 2.0, and it needs the
            ``spec`` extra. If None, follows
            `pypsa.options.params.optimize.formulation` (default: "classic").
        overrides : list[Override], optional
            Changes to the optimisation problem, see `n.optimize.create_model`.
            Needs ``formulation="spec"``.
        include_expressions : bool, default False
            Whether to build the named expressions, see `n.optimize.create_model`.
            Needs ``formulation="spec"``.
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
        n._linearized_uc = linearized_unit_commitment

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
            cycle_basis_method=cycle_basis_method,
            objective_scaling=objective_scaling,
            formulation=formulation,
            overrides=overrides,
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

    @suppress_semantics_warnings()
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
        formulation: Literal["classic", "spec"] | None = None,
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
            Whether to optimise using the linearised unit commitment formulation or not.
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
            Thresholds for splitting buses into nodal-balance constraint groups by
            bus connectivity count. Defaults to ``[30, 100, 400]``.
        piecewise_options : list[PiecewiseOptions | dict], optional
            Options to override defaults in piecewise constraint formulation.
            Each operator is interpreted as ``y operator f(x)``.
        cycle_basis_method : str, default "bfs-refined"
            Method used to construct the cycle basis for the Kirchhoff voltage
            law constraints, either ``"bfs-refined"`` or ``"paton"``. The
            default ``"bfs-refined"`` yields sparser constraints.
        objective_scaling : float, default 1.0
            Factor applied to all objective coefficients in the solver. The
            objective value and duals are reported in original units. Column
            and row factors are set via `Bus.scaling` and
            `GlobalConstraint.scaling`.
        formulation : {"classic", "spec"} | None, default None
            How to build the model, see `n.optimize()`. If None, follows
            `pypsa.options.params.optimize.formulation` (default: "classic").
        branch_outages : pandas.MultiIndex, optional
            Passive branches, as (component, name), whose outage the flows must
            survive. Set by `optimize_security_constrained`.
        overrides : list[Override], optional
            Changes to the optimisation problem, each a YAML file, YAML text or
            mapping written as a `mathspec.override` patch over the spec of
            `n.optimize.spec()`. They apply in turn, after the composites and
            the stored overrides of `n.optimize.overrides`, so a later one
            wins. A patch edits, removes (``null``) or adds entries under
            their spec keys; an entry it adds keeps its key as name. They
            apply to this call only. A `Path`, or a `str` that names an
            existing file, is read as a file; any other `str` is read as YAML
            text. Needs ``formulation="spec"``.
        include_expressions : bool, default False
            Whether to add the named expressions of the specification that
            hold a variable term and read no dual to `n.model.expressions`,
            with the dims of the variables they read. Read one after the
            solve as `n.model.expressions[name].solution`. Needs
            ``formulation="spec"``.
        **kwargs:
            Keyword arguments used by `linopy.Model()`, such as `solver_dir` or `chunk`.
            They extend and override `options.params.optimize.model_kwargs`.

        Returns
        -------
        linopy.model

        Raises
        ------
        ValueError
            A feature of the spec formulation is used with the classic one:
            *overrides*, *include_expressions*, stored overrides or composite
            types.
        ImportError
            ``formulation="spec"`` without the ``spec`` extra.

        """
        n = self._n
        kind = _resolve_formulation(formulation)
        if kind == "classic":
            _refuse_spec_features(n, overrides, include_expressions)
        else:
            from pypsa.optimization.spec.build import require_spec  # noqa: PLC0415

            require_spec()
        sns = as_index(n, snapshots, "snapshots")
        n._model_formulation = kind
        n._linearized_uc = int(linearized_unit_commitment)
        n._multi_invest = int(multi_investment_periods)
        n._committable_big_m = committable_big_m
        piecewise_opts: list[PiecewiseOptions] = list(
            {
                PiecewiseOptions(**opt) if isinstance(opt, dict) else opt
                for opt in (piecewise_options or [])
            }
        )
        if linearized_unit_commitment:
            check_no_modular_committables(n)

        if consistency_check:
            n.consistency_check()

        include_objective_constant = _resolve_include_objective_constant(
            include_objective_constant
        )

        if kind == "spec":
            from pypsa.optimization.spec.build import (  # noqa: PLC0415
                create_spec_model,
            )

            return create_spec_model(
                n,
                sns,
                multi_investment_periods=bool(multi_investment_periods),
                transmission_losses=transmission_losses,
                linearized_unit_commitment=bool(linearized_unit_commitment),
                include_objective_constant=include_objective_constant,
                committable_big_m=committable_big_m,
                meshed_thresholds=meshed_thresholds,
                piecewise_options=list(dict.fromkeys(piecewise_opts)),
                cycle_basis_method=cycle_basis_method,
                objective_scaling=objective_scaling,
                branch_outages=branch_outages,
                overrides=overrides or (),
                include_expressions=include_expressions,
                model_kwargs={**options.params.optimize.model_kwargs, **kwargs},
            )

        if "meshed_threshold" in kwargs:
            meshed_threshold = kwargs.pop("meshed_threshold")
            warnings.warn(
                "`meshed_threshold` is deprecated and will be removed in PyPSA 2.0. "
                "Use `meshed_thresholds=[meshed_threshold]` instead.",
                FutureWarning,
                stacklevel=2,
            )
            if meshed_thresholds is None:
                meshed_thresholds = [meshed_threshold]

        kwargs = {
            "force_dim_names": True,
            **options.params.optimize.model_kwargs,
            **kwargs,
        }
        window = SnapshotWindow.build(n, sns, options.optimization.model_snapshot_index)
        n._optimize_window = window
        sns = window.model_index
        n._model = Model(**kwargs)
        n.model.objective.scaling = objective_scaling

        n.model.parameters = n.model.parameters.assign(snapshots=sns)

        # Define variables
        for c, attr in lookup.query("nominal").index:
            define_nominal_variables(n, c, attr)
            define_modular_variables(n, c, attr)

        for c, attr in lookup.query("not nominal and not handle_separately").index:
            define_operational_variables(n, sns, c, attr)
            define_status_variables(n, sns, c, linearized_unit_commitment)
            define_start_up_variables(n, sns, c, linearized_unit_commitment)
            define_shut_down_variables(n, sns, c, linearized_unit_commitment)
            define_maintenance_variables(n, sns, c)
            define_maintenance_start_variables(n, sns, c)
            define_maintenance_capacity_variables(n, sns, c)
            define_maintenance_status_variables(n, sns, c)
            define_committability_variables_constraints_with_fixed_upper_limit(
                n, sns, c, attr
            )

        for c in ("StorageUnit", "Store"):
            define_spillage_variables(n, sns, c)
        define_phase_shift_variables(n, sns)
        flow_based_domain = define_flow_based_variables(n, sns)

        # CVaR auxiliary variables (only when stochastic + risk preference is set)
        define_cvar_variables(n)

        if transmission_losses:
            for c in n.passive_branch_components:
                define_loss_variables(n, sns, c)

        # Define constraints
        for c, attr in lookup.query("nominal").index:
            define_nominal_constraints_for_extendables(n, c, attr)
            define_fixed_nominal_constraints(n, c, attr)
            define_modular_constraints(n, c, attr)
            define_committability_variables_constraints_with_variable_upper_limit(
                n, sns, c, attr
            )

        for c, attr in lookup.query("not nominal and not handle_separately").index:
            define_maintenance_constraints(n, sns, c)
            define_operational_constraints_for_non_extendables(
                n, sns, c, attr, transmission_losses
            )
            define_operational_constraints_for_extendables(
                n, sns, c, attr, transmission_losses
            )
            define_operational_constraints_for_committables(n, sns, c)
            define_ramp_limit_constraints(n, sns, c, attr)
            define_fixed_operation_constraints(n, sns, c, attr)

        # Handle StorageUnit p_set separately (fixes p_dispatch - p_store = p_set)
        define_fixed_operation_constraints(n, sns, "StorageUnit", "p")

        thresholds = (
            sorted(set(meshed_thresholds))
            if meshed_thresholds is not None
            else [30, 100, 400]
        )
        bus_counts = get_bus_counts(n).reindex(n.c.buses.names, fill_value=0)
        prev: float = 0
        for t in thresholds + [float("inf")]:
            if t == float("inf"):
                mask = bus_counts > prev
            else:
                mask = (bus_counts > prev) & (bus_counts <= t)
            buses = bus_counts.index[mask]
            suffix = f"-meshed-{prev}" if prev > 0 else ""
            if not buses.empty:
                define_nodal_balance_constraints(
                    n,
                    sns,
                    transmission_losses=transmission_losses,
                    buses=buses,
                    suffix=suffix,
                    piecewise_options=piecewise_opts,
                )
            prev = t

        define_kirchhoff_voltage_constraints(n, sns, cycle_basis_method)
        define_voltage_angle_constraints(n, sns)
        define_storage_unit_constraints(n, sns)
        define_store_constraints(n, sns)
        define_store_cycle_constraints(n, sns)
        for c in n.components:
            if "e_sum_min" in c.static:
                define_total_supply_constraints(n, sns, c.name)

        if transmission_losses:
            if isinstance(transmission_losses, bool):
                transmission_losses = {"mode": "secants"}
            elif isinstance(transmission_losses, int):
                equivalent = {"mode": "tangents", "segments": transmission_losses}
                warnings.warn(
                    "Passing an int for `transmission_losses` is deprecated "
                    "and will be removed in PyPSA 2.0. Explicitly pass "
                    f"{equivalent} (current behavior) or use the new "
                    "secant-based losses via `transmission_losses=True`.",
                    FutureWarning,
                    stacklevel=2,
                )
                transmission_losses = {
                    "mode": "tangents",
                    "segments": transmission_losses,
                }
            # Don't mutate passed dict
            transmission_losses = dict(transmission_losses)
            mode = transmission_losses.pop("mode", "secants")
            if mode == "tangents" and "segments" not in transmission_losses:
                msg = (
                    "The 'tangents' mode requires a 'segments' key, e.g. "
                    "transmission_losses={'mode': 'tangents', 'segments': 3}"
                )
                raise ValueError(msg)

            for c in n.passive_branch_components:
                if mode == "secants":
                    define_secant_loss_constraints(n, sns, c, **transmission_losses)
                elif mode == "tangents":
                    define_tangent_loss_constraints(n, sns, c, **transmission_losses)
                else:
                    msg = f"Unknown transmission_losses mode: {mode!r}"
                    raise ValueError(msg)

        # Define global constraints
        define_primary_energy_limit(n, sns, piecewise_opts)
        define_transmission_expansion_cost_limit(n, sns)
        define_transmission_volume_expansion_limit(n, sns)
        define_tech_capacity_expansion_limit(n, sns)
        define_operational_limit(n, sns)
        define_nominal_constraints_per_bus_carrier(n, sns)
        define_growth_limit(n, sns)
        define_flow_based_constraints(n, flow_based_domain)

        define_objective(n, sns, include_objective_constant, piecewise_opts)

        if branch_outages is not None:
            add_security_constraints(n, branch_outages)

        return n.model

    def spec(
        self,
        *,
        overrides: Sequence[Override] | None = None,
        linearized_unit_commitment: bool = False,
        piecewise_options: list[PiecewiseOptions | dict] | None = None,
    ) -> Spec:
        """Return the specification that `n.optimize(formulation="spec")` builds the model from.

        The spec formulation is experimental: its keys may change before
        PyPSA 2.0. This method needs `pypsa.options.params.optimize.formulation`
        set to ``"spec"`` and the ``spec`` extra.

        It is the default specification with, in turn, the piecewise options,
        the composite types, the stored overrides of `n.optimize.overrides`
        and then *overrides* applied. The arguments mean what they mean in
        `n.optimize()`, and their defaults are the same.

        Parameters
        ----------
        overrides : list[Override], optional
            Changes to the optimisation problem, see `n.optimize.create_model`.
        linearized_unit_commitment : bool, default False
            Whether to patch the specification for linearised unit commitment.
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
        ValueError
            The formulation option is not ``"spec"``.
        mathspec.errors.LanguageError
            An override or a composite type does not fit the specification,
            as when it removes an entry that does not exist.

        Examples
        --------
        >>> with pypsa.option_context("params.optimize.formulation", "spec"):
        ...     s = n.optimize.spec(
        ...         overrides=[{"constraints": {"Generator_fix_p_upper": None}}]
        ...     )
        >>> "Generator_fix_p_upper" in s.constraints
        False

        """
        if _resolve_formulation(None) != "spec":
            _spec_only("`n.optimize.spec()`")
        from pypsa.optimization.spec.build import require_spec  # noqa: PLC0415
        from pypsa.optimization.spec.layers import build_spec  # noqa: PLC0415

        require_spec()
        opts = [
            PiecewiseOptions(**opt) if isinstance(opt, dict) else opt
            for opt in (piecewise_options or [])
        ]
        return build_spec(
            self._n,
            linearized_unit_commitment,
            list(dict.fromkeys(opts)),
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
            if name.startswith("CVaR"):
                continue
            # The flow-based net position is written in `post_processing`
            if name == NET_POSITION:
                continue
            if any(
                i in variable.dims
                for i in [BREAKPOINT_DIM, SEGMENT_DIM, LP_PIECE_DIM, PWL_LINK_DIM]
            ):
                continue

            # Log variables without component-attribute naming
            if "-" not in name:
                # Custom variables might not contain a dash
                logger.info(
                    "The variable '%s' could not be mapped to the network component because it does not include the symbol '-'.",
                    name,
                )
                continue

            _c_name, attr = name.split("-", 1)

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
            pw_schema = rows[rows.aux_variable == attr].squeeze()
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
                            df_piecewise = _from_xarray(
                                piecewise_aux(n, c, eff_attr).solution, c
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
            # Ignore `n_mod`
            elif attr == "n_mod":
                pass
            else:
                c.static.update(
                    df.replace(-0.0, 0.0).rename(attr + "_opt"), overwrite=True
                )
        # If nominal capacity was no variable set optimal value to nominal
        for c_name, attr in lookup.query("nominal").index:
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
                if is_spec_model(n) and storage_units.dynamic[attr].empty:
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

    def assign_duals(self, assign_all_duals: bool = False) -> None:
        """Map dual values i.e. shadow prices to network components.

        Parameters
        ----------
        assign_all_duals : bool, default False
            Whether to assign all dual values or only those that already
            have a designated place in the network.

        """
        m = self._n.model
        spec = is_spec_model(self._n)
        unassigned_constraints = []

        # Early return if no dual values are available
        if all("dual" not in constraint for _, constraint in m.constraints.items()):
            logger.info("No shadow prices were assigned to the network.")
            return

        # Process each constraint and its dual values
        for constraint_name, constraint in m.constraints.items():
            # Parse constraint name into component and attribute
            # Dual variable doesn't have a designated component are ignored

            # Split constraint name into component and attribute
            # GlobalConstraints refer instead to the component name, e.g. "GlobalConstraint-X"
            try:
                prefix, suffix = constraint_name.split("-", 1)
                c = self._n.components[prefix]
            except (ValueError, KeyError):
                unassigned_constraints.append(constraint_name)
                continue

            # Add placeholder for custom constraints, marked as GlobalConstraint.
            # Constraints with a `name` dim are already per row, e.g. `ram`.
            # TODO This should go to an actual custom constraint
            names = c.static.index
            if spec:
                names = names.get_level_values("name")
            if (
                c.name == "GlobalConstraint"
                and suffix not in names
                and "name" not in constraint.dims
                and assign_all_duals
            ):
                if c.has_scenarios:
                    msg = (
                        "Dual values for custom constraints with scenarios are not "
                        "yet supported for stochastic optimization."
                    )
                    raise NotImplementedError(msg)
                else:
                    c.static.loc[suffix] = None

            # Dynamic duals (constraints with snapshot dimension)
            if "snapshot" in constraint.dual.dims:
                # Get dual from constraint as formatted pandas DataFrame
                dual_df = _from_xarray(constraint.dual, c)

                # Standard components: extract last part after final dash
                # e.g., "Line-s-upper" -> "upper", "Generator-p-lower" -> "lower"
                try:
                    dual_spec = suffix.rsplit("-", 1)[-1]
                except ValueError:
                    dual_spec = suffix
                # Don't try to split GlobalConstraint names, since they refer to
                # component name instead of attribute name
                if c.name == "GlobalConstraint":
                    dual_spec = suffix

                # `mu_upper`/`mu_lower` refer to the bounds of the base operational
                # variable; bounds of further variables (e.g. store power) get
                # their own name, e.g. "Store-fix-p-upper" -> "mu_p_upper"
                parts = suffix.split("-")
                if (
                    len(parts) == 3
                    and parts[0] in ("fix", "ext")
                    and parts[1] != c._operational_attrs["base"]
                    and f"{c.name}-{c._operational_attrs['base']}" in m.variables
                ):
                    dual_spec = f"{parts[1]}_{parts[2]}"

                # Handle special cases for dual attribute name

                # 1. Nodal balance duals become marginal prices
                if suffix.endswith("nodal_balance"):
                    dual_attr_name = "marginal_price"

                # Standard case: assign as "mu_<spec>"
                # (e.g., "mu_upper", "mu_generation_limit_dynamic")
                elif assign_all_duals or f"mu_{dual_spec}" in c.static:
                    dual_attr_name = f"mu_{dual_spec}"

                # Duals that don't have a placeholder are ignored
                else:
                    unassigned_constraints.append(constraint_name)
                    continue

                # Assign dynamic duals to component
                _set_dynamic_data(self._n, c.name, dual_attr_name, dual_df)

            # SCALAR DUALS (constraints without snapshot dimension)
            # else:
            elif c.name == "GlobalConstraint" and suffix in c.static.index:
                if c.has_scenarios:
                    raise NotImplementedError()

                c.static.loc[suffix, "mu"] = (
                    constraint.dual.item() if spec else constraint.dual
                )

        if unassigned_constraints:
            logger.info(
                "The shadow-prices of the constraints %s were not assigned to the network.",
                ", ".join(unassigned_constraints),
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
        if "Line-loss" in n.model.variables:
            losses = _from_xarray(n.model["Line-loss"].solution, n.c["Line"])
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
