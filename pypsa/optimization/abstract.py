# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build abstracted, extended optimisation problems from PyPSA networks with Linopy."""

from __future__ import annotations

import gc
import logging
from functools import reduce
from itertools import chain, product
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr
from linopy.solvers import Solver, SolverFeature, available_solvers

from pypsa._linopy_compat import suppress_semantics_warnings
from pypsa._options import options
from pypsa.common import _scenarios_not_implemented, as_index
from pypsa.components.array import _from_xarray
from pypsa.consistency import OPTIMIZE_STRICT_CHECKS
from pypsa.descriptors import nominal_attrs
from pypsa.optimization.constraints import ENERGY_LIMITS, ENERGY_WEIGHTING
from pypsa.optimization.mga import OptimizationAbstractMGAMixin

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from linopy import LinearExpression, Model

    from pypsa import Components, Network, SubNetwork
logger = logging.getLogger(__name__)

_STORAGE_LEVELS = (
    ("stores", "e_initial", "e"),
    ("storage_units", "state_of_charge_initial", "state_of_charge"),
)


def discretized_capacity(
    nom_opt: float,
    nom_max: float,
    unit_size: float,
    threshold: float,
    fractional_last_unit_size: bool,
) -> float:
    """Discretize a optimal capacity to a capacity that is either a multiple of a unit size or the maximum capacity.

    Depending on the variable `fractional_last_unit_size`. This function checks if the optimal capacity is within the threshold of the unit
    size. If so, it returns the next multiple of the unit size - if not it returns the
    last multiple of the unit size.
    In the special case that the maximum capacity is not a multiple of the unit size,
    the variable `fractional_last_unit_size` determines if the returned capacity is the
    maximum capacity (True) or the last multiple of the unit size (False).
    In case the maximum capacity is lower than the unit size, the function returns the
    maximum capacity.

    Parameters
    ----------
    nom_opt : float
        The optimal capacity as returned by the optimization.
    nom_max : float
        The maximum capacity as defined in the network.
    unit_size : float
        The unit size for the capacity.
    threshold : float
        The threshold relative to the unit size for discretizing the capacity.
    fractional_last_unit_size : bool
        Whether only multiples of the unit size or the maximum capacity.

    Returns
    -------
    float
        The discretized capacity.

    Examples
    --------
    >>> discretized_capacity(
    ... nom_opt = 7,
    ... nom_max = 25,
    ... unit_size = 5,
    ... threshold = 0.1,
    ... fractional_last_unit_size = False)
    10
    >>> discretized_capacity(
    ... nom_opt = 7,
    ... nom_max = 8,
    ... unit_size = 5,
    ... threshold = 0.1,
    ... fractional_last_unit_size = False)
    5
    >>> discretized_capacity(
    ... nom_opt = 7,
    ... nom_max = 8,
    ... unit_size = 5,
    ... threshold = 0.1,
    ... fractional_last_unit_size = True)
    8
    >>> discretized_capacity(
    ... nom_opt = 3,
    ... nom_max = 4,
    ... unit_size = 5,
    ... threshold = 0.1,
    ... fractional_last_unit_size = False)
    4

    """
    units = nom_opt // unit_size + (nom_opt % unit_size >= threshold * unit_size)

    block_capacity = units * unit_size
    if nom_max % unit_size == 0:
        return block_capacity

    if (nom_max - nom_opt) < unit_size:
        if (
            fractional_last_unit_size
            and ((nom_opt % unit_size) / (nom_max % unit_size)) >= threshold
        ):
            return nom_max
        if nom_max < unit_size:
            return nom_max
        return (nom_opt // unit_size) * unit_size
    return block_capacity


def _branch_outage_flows(
    m: Model,
    sub_network: SubNetwork,
    branch_outages: pd.MultiIndex,
    selection: dict[str, pd.Index],
) -> Iterator[tuple[str, str, str, LinearExpression]]:
    """Yield the flow added to each branch component by branch outages.

    Parameters
    ----------
    m : linopy.Model
        Model holding the branch flow variables.
    sub_network : pypsa.SubNetwork
        Sub-network whose branch outage distribution factors are used.
    branch_outages : pandas.MultiIndex
        Passive branches to consider as possible outages.
    selection : dict
        Selection applied to the flows, e.g. the snapshots of an investment
        period.

    """
    branches_i = sub_network.branches_i()
    outages = branches_i.intersection(branch_outages)
    if outages.empty:
        return

    sub_network.calculate_BODF()
    BODF = pd.DataFrame(sub_network.BODF, index=branches_i, columns=branches_i)[outages]

    for c_outage, c_affected in product(outages.unique(0), branches_i.unique(0)):
        c_outage_ = c_outage + "-outage"
        c_outages = outages.get_loc_level(c_outage)[1]
        flow_outage = m.variables[c_outage + "-s"].sel(name=c_outages, **selection)
        flow_outage = flow_outage.rename({"name": c_outage_})

        bodf = BODF.loc[c_affected, c_outage]
        bodf = xr.DataArray(bodf, dims=[c_affected, c_outage_])
        yield c_outage_, c_affected, "s", flow_outage * bodf


def _unit_outage_flows(
    m: Model,
    sub_network: SubNetwork,
    unit_outages: pd.MultiIndex,
    slack_weights: pd.Series,
    selection: dict[str, pd.Index],
    *,
    limit_response: bool = False,
) -> Iterator[tuple[str, str, str, LinearExpression]]:
    """Yield the flow added to each branch component by unit outages.

    Parameters
    ----------
    m : linopy.Model
        Model holding the dispatch variables.
    sub_network : pypsa.SubNetwork
        Sub-network whose unit outage distribution factors are used.
    unit_outages : pandas.MultiIndex
        Generators and links to consider as possible outages.
    slack_weights : pandas.Series
        Weight of each generator in balancing lost power.
    selection : dict
        Selection applied to the dispatch, e.g. the snapshots of an
        investment period.
    limit_response : bool, default False
        Also yield the change in dispatch of the generators that balance
        the lost power.

    """
    branches_i = sub_network.branches_i()
    outages = sub_network._unit_outages_i(unit_outages)
    if outages.empty or branches_i.empty:
        return

    UODF = sub_network.calculate_UODF(outages, slack_weights)
    _, response = sub_network._unit_outage_injections(outages, slack_weights)

    for c_outage in outages.unique(0):
        c_outage_ = c_outage + "-outage"
        c_outages = outages.get_loc_level(c_outage)[1]
        dispatch = m.variables[c_outage + "-p"].sel(name=c_outages, **selection)
        dispatch = dispatch.rename({"name": c_outage_})

        for c_affected in branches_i.unique(0):
            uodf = UODF.loc[c_affected, c_outage]
            uodf = xr.DataArray(uodf, dims=[c_affected, c_outage_])
            yield c_outage_, c_affected, "s", dispatch * uodf

        if limit_response:
            factor = xr.DataArray(response[c_outage], dims=["Generator", c_outage_])
            yield c_outage_, "Generator", "p", dispatch * factor


@suppress_semantics_warnings()
def _add_security_constraints(
    m: Model,
    sub_network: SubNetwork,
    added_flows: Iterable[tuple[str, str, str, LinearExpression]],
    selection: dict[str, pd.Index],
    suffix: str,
) -> None:
    """Add outage constraints of a sub-network to the model.

    Parameters
    ----------
    m : linopy.Model
        Model to add the constraints to.
    sub_network : pypsa.SubNetwork
        Sub-network the outages belong to.
    added_flows : iterable
        Tuples of the outage dimension, the affected component, its
        operational attribute and the flow or dispatch that the outages add
        to the assets of this component.
    selection : dict
        Selection applied to the limit constraints, e.g. the snapshots of an
        investment period.
    suffix : str
        Suffix appended to the constraint names.

    """
    for c_outage_, c_affected, attr, added_flow in added_flows:
        for (bound, sign), kind in product(
            (("lower", ">="), ("upper", "<=")), ("fix", "ext")
        ):
            constraint = f"{c_affected}-{kind}-{attr}-{bound}"
            if constraint not in m.constraints:
                continue

            con = m.constraints[constraint]

            idx = con.lhs.indexes["name"].intersection(added_flow.indexes[c_affected])
            con_selection = {"name": idx, **selection}

            added_flow_aligned = added_flow.sel({c_affected: idx}).rename(
                {c_affected: "name"}
            )
            lhs = con.lhs.sel(con_selection) + added_flow_aligned
            active = con.labels.sel(con_selection) != -1

            name = (
                constraint
                + f"-security-for-{c_outage_}-in-sub-network-{sub_network.name}"
                + suffix
            )
            m.add_constraints(
                lhs,
                sign,
                con.rhs.sel(con_selection).where(active, 0),
                name=name,
                mask=active,
                scaling=con.scaling.sel(con_selection),
            )


def _unit_slack_weights(
    n: Network, slack_weights: str | pd.Series | dict | None
) -> pd.Series:
    """Return the weight of each generator in balancing lost power.

    Parameters
    ----------
    n : pypsa.Network
        Network holding the generators.
    slack_weights : str, pandas.Series or dict
        Either "p_nom" or a weight per generator.

    """
    if slack_weights is None:
        msg = "Generator and link outages require `slack_weights`."
        raise ValueError(msg)
    if isinstance(slack_weights, str):
        generators = n.c.generators.static
        if slack_weights != "p_nom":
            msg = (
                f"String value for 'slack_weights' must be 'p_nom'. Is {slack_weights}."
            )
            raise ValueError(msg)
        if generators.p_nom_extendable.any():
            msg = (
                "The slack weights 'p_nom' are not defined for extendable "
                "generators. Pass a weight per generator instead."
            )
            raise ValueError(msg)
        return generators.p_nom
    return pd.Series(slack_weights, dtype=float)


def _check_link_outages(n: Network, links: pd.Index) -> None:
    """Raise for links whose outage cannot be expressed by constant factors."""
    static = n.c.links.static
    ports = [c for c in static.columns if c.startswith("bus") and c[3:] not in "01"]
    multiport = static.loc[links, ports].ne("").any(axis=1)
    varying = links.intersection(n.c.links.dynamic.efficiency.columns)
    if unsupported := set(links[multiport]) | set(varying):
        msg = (
            "Outages are not supported for links with more than two buses or "
            f"a time-varying efficiency: {unsupported}"
        )
        raise ValueError(msg)


def _energy_weightings(n: Network, multi_invest: bool) -> pd.Series:
    """Get the snapshot weightings of volume limits, weighted by period years."""
    weights = n.snapshot_weightings[ENERGY_WEIGHTING]
    if not multi_invest:
        return weights
    period_of = weights.index.get_level_values("period")
    return weights * n.investment_period_weightings.years.reindex(period_of).to_numpy()


def _energy(c: Components, weights: pd.Series, snapshots: Sequence) -> pd.Series:
    """Get the weighted sum of the power `p` per asset."""
    power = c.dynamic.p.reindex(index=snapshots, columns=c.static.index)
    return power.mul(weights.loc[snapshots], axis=0).sum()


def _power_bounds(
    c: Components, snapshots: Sequence
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get the lower and upper bound of the power `p` per snapshot.

    Extendable assets are bounded by their minimum and maximum capacity.
    """
    attrs = c._operational_attrs
    ext = c.static[attrs["nom_extendable"]]
    nom = c.static[attrs["nom"]]
    noms = [nom.where(~ext, c.static[attrs[b]]) for b in ("nom_min", "nom_max")]
    pus = [_from_xarray(pu, c).loc[snapshots] for pu in c.get_bounds_pu("p")]
    powers = [pu * nom for pu in pus for nom in noms]
    return reduce(np.fmin, powers), reduce(np.fmax, powers)


def _tracked_limits(
    c: Components, weights: pd.Series, snapshots: Sequence
) -> list[tuple[str, str, pd.Series, pd.DataFrame]]:
    """Get the volume limits of a component to track across rolling horizon windows.

    Returns, for each limit not at its default, the component name, the limit
    attribute, the original limit and the weighted energy per snapshot that
    later windows can at most (`e_sum_min`) or must at least (`e_sum_max`)
    contribute. Raises a `ValueError` if this energy is unbounded.
    """
    limits = [(a, s, d) for a, s, d in ENERGY_LIMITS if (c.static[a] != d).any()]
    if not limits:
        return []
    if "p" in c._operational_variables:
        lower, upper = _power_bounds(c, snapshots)
        hint = f"a finite {c._operational_attrs['nom_max']}"
        if c.name == "Store":
            hint += " and a finite max_hours"
    else:
        upper = pd.DataFrame(np.inf, index=snapshots, columns=c.static.index)
        lower = -upper
        hint = "a single window"
    active = c.get_activity_mask(snapshots)
    w = weights.loc[snapshots]
    lower = lower.where(active, 0.0).mul(w, axis=0)
    upper = upper.where(active, 0.0).mul(w, axis=0)
    flags = [a for a in ("committable", "maintainable") if a in c.static]
    flexible = active & c.static[flags].any(axis=1)
    later = {
        ">=": upper.mask(flexible, upper.clip(lower=0.0)),
        "<=": lower.mask(flexible, lower.clip(upper=0.0)),
    }
    tracked = []
    for attr, sign, default in limits:
        energy = later[sign]
        unbounded = (c.static[attr] != default) & np.isinf(energy).any()
        if unbounded.any():
            msg = (
                f"{c.name} {list(unbounded.index[unbounded])} have a finite "
                f"{attr} and an unbounded power. Tracking {attr} across the "
                f"rolling horizon requires {hint}."
            )
            raise ValueError(msg)
        tracked.append((c.name, attr, c.static[attr].copy(), energy))
    return tracked


def _all_tracked_limits(
    n: Network, weights: pd.Series, snapshots: Sequence
) -> list[tuple[str, str, pd.Series, pd.DataFrame]]:
    """Get the volume limits of all components, see `_tracked_limits`."""
    tracked = [
        limit
        for c in n.components
        if "e_sum_min" in c.static
        for limit in _tracked_limits(c, weights, snapshots)
    ]
    if tracked:
        logger.warning(
            "Volume limits %s are tracked across the rolling horizon without "
            "foresight: each window only sees what previous windows left open. "
            "The dispatch pattern depends on the window order.",
            ", ".join(f"{name}-{attr}" for name, attr, *_ in tracked),
        )
    return tracked


class OptimizationAbstractMixin(OptimizationAbstractMGAMixin):
    """Mixin class for additional optimization methods.

    Class inherits to [pypsa.optimization.OptimizationAccessor][]. All attributes and
    methods can be used within any Network instance via `n.optimize`.

    """

    _n: Network

    @_scenarios_not_implemented
    def optimize_transmission_expansion_iteratively(
        self,
        snapshots: Sequence | None = None,
        msq_threshold: float = 0.05,
        min_iterations: int = 1,
        max_iterations: int = 100,
        track_iterations: bool = False,
        line_unit_size: float | None = None,
        link_unit_size: dict | None = None,
        line_threshold: float | None = None,
        link_threshold: dict | None = None,
        fractional_last_unit_size: bool = False,
        **kwargs: Any,
    ) -> tuple[str, str]:
        """Run iterative linear optimization.

        Updating the line parameters for passive AC
        and DC lines. This is helpful when line expansion is enabled. After each
        successful solving, line impedances and line resistance are recalculated
        based on the optimization result. If warmstart is possible, it uses the
        result from the previous iteration to fasten the optimization.

        Parameters
        ----------
        snapshots : list or index slice
            A list of snapshots to optimise, must be a subset of
            n.snapshots, defaults to n.snapshots
        msq_threshold: float, default 0.05
            Maximal mean square difference between optimized line capacity of
            the current and the previous iteration. As soon as this threshold is
            undercut, and the number of iterations is bigger than 'min_iterations'
            the iterative optimization stops
        min_iterations : integer, default 1
            Minimal number of iteration to run regardless whether the msq_threshold
            is already undercut
        max_iterations : integer, default 100
            Maximal number of iterations to run regardless whether msq_threshold
            is already undercut
        track_iterations: bool, default False
            If True, the intermediate branch capacities and values of the
            objective function are recorded for each iteration. The values of
            iteration 0 represent the initial state.
        line_unit_size: float, default None
            The unit size for line components.
            Use None if no discretization is desired.
        link_unit_size: dict-like, default None
            A dictionary containing the unit sizes for link components,
            with carrier names as keys. Use None if no discretization is desired.
        line_threshold: float, default 0.3
            The threshold relative to the unit size for discretizing line components.
        link_threshold: dict-like, default 0.3 per carrier
            The threshold relative to the unit size for discretizing link components.
        fractional_last_unit_size: bool, default False
            Whether only multiples of the unit size or in case of a maximum capacity fractions of unit size is allowed.
        **kwargs
            Keyword arguments of the `n.optimize` function which runs at each iteration

        """
        n = self._n

        n.c.lines.static["carrier"] = n.c.lines.static.bus0.map(
            n.c.buses.static.carrier
        )
        ext_i = n.c.lines.extendables.intersection(n.c.lines.active_assets)
        typed_i = n.c.lines.static.query('type != ""').index
        ext_untyped_i = ext_i.difference(typed_i)
        ext_typed_i = ext_i.intersection(typed_i)
        base_s_nom = (
            np.sqrt(3)
            * n.c.lines.static["type"].map(n.c.line_types.static.i_nom)
            * n.c.lines.static.bus0.map(n.c.buses.static.v_nom)
        )
        n.c.lines.static.loc[ext_typed_i, "num_parallel"] = (
            n.c.lines.static.s_nom / base_s_nom
        )[ext_typed_i]

        def update_line_params(n: Network, s_nom_prev: float | pd.Series) -> None:
            factor = n.c.lines.static.s_nom_opt / s_nom_prev
            for attr, carrier in (("x", "AC"), ("r", "DC")):  # noqa: B007
                ln_i = n.c.lines.static.query("carrier == @carrier").index.intersection(
                    ext_untyped_i
                )
                n.c.lines.static.loc[ln_i, attr] /= factor[ln_i]
            ln_i = ext_i.intersection(typed_i)
            n.c.lines.static.loc[ln_i, "num_parallel"] = (
                n.c.lines.static.s_nom_opt / base_s_nom
            )[ln_i]

        def msq_diff(n: Network, s_nom_prev: float | pd.Series) -> float:
            lines_err = (
                np.sqrt((s_nom_prev - n.c.lines.static.s_nom_opt).pow(2).mean())
                / n.c.lines.static["s_nom_opt"].mean()
            )
            logger.info(
                "Mean square difference after iteration %s is %s",
                iteration,
                lines_err,
            )
            return lines_err

        def save_optimal_capacities(n: Network, iteration: int, status: str) -> None:
            for c, attr in pd.Series(nominal_attrs)[list(n.branch_components)].items():
                n.c[c].static[f"{attr}_opt_{iteration}"] = n.c[c].static[f"{attr}_opt"]
            setattr(n, f"status_{iteration}", status)
            setattr(n, f"objective_{iteration}", n.objective)
            n.iteration = iteration
            n.c.global_constraints.static = n.c.global_constraints.static.rename(
                columns={"mu": f"mu_{iteration}"}
            )

        def discretize_branch_components(
            n: Network,
            line_unit_size: float | None,
            link_unit_size: dict | None,
            line_threshold: float | None,
            link_threshold: dict | None,
            fractional_last_unit_size: bool = False,
        ) -> None:
            """Discretizes the branch components of a network based on the specified unit sizes and thresholds."""
            # TODO: move default value definition to main function (unnest)
            line_threshold = line_threshold or 0.3
            link_threshold = link_threshold or {}

            if line_unit_size:
                n.c.lines.static["s_nom"] = n.c.lines.static.apply(
                    lambda row: discretized_capacity(
                        nom_opt=row["s_nom_opt"],
                        nom_max=row["s_nom_max"],
                        unit_size=line_unit_size,
                        threshold=line_threshold,
                        fractional_last_unit_size=fractional_last_unit_size,
                    ),
                    axis=1,
                )

            if link_unit_size:
                for carrier in (
                    link_unit_size.keys() & n.c.links.static.carrier.unique()
                ):
                    idx = n.c.links.static.carrier == carrier
                    n.c.links.static.loc[idx, "p_nom"] = n.c.links.static.loc[
                        idx
                    ].apply(
                        lambda row: discretized_capacity(
                            nom_opt=row["p_nom_opt"],
                            nom_max=row["p_nom_max"],
                            unit_size=link_unit_size[carrier],  # noqa: B023
                            threshold=link_threshold.get(carrier, 0.3),  # noqa: B023
                            fractional_last_unit_size=fractional_last_unit_size,
                        ),
                        axis=1,
                    )

        if link_threshold is None:
            link_threshold = {}

        if track_iterations:
            for c, attr in pd.Series(nominal_attrs)[list(n.branch_components)].items():
                n.c[c].static[f"{attr}_opt_0"] = n.c[c].static[f"{attr}"]

        iteration = 1
        diff = msq_threshold
        while diff >= msq_threshold or iteration < min_iterations:
            if iteration > max_iterations:
                logger.info(
                    "Iteration %s beyond max_iterations %s. Stopping ...",
                    iteration,
                    max_iterations,
                )
                break

            s_nom_prev = (
                n.c.lines.static.s_nom_opt.copy()
                if iteration > 1
                else n.c.lines.static.s_nom.copy()
            )
            status, termination_condition = n.optimize(snapshots, **kwargs)
            if status != "ok":
                msg = (
                    f"Optimization failed with status {status} and termination "
                    f"{termination_condition}"
                )
                raise RuntimeError(msg)
            if track_iterations:
                save_optimal_capacities(n, iteration, status)

            update_line_params(n, s_nom_prev)
            diff = msq_diff(n, s_nom_prev)
            iteration += 1

        logger.info(
            "Deleting model instance `n.model` from previour run to reclaim memory."
        )
        del n.model
        gc.collect()

        logger.info(
            "Preparing final iteration with fixed and potentially discretized branches (HVDC links and HVAC lines)."
        )

        link_carriers = {"DC"} if not link_unit_size else link_unit_size.keys() | {"DC"}
        ext_links_to_fix_b = (
            n.c.links.static.p_nom_extendable
            & n.c.links.static.carrier.isin(link_carriers)
        )
        s_nom_orig = n.c.lines.static.s_nom.copy()
        p_nom_orig = n.c.links.static.p_nom.copy()

        n.c.lines.static.loc[ext_i, "s_nom"] = n.c.lines.static.loc[ext_i, "s_nom_opt"]
        n.c.lines.static.loc[ext_i, "s_nom_extendable"] = False

        n.c.links.static.loc[ext_links_to_fix_b, "p_nom"] = n.c.links.static.loc[
            ext_links_to_fix_b, "p_nom_opt"
        ]
        n.c.links.static.loc[ext_links_to_fix_b, "p_nom_extendable"] = False

        discretize_branch_components(
            n,
            line_unit_size,
            link_unit_size,
            line_threshold,
            link_threshold,
            fractional_last_unit_size,
        )

        n.calculate_dependent_values()
        status, condition = n.optimize(snapshots, **kwargs)

        n.c.lines.static.loc[ext_i, "s_nom"] = s_nom_orig.loc[ext_i]
        n.c.lines.static.loc[ext_i, "s_nom_extendable"] = True

        n.c.links.static.loc[ext_links_to_fix_b, "p_nom"] = p_nom_orig.loc[
            ext_links_to_fix_b
        ]
        n.c.links.static.loc[ext_links_to_fix_b, "p_nom_extendable"] = True

        ## add costs of additional infrastructure to objective value of last iteration
        obj_links = (
            n.c.links.periodized_cost.to_series()
            * n.c.links.static.eval("p_nom_opt - p_nom_min")
        )[ext_links_to_fix_b].sum()
        obj_lines = (
            n.c.lines.periodized_cost.to_series()
            * n.c.lines.static.eval("s_nom_opt - s_nom_min")
        ).sum()
        n._objective += obj_links + obj_lines
        n._objective_constant -= obj_links + obj_lines

        return status, condition

    def optimize_security_constrained(
        self,
        snapshots: Sequence | None = None,
        branch_outages: Sequence | pd.Index | pd.MultiIndex | None = None,
        multi_investment_periods: bool = False,
        model_kwargs: dict | None = None,
        objective_scaling: float = 1.0,
        *,
        outages: pd.MultiIndex | None = None,
        slack_weights: str | pd.Series | dict | None = None,
        limit_response: bool = False,
        **kwargs: Any,
    ) -> tuple[str, str]:
        """Compute Security-Constrained Linear Optimal Power Flow (SCLOPF).

        This ensures that no branch is overloaded even given the outages.

        Parameters
        ----------
        snapshots : list-like, optional
            Set of snapshots to consider in the optimization. The default is None.
        branch_outages : list-like/pandas.Index/pandas.MultiIndex, optional
            Subset of passive branches to consider as possible outages. If a list
            or a pandas.Index is passed, it is assumed to identify lines. If a
            multiindex is passed, its first level has to contain the component names,
            the second the assets. The default None results in all passive branches
            to be considered. For stochastic networks, outages are identified by
            asset name and applied in all scenarios, using the branch outage
            distribution factors of the first scenario. Explicitly passed outages
            that are not active in any optimized period raise a `ValueError`.
        multi_investment_periods : bool, default False
            Whether to optimise as a single investment period or to optimise in multiple
            investment periods. Then, snapshots should be a `pd.MultiIndex`. The
            security constraints are added per investment period and sub-network,
            using the topology and active branches of that period.
        model_kwargs : dict, optional
            Keyword arguments used by `linopy.Model`, such as `solver_dir` or `chunk`.
            Defaults to module wide option (default: {}). See
            `https://go.pypsa.org/options-params` for more information.
        objective_scaling : float, default 1.0
            Factor applied to all objective coefficients in the solver, see
            `n.optimize.create_model`.
        outages : pandas.MultiIndex, optional
            Passive branches, generators and links to consider as possible
            outages, as an alternative to `branch_outages`. The first level has
            to contain the component names, the second the assets. After the
            outage of a generator or a link, the generators of each affected
            sub-network balance the lost power in shares given by
            `slack_weights`. Links need two buses and a constant efficiency.
        slack_weights : str, pandas.Series or dict, optional
            Weight of each generator in balancing the power of a lost
            generator or link, required for their outages. Either "p_nom" or a
            weight per generator. Generators without a weight do not respond.
        limit_response : bool, default False
            Whether the generators that balance the lost power must stay
            within their dispatch limits after the outage. Committable
            generators are not limited.
        **kwargs:
            Keyword argument used by `linopy.Model.solve`, such as `solver_name`,
            `problem_fn` or solver options directly passed to the solver.

        """
        # Handle default parameters from options
        if model_kwargs is None:
            model_kwargs = options.params.optimize.model_kwargs.copy()

        n = self._n

        unit_outages = pd.MultiIndex.from_arrays([[], []])
        if outages is not None:
            if branch_outages is not None:
                msg = "Pass either `branch_outages` or `outages`, not both."
                raise ValueError(msg)
            supported = {*n.passive_branch_components, "Generator", "Link"}
            if unsupported := set(outages.unique(0)) - supported:
                msg = f"Outages are not supported for the components: {unsupported}"
                raise ValueError(msg)
            is_unit = outages.get_level_values(0).isin(["Generator", "Link"])
            unit_outages = outages[is_unit]
            branch_outages = outages[~is_unit]

        all_passive_branches = n.passive_branches().index
        if n.has_scenarios:
            all_passive_branches = all_passive_branches.droplevel("scenario").unique()

        branches: pd.Index
        if branch_outages is None:
            branches = all_passive_branches
        elif isinstance(branch_outages, pd.MultiIndex):
            branches = branch_outages
        else:
            branches = pd.MultiIndex.from_product([("Line",), branch_outages])

        if diff := set(branches) - set(all_passive_branches):
            msg = f"The following passive branches are not in the network: {diff}"
            raise ValueError(msg)

        if not len(all_passive_branches):
            return n.optimize(
                snapshots,
                multi_investment_periods=multi_investment_periods,
                model_kwargs=model_kwargs,
                objective_scaling=objective_scaling,
                **kwargs,
            )

        sns = as_index(n, snapshots, "snapshots")
        periods = sns.unique("period") if multi_investment_periods else None
        active = {c: n.c[c]._active_names(periods) for c in branches.unique(0)}
        inactive = {(c, name) for c, name in branches if name not in active[c]}
        if branch_outages is not None and inactive:
            msg = (
                "The following branch outages are not active in any optimized "
                f"investment period: {inactive}"
            )
            raise ValueError(msg)

        n_topology = n.get_scenario(n.scenarios[0]) if n.has_scenarios else n
        weights = pd.Series(dtype=float)
        if len(unit_outages):
            weights = _unit_slack_weights(n_topology, slack_weights)
            active = {c: n.c[c]._active_names(periods) for c in unit_outages.unique(0)}
            if diff := {(c, name) for c, name in unit_outages if name not in active[c]}:
                msg = (
                    "The following generator and link outages are not active in "
                    f"any optimized investment period: {diff}"
                )
                raise ValueError(msg)
            if "Link" in unit_outages.unique(0):
                links = unit_outages.get_loc_level("Link")[1]
                _check_link_outages(n_topology, links)

        m = n.optimize.create_model(
            snapshots=snapshots,
            multi_investment_periods=multi_investment_periods,
            objective_scaling=objective_scaling,
            **model_kwargs,
        )

        for period, period_sns in n.optimize._window.iter_periods():
            if period is None:
                if n.has_scenarios:
                    n_topology.determine_network_topology()
                selection, suffix = {}, ""
            else:
                n_topology.determine_network_topology(
                    investment_period=period, skip_isolated_buses=True
                )
                selection, suffix = {"snapshot": period_sns}, f"-period-{period}"
            active = {
                c: n_topology.c[c]._active_names(period)
                for c in ("Generator", *unit_outages.unique(0))
            }
            units = unit_outages[[name in active[c] for c, name in unit_outages]]
            period_weights = weights.where(weights.index.isin(active["Generator"]), 0.0)
            for sub_network in n_topology.c.sub_networks.static.obj:
                added_flows = chain(
                    _branch_outage_flows(m, sub_network, branches, selection),
                    _unit_outage_flows(
                        m,
                        sub_network,
                        units,
                        period_weights,
                        selection,
                        limit_response=limit_response,
                    ),
                )
                _add_security_constraints(
                    m, sub_network, added_flows, selection, suffix
                )

        return n.optimize.solve_model(**kwargs)

    def optimize_with_rolling_horizon(
        self,
        snapshots: Sequence | None = None,
        horizon: int = 100,
        overlap: int = 0,
        consistency_check: bool = True,
        **kwargs: Any,
    ) -> Network:
        """Optimizes the network in a rolling horizon fashion.

        Each window starts from the state left by the previous one: the storage
        levels of stores and storage units, and the dispatch and commitment
        status of all components for the ramp and unit commitment constraints.

        Finite `e_sum_min` and `e_sum_max` limits of generators, links,
        processes and stores refer to the whole set of
        `snapshots`. Each window is given the part of them that is still open:
        the energy produced in previous windows is subtracted, and so is the
        energy that can at most (`e_sum_min`) or must at least (`e_sum_max`) be
        produced in later windows. Without foresight the resulting dispatch
        pattern depends on the order of the windows. A `ValueError` is raised if
        this energy is unbounded, e.g. for an extendable component with
        `p_nom_max=inf` or for a store with `max_hours=inf`. If limits are tracked, a
        `RuntimeError` is raised as soon as a window fails to solve. Otherwise,
        a failed window only logs a warning.

        Parameters
        ----------
        snapshots : list-like
            Set of snapshots to consider in the optimization. The default is None.
        horizon : int
            Number of snapshots to consider in each iteration. Defaults to 100.
        overlap : int
            Number of snapshots to overlap between two iterations. Defaults to 0.
        consistency_check : bool
            Whether to run the consistency check once for the whole network
            before the first window. The windows themselves skip it. Defaults
            to True.
        **kwargs:
            Keyword argument used by `linopy.Model.solve`, such as `solver_name`.
            Unless `io_api` or `problem_fn` is given, `io_api="direct"` is used
            for solvers that support linopy's direct API, which avoids writing
            and reading a problem file for every window.

        """
        n = self._n
        if snapshots is None:
            snapshots = n.snapshots

        if horizon <= overlap:
            msg = "overlap must be smaller than horizon"
            raise ValueError(msg)

        if consistency_check:
            n.consistency_check(strict=OPTIMIZE_STRICT_CHECKS)

        stores = n.c.stores
        cycles_max = stores.static.cycles_max.copy()
        track_cycles = (cycles_max < np.inf).any()

        starting_points = range(0, len(snapshots), horizon - overlap)
        weights = _energy_weightings(n, kwargs.get("multi_investment_periods", False))
        tracked = (
            []
            if len(starting_points) == 1
            else _all_tracked_limits(n, weights, snapshots)
        )

        solver_name = kwargs.get("solver_name") or options.params.optimize.solver_name
        if (
            kwargs.keys().isdisjoint({"io_api", "problem_fn"})
            and solver_name in available_solvers
            and Solver.from_name(solver_name).supports(SolverFeature.DIRECT_API)
        ):
            kwargs["io_api"] = "direct"

        try:
            for i, start in enumerate(starting_points):
                end = min(len(snapshots), start + horizon)
                sns = snapshots[start:end]
                logger.info(
                    "Optimizing network for snapshot horizon [%s:%s] (%s/%s).",
                    sns[0],
                    sns[-1],
                    i + 1,
                    len(starting_points),
                )

                if i:
                    prev, first = snapshots[start - 1], sns[:1]
                    eh = n.snapshot_weightings.stores.loc[first].iloc[0]
                    for c, attr, level in _STORAGE_LEVELS:
                        loss = n.c[c]._as_dynamic("standing_loss", first).iloc[0]
                        level_prev = n.c[c].dynamic[level].loc[prev]
                        n.c[c].static[attr] = level_prev * (1 - loss) ** eh
                done, rest = snapshots[:start], snapshots[end:]
                for name, attr, original, later in tracked:
                    c = n.c[name]
                    used = _energy(c, weights, done)
                    c.static[attr] = original - used - later.loc[rest].sum()

                # count the cycles of previous windows against `cycles_max`
                eh = n.snapshot_weightings.stores.loc[done]
                discharge = stores.dynamic.p_dispatch.loc[done]
                used = discharge.mul(eh, axis=0).sum() / stores.static.e_nom_opt
                remaining = cycles_max.sub(used.fillna(0), fill_value=0)
                stores.static.cycles_max = remaining.clip(lower=0)

                status, condition = n.optimize(sns, consistency_check=False, **kwargs)
                if status != "ok":
                    if tracked or track_cycles:
                        msg = (
                            f"Optimization of window [{sns[0]}:{sns[-1]}] failed "
                            f"with status {status} and condition {condition}. The "
                            "volume limits of later windows cannot be tracked."
                        )
                        raise RuntimeError(msg)
                    logger.warning(
                        "Optimization failed with status %s and condition %s",
                        status,
                        condition,
                    )
        finally:
            for name, attr, original, _ in tracked:
                n.c[name].static[attr] = original
            stores.static.cycles_max = cycles_max
        return n

    def optimize_and_run_non_linear_powerflow(
        self,
        snapshots: Sequence | None = None,
        skip_pre: bool = False,
        x_tol: float = 1e-06,
        use_seed: bool = False,
        distribute_slack: bool = False,
        slack_weights: str = "p_set",
        **kwargs: Any,
    ) -> dict:
        """Optimizes the network and then performs a non-linear power flow for all snapshots.

        Parameters
        ----------
        snapshots : Sequence | None, optional
            Set of snapshots to consider in the optimization and power flow.
            If None, uses all snapshots in the network.
        skip_pre : bool, optional
            Skip the preliminary steps of the power flow, by default False.
        x_tol : float, optional
            Power flow convergence tolerance, by default 1e-06.
        use_seed : bool, optional
            Use the last solution as initial guess, by default False.
        distribute_slack : bool, optional
            Distribute slack power across generators, by default False.
        slack_weights : str, optional
            How to distribute slack power, by default 'p_set'.
        **kwargs : Any
            Keyword arguments passed to the optimize function.

        Returns
        -------
        Tuple[str, str, Dict]
            A tuple containing:
            - optimization status
            - optimization condition
            - dictionary of power flow results for all snapshots

        """
        n = self._n
        if snapshots is None:
            snapshots = n.snapshots

        n = self._n

        # Step 1: Optimize the network
        status, condition = n.optimize(snapshots, **kwargs)

        if status != "ok":
            logger.warning(
                "Optimization failed with status %s and condition %s",
                status,
                condition,
            )
            return {"status": status, "termination_condition": condition}

        for c in n.one_port_components | {"Process", "Link"}:
            n.c[c].dynamic["p_set"] = n.c[c].dynamic["p"]

        n.c.generators.static.control = "PV"
        for sub_network in n.c.sub_networks.static.obj:
            n.c.generators.static.loc[sub_network.slack_generator, "control"] = "Slack"
        # Need some PQ buses so that Jacobian doesn't break
        for sub_network in n.c.sub_networks.static.obj:
            generators = sub_network.c.generators.static.index
            other_generators = generators.difference([sub_network.slack_generator])
            if not other_generators.empty:
                n.c.generators.static.loc[other_generators[0], "control"] = "PQ"

        # Step 2: Perform non-linear power flow for all snapshots
        logger.info("Running non-linear power flow iteratively...")

        # Run non-linear power flow
        res = n.pf(
            snapshots=snapshots,
            skip_pre=skip_pre,
            x_tol=x_tol,
            use_seed=use_seed,
            distribute_slack=distribute_slack,
            slack_weights=slack_weights,
        )

        return dict(status=status, termination_condition=condition, **res)
