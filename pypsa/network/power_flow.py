# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Power flow functionality."""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Sequence
from operator import itemgetter
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import pandas as pd
from deprecation import deprecated
from numpy import ones, r_
from numpy.linalg import norm
from scipy.sparse import csc_matrix, csr_matrix, dok_matrix, issparse
from scipy.sparse import hstack as shstack
from scipy.sparse import vstack as svstack
from scipy.sparse.linalg import spsolve

from pypsa.common import (
    _scenarios_not_implemented,
    as_index,
    deprecated_common_kwargs,
)
from pypsa.components.common import invariant
from pypsa.definitions.structures import Dict
from pypsa.descriptors import _update_ports_component_attrs
from pypsa.network.abstract import _NetworkABC
from pypsa.network.graph import _cycle_matrix

if TYPE_CHECKING:
    from collections.abc import Callable

    from components import Network, SubNetwork
    from scipy.sparse import spmatrix

    from pypsa.components.store import ComponentsStore


def zsum(s: pd.Series, *args: Any, **kwargs: Any) -> Any:
    """Define a custom zsum function.

    Pandas 0.21.0 changes sum() behavior so that the result of applying sum
    over an empty DataFrame is NaN.

    Meant to be set as pd.Series.zsum = zsum.
    """
    # TODO Remove
    return 0 if s.empty else s.sum(*args, **kwargs)


pd.Series.zsum = zsum

logger = logging.getLogger(__name__)


def normed(s: pd.Series) -> pd.Series:
    """Normalize a series by its sum."""
    return s / s.sum()


def real(X: pd.Series) -> pd.Series:
    """Return the real part of a series."""
    return np.real(X.to_numpy())


def imag(X: pd.Series) -> pd.Series:
    """Return the imaginary part of a series."""
    return np.imag(X.to_numpy())


def _allocate_pf_outputs(n: Network, linear: bool = False) -> None:
    to_allocate = {
        "Generator": ["p"],
        "Load": ["p"],
        "StorageUnit": ["p"],
        "Store": ["p"],
        "ShuntImpedance": ["p"],
        "Bus": ["p", "v_ang", "v_mag_pu"],
        **{c: ["p" + port for port in n.c[c].ports] for c in n.branch_components},
    }

    if not linear:
        for component, attrs in to_allocate.items():
            if "p" in attrs:
                attrs.append("q")
            if "p0" in attrs and component in n.passive_branch_components:
                attrs.extend(["q0", "q1"])

    allocate_series_dataframes(n, to_allocate)


def _calculate_controllable_nodal_power_balance(
    sub_network: SubNetwork,
    network: Network,
    snapshots: Sequence,
    buses_o: Sequence,
) -> None:
    for power in ("q", "p"):
        # allow all one ports to dispatch as set
        for c in sub_network.components:
            if c.name not in network.controllable_one_port_components:
                continue
            c_n_set = network.get_switchable_as_dense(
                c.name,
                power + "_set",
                snapshots,
                c.static.query("active").index.unique("name"),
            )
            network.c[c.name].dynamic[power].loc[
                snapshots, c.static.query("active").index
            ] = c_n_set

        # set the power injection at each node from controllable components
        network.c.buses.dynamic[power].loc[snapshots, buses_o] = sum(
            (
                (
                    c.dynamic[power].loc[snapshots, c.static.query("active").index]
                    * c.static.loc[c.static.query("active").index, "sign"]
                )
                .T.groupby(c.static.loc[c.static.query("active").index, "bus"])
                .sum()
                .T.reindex(columns=buses_o, fill_value=0.0)
            )
            for c in sub_network.components[network.controllable_one_port_components]
            if not c.empty
        )

        if power == "p":
            network.c.buses.dynamic[power].loc[snapshots, buses_o] += sum(
                -c.dynamic[power + str(i)]
                .loc[snapshots]
                .T.groupby(c.static[f"bus{str(i)}"])
                .sum()
                .T.reindex(columns=buses_o, fill_value=0)
                for c in network.components[network.controllable_branch_components]
                for i in [int(col[3:]) for col in c.static.columns if col[:3] == "bus"]
                if not c.empty
            )


def _network_prepare_and_run_pf(
    n: Network,
    snapshots: Sequence | None,
    skip_pre: bool,
    linear: bool = False,
    distribute_slack: bool = False,
    slack_weights: str | dict = "p_set",
    **kwargs: Any,
) -> Dict | None:
    # TODO this needs to be refactored
    if linear:
        sub_network_pf_fun: Callable = SubNetworkPowerFlowMixin.lpf
        sub_network_prepare_fun: Callable = SubNetworkPowerFlowMixin.calculate_B_H
    else:
        sub_network_pf_fun: Callable = SubNetworkPowerFlowMixin.pf  # type: ignore
        sub_network_prepare_fun: Callable = SubNetworkPowerFlowMixin.calculate_Y  # type: ignore

    if not skip_pre:
        n.determine_network_topology()
        n.calculate_dependent_values()
        _allocate_pf_outputs(n, linear)

    sns = as_index(n, snapshots, "snapshots")

    # deal with links
    if not n.c.links.static.empty:
        p_set = n.get_switchable_as_dense("Link", "p_set", sns)
        n.c.links.dynamic.p0.loc[sns] = p_set.loc[sns]
        for i in ["1"] + n.c.links.additional_ports:
            eff_name = "efficiency" if i == "1" else f"efficiency{i}"
            efficiency = n.get_switchable_as_dense("Link", eff_name, sns)
            links = n.c.links.static.index[n.c.links.static[f"bus{i}"] != ""]
            n.c.links.dynamic[f"p{i}"].loc[sns, links] = (
                -n.c.links.dynamic.p0.loc[sns, links] * efficiency.loc[sns, links]
            )

    # deal with processes
    if not n.c.processes.static.empty:
        p_set = n.get_switchable_as_dense("Process", "p_set", sns)
        for i in n.c.processes.ports:
            rate = n.get_switchable_as_dense("Process", f"rate{i}", sns)
            processes = n.c.processes.static.index[
                n.c.processes.static[f"bus{i}"] != ""
            ]
            n.c.processes.dynamic[f"p{i}"].loc[sns, processes] = (
                -p_set.loc[sns, processes] * rate.loc[sns, processes]
            )

    itdf = pd.DataFrame(index=sns, columns=n.c.sub_networks.static.index, dtype=int)
    difdf = pd.DataFrame(index=sns, columns=n.c.sub_networks.static.index)
    cnvdf = pd.DataFrame(index=sns, columns=n.c.sub_networks.static.index, dtype=bool)
    for sub_network in n.c.sub_networks.static.obj:
        if not skip_pre:
            sub_network.find_bus_controls()

            branches_i = sub_network.branches_i(active_only=True)
            if len(branches_i) > 0:
                sub_network_prepare_fun(sub_network, skip_pre=True)

        if isinstance(slack_weights, dict):
            sn_slack_weights = slack_weights[sub_network.name]
        else:
            sn_slack_weights = slack_weights

        if isinstance(sn_slack_weights, dict):
            sn_slack_weights = pd.Series(sn_slack_weights)

        if linear:
            sub_network_pf_fun(
                sub_network,
                snapshots=sns,
                skip_pre=True,
                distribute_slack=distribute_slack,
                slack_weights=sn_slack_weights,
                **kwargs,
            )

        elif len(sub_network.c.buses.static) <= 1:
            (
                itdf[sub_network.name],
                difdf[sub_network.name],
                cnvdf[sub_network.name],
            ) = sub_network_pf_singlebus(
                sub_network,
                snapshots=sns,
                skip_pre=True,
                distribute_slack=distribute_slack,
                slack_weights=sn_slack_weights,
            )
        else:
            (
                itdf[sub_network.name],
                difdf[sub_network.name],
                cnvdf[sub_network.name],
            ) = sub_network_pf_fun(
                sub_network,
                snapshots=sns,
                skip_pre=True,
                distribute_slack=distribute_slack,
                slack_weights=sn_slack_weights,
                **kwargs,
            )
    if not linear:
        return Dict({"n_iter": itdf, "error": difdf, "converged": cnvdf})
    return None


def allocate_series_dataframes(n: Network, series: dict) -> None:
    """Populate time-varying outputs with default values.

    Parameters
    ----------
    n : pypsa.Network
        Network instance.
    series : dict
        Dictionary of components and their attributes to populate (see example)

    Examples
    --------
    >>> allocate_series_dataframes(n, {'Generator': ['p'], 'Load': ['p']})

    """
    for component, attributes in series.items():
        static = n.c[component].static
        dynamic = n.c[component].dynamic

        for attr in attributes:
            dynamic[attr] = dynamic[attr].reindex(
                columns=static.index,
                fill_value=n.components[component]["defaults"].at[attr, "default"],
            )


def newton_raphson_sparse(
    f: Callable,
    guess: np.ndarray,
    dfdx: Callable,
    x_tol: float = 1e-10,
    lim_iter: int = 100,
    distribute_slack: bool = False,
    slack_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, int, Any, bool]:
    """Solve f(x) = 0 with initial guess for x and dfdx(x).

    dfdx(x) should return a sparse Jacobian.  Terminate if error on norm
    of f(x) is < x_tol or there were more than lim_iter iterations.
    """
    slack_args = {"distribute_slack": distribute_slack, "slack_weights": slack_weights}
    converged = False
    n_iter = 0
    F = f(guess, **slack_args)
    diff = norm(F, np.inf)

    logger.debug("Error at iteration %d: %f", n_iter, diff)

    while diff > x_tol and n_iter < lim_iter:
        n_iter += 1

        guess = guess - spsolve(dfdx(guess, **slack_args), F)

        F = f(guess, **slack_args)
        diff = norm(F, np.inf)

        logger.debug("Error at iteration %d: %f", n_iter, diff)

    if diff > x_tol:
        logger.warning(
            'Warning, we didn\'t reach the required tolerance within %d iterations, error is at %f. See the section "Troubleshooting" in the documentation for tips to fix this. ',
            n_iter,
            diff,
        )
    elif not np.isnan(diff):
        converged = True

    return guess, n_iter, diff, converged


def sub_network_pf_singlebus(
    sub_network: SubNetwork,
    snapshots: Sequence | None = None,
    skip_pre: float = False,
    distribute_slack: bool = False,
    slack_weights: str | pd.Series = "p_set",
    linear: bool = False,
) -> tuple[int, float, bool]:
    """Non-linear power flow for a sub-network consiting of a single bus.

    Parameters
    ----------
    sub_network : pypsa.SubNetwork
        The sub-network to run the power flow on.
    snapshots : list-like|single snapshot
        A subset or an elements of n.snapshots on which to run
        the power flow, defaults to n.snapshots
    skip_pre: bool, default False
        Skip the preliminary steps of computing topology, calculating dependent values and finding bus controls.
    distribute_slack : bool, default False
        If `True`, distribute the slack power across generators proportional to generator dispatch by default
        or according to the distribution scheme provided in `slack_weights`.
        If `False` only the slack generator takes up the slack.
    slack_weights : pandas.Series|str, default 'p_set'
        Distribution scheme describing how to determine the fraction of the total slack power
        a bus of the sub-network takes up. Default is to distribute proportional to generator dispatch
        ('p_set'). Another option is to distribute proportional to (optimised) nominal capacity ('p_nom' or 'p_nom_opt').
        Custom weights can be provided via a pandas.Series/dict
        that has the generators of the single bus as index/keys.
    linear : bool, default False
        If `True`, use linear power flow instead of non-linear power flow.

    """
    sns = as_index(sub_network.n, snapshots, "snapshots")
    n = sub_network.n
    logger.info(
        "Balancing power on single-bus sub-network %s for snapshots %s",
        sub_network,
        snapshots,
    )

    if not skip_pre:
        sub_network.find_bus_controls()
        _allocate_pf_outputs(n, linear=False)

    if isinstance(slack_weights, dict):
        slack_weights = pd.Series(slack_weights)

    buses_o = sub_network.buses_o

    _calculate_controllable_nodal_power_balance(sub_network, n, sns, buses_o)

    v_mag_pu_set = n.get_switchable_as_dense("Bus", "v_mag_pu_set", sns)
    n.c.buses.dynamic.v_mag_pu.loc[sns, sub_network.slack_bus] = v_mag_pu_set.loc[
        :, sub_network.slack_bus
    ]
    n.c.buses.dynamic.v_ang.loc[sns, sub_network.slack_bus] = 0.0

    if distribute_slack:
        gens = sub_network.c.generators.static.index
        if isinstance(slack_weights, pd.Series):
            weights = slack_weights.reindex(gens)
        elif slack_weights in ["p_nom", "p_nom_opt"]:
            weights = n.c.generators.static.loc[gens, slack_weights]
        elif slack_weights == "p_set":
            weights = n.get_switchable_as_dense("Generator", "p_set", sns, gens)
        else:
            msg = f"Invalid slack weights {slack_weights!r}."
            raise ValueError(msg)
        if isinstance(weights, pd.Series):
            weights = pd.DataFrame(weights.to_dict(), index=sns)
        shares = weights.div(weights.sum(axis=1), axis=0).fillna(0)

        imbalance = -n.c.buses.dynamic.p.loc[sns, sub_network.slack_bus]
        unassigned = (shares.sum(axis=1) == 0) & (imbalance != 0)
        if unassigned.any():
            msg = (
                f"Invalid slack weights! All slack weights at bus {sub_network.slack_bus} "
                f"are zero for snapshots {unassigned.index[unassigned].tolist()}."
            )
            raise ValueError(msg)
        n.c.generators.dynamic.p.loc[sns, gens] += shares.multiply(imbalance, axis=0)
    else:
        n.c.generators.dynamic.p.loc[sns, sub_network.slack_generator] -= (
            n.c.buses.dynamic.p.loc[sns, sub_network.slack_bus]
        )  # fmt: skip

    n.c.generators.dynamic.q.loc[sns, sub_network.slack_generator] -= (
        n.c.buses.dynamic.q.loc[sns, sub_network.slack_bus]
    )  # fmt: skip

    n.c.buses.dynamic.p.loc[sns, sub_network.slack_bus] = 0.0
    n.c.buses.dynamic.q.loc[sns, sub_network.slack_bus] = 0.0

    return 0, 0.0, True  # dummy substitute for newton raphson output


def _warn_type_param_override(
    component: str, current: pd.DataFrame, new: pd.DataFrame, attrs: list[str]
) -> None:
    """Warn if non-default manual impedance values are overridden by a standard type."""
    differs = (current[attrs].to_numpy() != 0) & ~np.isclose(current[attrs], new[attrs])
    overridden = current.index[differs.any(axis=1)]
    if not overridden.empty:
        logger.warning(
            "%s %s have a 'type' set; the manually provided values for %s are "
            "overridden by the standard type. Set 'type' to \"\" to keep manual values.",
            component,
            overridden.tolist(),
            ", ".join(attrs),
        )


def apply_line_types(n: Network) -> None:
    """Calculate line electrical parameters x, r, b, g from standard types."""
    lines_with_types_b = n.c.lines.static.type != ""
    if lines_with_types_b.zsum() == 0:
        return

    # Get unique line types from lines
    line_types_used = n.c.lines.static.loc[lines_with_types_b, "type"].unique()

    missing_types = pd.Index(line_types_used).difference(n.c.line_types.names)

    if not missing_types.empty:
        msg = f"The type(s) {', '.join(missing_types)} do(es) not exist in n.c.line_types.static"
        raise ValueError(msg)

    lines = n.c.lines.static.loc[
        lines_with_types_b, ["type", "length", "num_parallel"]
    ].copy()

    if n.has_scenarios:
        # For stochastic network, use the first scenario's line types
        # User changes across line type data are caught by the consistency check
        line_types_to_use = n.c.line_types.static.xs(
            n.c.line_types.static.index.get_level_values(0)[0], level=0
        )
        lines = lines.join(line_types_to_use, on="type")
    else:
        lines = lines.join(n.c.line_types.static, on="type")

    for attr in ["r", "x"]:
        lines[attr] = (
            lines[attr + "_per_length"] * lines["length"] / lines["num_parallel"]
        )
    lines["b"] = (
        2
        * np.pi
        * 1e-9
        * lines["f_nom"]
        * lines["c_per_length"]
        * lines["length"]
        * lines["num_parallel"]
    )

    # now set calculated values on live lines
    line_attrs = ["r", "x", "b"]
    _warn_type_param_override(
        "Line(s)", n.c.lines.static.loc[lines_with_types_b], lines, line_attrs
    )
    for attr in line_attrs:
        n.c.lines.static.loc[lines_with_types_b, attr] = lines[attr]


def apply_transformer_types(n: Network) -> None:
    """Calculate transformer electrical parameters x, r, b, g from standard types."""
    trafos_with_types_b = n.c.transformers.static.type != ""
    if trafos_with_types_b.zsum() == 0:
        return

    transformer_types_used = n.c.transformers.static.loc[
        trafos_with_types_b, "type"
    ].unique()
    missing_types = pd.Index(transformer_types_used).difference(
        n.c.transformer_types.names
    )

    if not missing_types.empty:
        msg = (
            f"The type(s) {', '.join(missing_types)} do(es) not exist in "
            f"n.transformer_types"
        )
        raise ValueError(msg)

    # Get a copy of the transformers data
    # Select columns that are NOT in transformer_types
    t = n.c.transformers.static.loc[
        trafos_with_types_b,
        [
            "type",
            "tap_position",
            "num_parallel",
        ],
    ].copy()

    if n.has_scenarios:
        # For stochastic network, use the first scenario's transformer types
        # User changes across type data are caught by the consistency check
        # TODO we should not broadcast types. This will be handled with properties in the coming releases.
        types_to_use = n.c.transformer_types.static.xs(n.scenarios[0], level="scenario")
        t = t.join(types_to_use, on="type")
    else:
        t = t.join(n.c.transformer_types.static, on="type")

    t["r"] = t["vscr"] / 100.0
    t["x"] = np.sqrt((t["vsc"] / 100.0) ** 2 - t["r"] ** 2)

    # NB: b and g are per unit of s_nom
    t["g"] = t["pfe"] / (1000.0 * t["s_nom"])

    # for some bizarre reason, some of the standard types in pandapower have i0^2 < g^2
    t["b"] = -np.sqrt(((t["i0"] / 100.0) ** 2 - t["g"] ** 2).clip(lower=0))

    for attr in ["r", "x"]:
        t[attr] /= t["num_parallel"]

    for attr in ["b", "g"]:
        t[attr] *= t["num_parallel"]

    # deal with tap positions

    t["tap_ratio"] = 1.0 + (t["tap_position"] - t["tap_neutral"]) * (
        t["tap_step"] / 100.0
    )

    # now set calculated values on live transformers
    attrs = ["r", "x", "g", "b", "phase_shift", "s_nom", "tap_side", "tap_ratio"]
    _warn_type_param_override(
        "Transformer(s)",
        n.c.transformers.static.loc[trafos_with_types_b],
        t,
        ["r", "x", "g", "b", "s_nom"],
    )
    n.c.transformers.static.loc[trafos_with_types_b, attrs] = t[attrs].astype(
        n.c.transformers.static[attrs].dtypes
    )

    # TODO: status, rate_A


def wye_to_delta(
    z1: float,
    z2: float,
    z3: float,
) -> tuple[float, float, float]:
    """Follows http://home.earthlink.net/~w6rmk/math/wyedelta.html.

    Parameters
    ----------
    z1 : float
        First impedance value
    z2 : float
        Second impedance value
    z3 : float
        Third impedance value

    Returns
    -------
    tuple[float, float, float]:
        A tuple containing the three transformed impedance values

    """
    summand = z1 * z2 + z2 * z3 + z3 * z1
    return (summand / z2, summand / z1, summand / z3)


def apply_transformer_t_model(n: Network) -> None:
    """Convert given T-model parameters to PI-model parameters.

    Notes
    -----
    Uses wye-delta transformation.

    """
    z_series = n.c.transformers.static.r_pu + 1j * n.c.transformers.static.x_pu
    y_shunt = n.c.transformers.static.g_pu + 1j * n.c.transformers.static.b_pu

    ts_b = (n.c.transformers.static.model == "t") & (y_shunt != 0.0)

    if ts_b.zsum() == 0:
        return

    za, zb, zc = wye_to_delta(
        z_series.loc[ts_b] / 2, z_series.loc[ts_b] / 2, 1 / y_shunt.loc[ts_b]
    )

    n.c.transformers.static.loc[ts_b, "r_pu"] = real(zc)
    n.c.transformers.static.loc[ts_b, "x_pu"] = imag(zc)
    n.c.transformers.static.loc[ts_b, "g_pu"] = real(2 / za)
    n.c.transformers.static.loc[ts_b, "b_pu"] = imag(2 / za)


@deprecated(
    deprecated_in="1.5.0",
    removed_in="2.0.0",
    details="The function is unused and will be removed without replacement.",
)
def aggregate_multi_graph(sub_network: SubNetwork) -> None:
    """Aggregate branches between same buses.

    !!! warning "Deprecated in <!-- md:badge-version v1.5.0 -->"

        Will be removed in PyPSA 2.0 without replacement.

    Instead a single branch with aggregated properties (e.g. s_nom is
    summed, length is averaged) is created.
    """
    n = sub_network.n

    count = 0
    seen = []
    graph = sub_network.graph()
    for u, v in graph.edges():
        if (u, v) in seen:
            continue
        line_objs = list(graph.adj[u][v].keys())
        if len(line_objs) > 1:
            lines = n.c.lines.static.loc[[line[1] for line in line_objs]]
            attr_inv = ["x", "r"]
            attr_sum = ["s_nom", "b", "g", "s_nom_max", "s_nom_min"]
            attr_mean = ["capital_cost", "length", "terrain_factor"]

            aggregated = {attr: 1.0 / (1.0 / lines[attr]).sum() for attr in attr_inv}
            for attr in attr_sum:
                aggregated[attr] = lines[attr].sum()

            for attr in attr_mean:
                aggregated[attr] = lines[attr].mean()

            count += len(line_objs) - 1

            # remove all but first line
            for line in line_objs[1:]:
                n.remove("Line", line[1])

            rep = line_objs[0]

            for key, value in aggregated.items():
                setattr(rep, key, value)

            seen.append((u, v))

    logger.info(
        "Removed %d excess lines from sub-network %s and replaced with aggregated lines",
        count,
        sub_network.name,
    )


def find_tree(sub_network: SubNetwork, weight: str = "x_pu") -> None:
    """Get the spanning tree of the graph.

    Choose the node with the highest degree as a central "tree slack" and then see for
    each branch which paths from the slack to each node go through the branch.
    """
    branches_bus0 = sub_network.branches()["bus0"]
    branches_i = branches_bus0.index
    buses_i = sub_network.c.buses.static.index

    graph = sub_network.graph(weight=weight, inf_weight=1.0)
    sub_network.tree = nx.minimum_spanning_tree(graph)

    # find bus with highest degree to use as slack
    tree_slack_bus, slack_degree = max(sub_network.tree.degree(), key=itemgetter(1))
    logger.debug("Tree slack bus is %s with degree %d.", tree_slack_bus, slack_degree)

    # determine which buses are supplied in tree through branch from slack

    # matrix to store tree structure
    sub_network.T = dok_matrix((len(branches_i), len(buses_i)))

    for j, bus in enumerate(buses_i):
        path = nx.shortest_path(sub_network.tree, bus, tree_slack_bus)
        for i in range(len(path) - 1):
            branch = next(iter(graph[path[i]][path[i + 1]].keys()))
            branch_i = branches_i.get_loc(branch)
            sign = +1 if branches_bus0.iat[branch_i] == path[i] else -1
            sub_network.T[branch_i, j] = sign


def find_cycles(
    sub_network: SubNetwork,
    weight: str = "x_pu",
    cycle_basis_method: str = "bfs-refined",
) -> None:
    """Find all cycles in the sub_network and record them in sub_network.C.

    The cycle basis is constructed with ``cycle_basis_method``, which collects
    the cycles with more than 2 edges; then the 2-edge cycles from the
    MultiGraph must be collected separately (for cases where there are multiple
    lines between the same pairs of buses).

    Cycles with inactive branches and infinite impedance are skipped.

    Parameters
    ----------
    sub_network : SubNetwork
        Sub-network for which to construct the cycle basis.
    weight : str, default "x_pu"
        Branch attribute used to exclude infinite-impedance branches.
    cycle_basis_method : str, default "bfs-refined"
        Method used to construct the cycle basis, either ``"bfs-refined"`` or
        ``"paton"``.

    """
    branches = sub_network.branches()
    buses_i = sub_network.c.buses.static.index
    if sub_network.n.has_scenarios:
        buses_i = buses_i.unique("name")
        if not branches.empty:
            branches = branches.xs(sub_network.n.scenarios[0], level="scenario")
    finite = ~np.isinf(branches[weight]) if weight in branches else True
    edges = (branches["active"] & finite).astype(bool)
    sub_network.C = _cycle_matrix(
        buses_i, branches["bus0"], branches["bus1"], edges, cycle_basis_method
    )


def _susceptance_matrices(
    z: np.ndarray, K: csr_matrix
) -> tuple[np.ndarray, csr_matrix, csr_matrix]:
    """Return the susceptance of each branch, and the matrices `H` and `B` of the linear power flow.

    Parameters
    ----------
    z : numpy.ndarray
        The series impedance of each branch.
    K : scipy.sparse.csr_matrix
        The incidence matrix, buses by branches.

    """
    b = np.divide(1.0, z, out=np.full_like(z, np.inf), where=z != 0)
    b_diag = csr_matrix((b, (np.r_[: len(b)], np.r_[: len(b)])))
    H = b_diag * K.T
    return b, H, K * H


def _ptdf(B: csr_matrix, H: csr_matrix) -> np.ndarray:
    """Return the power transfer distribution factors, branches by buses.

    Parameters
    ----------
    B : scipy.sparse.csr_matrix
        The weighted Laplacian, buses by buses; the first bus is the slack.
    H : scipy.sparse.csr_matrix
        The susceptance times the transposed incidence, branches by buses.

    """
    n_pvpq = B.shape[0] - 1
    index = np.r_[:n_pvpq]
    identity = csc_matrix((np.ones(n_pvpq), (index, index)))
    B_inverse = spsolve(csc_matrix(B[1:, 1:]), identity)
    if issparse(B_inverse):
        B_inverse = B_inverse.toarray()
    elif B_inverse.shape == (1,):
        B_inverse = B_inverse.reshape((1, 1))
    B_inverse = np.hstack((np.zeros((n_pvpq, 1)), B_inverse))
    B_inverse = np.vstack((np.zeros(n_pvpq + 1), B_inverse))
    return H * B_inverse


def _bodf(PTDF: np.ndarray, K: csr_matrix) -> np.ndarray:
    """Return the branch outage distribution factors, branches by outaged branches.

    After the outage of branch `l`, the flow on branch `k` is its flow
    before plus `BODF[k, l]` times the flow on `l` before.

    Parameters
    ----------
    PTDF : numpy.ndarray
        The power transfer distribution factors, branches by buses.
    K : scipy.sparse.csr_matrix
        The incidence matrix, buses by branches.

    """
    num_branches = PTDF.shape[0]
    branch_PTDF = PTDF * K
    with np.errstate(divide="ignore"):
        denominator = csr_matrix(
            (
                1 / (1 - np.diag(branch_PTDF)),
                (np.r_[:num_branches], np.r_[:num_branches]),
            )
        )
    factors = branch_PTDF * denominator
    np.fill_diagonal(factors, -1)
    return factors


@deprecated_common_kwargs
def network_batch_lpf(n: Network, snapshots: Sequence | None = None) -> None:
    """Batched linear power flow with numpy.dot for several snapshots."""
    msg = "Batch linear power flow not supported yet."
    raise NotImplementedError(msg)


class NetworkPowerFlowMixin(_NetworkABC):
    """Mixin class for network power flow methods.

    Class inherits to [pypsa.Network][]. All attributes and methods can be used
    within any Network instance.
    """

    def calculate_dependent_values(self) -> None:
        """Calculate per unit impedances and append voltages to lines and shunt impedances."""
        apply_line_types(self)

        apply_transformer_types(self)

        buses = self.c.buses.static

        if self.has_scenarios:
            buses = buses.xs(self.scenarios[0], level="scenario")

        self.c.lines.static["v_nom"] = self.c.lines.static.bus0.map(buses.v_nom).astype(
            float
        )
        self.c.lines.static.loc[self.c.lines.static.carrier == "", "carrier"] = (
            self.c.lines.static.bus0.map(buses.carrier)
        )

        self.c.lines.static["x_pu"] = self.c.lines.static.x / (
            self.c.lines.static.v_nom**2
        )
        self.c.lines.static["r_pu"] = self.c.lines.static.r / (
            self.c.lines.static.v_nom**2
        )
        self.c.lines.static["b_pu"] = (
            self.c.lines.static.b * self.c.lines.static.v_nom**2
        )
        self.c.lines.static["g_pu"] = (
            self.c.lines.static.g * self.c.lines.static.v_nom**2
        )
        self.c.lines.static["x_pu_eff"] = self.c.lines.static["x_pu"]
        self.c.lines.static["r_pu_eff"] = self.c.lines.static["r_pu"]

        # convert transformer impedances from base power s_nom to base = 1 MVA
        self.c.transformers.static["x_pu"] = (
            self.c.transformers.static.x / self.c.transformers.static.s_nom
        )
        self.c.transformers.static["r_pu"] = (
            self.c.transformers.static.r / self.c.transformers.static.s_nom
        )
        self.c.transformers.static["b_pu"] = (
            self.c.transformers.static.b * self.c.transformers.static.s_nom
        )
        self.c.transformers.static["g_pu"] = (
            self.c.transformers.static.g * self.c.transformers.static.s_nom
        )
        self.c.transformers.static["x_pu_eff"] = (
            self.c.transformers.static["x_pu"] * self.c.transformers.static["tap_ratio"]
        )
        self.c.transformers.static["r_pu_eff"] = (
            self.c.transformers.static["r_pu"] * self.c.transformers.static["tap_ratio"]
        )

        apply_transformer_t_model(self)

        self.c.shunt_impedances.static["v_nom"] = (
            self.c.shunt_impedances.static["bus"].map(buses.v_nom).astype(float)
        )
        self.c.shunt_impedances.static["b_pu"] = (
            self.c.shunt_impedances.static.b * self.c.shunt_impedances.static.v_nom**2
        )
        self.c.shunt_impedances.static["g_pu"] = (
            self.c.shunt_impedances.static.g * self.c.shunt_impedances.static.v_nom**2
        )

        self.c.links.static.loc[self.c.links.static.carrier == "", "carrier"] = (
            self.c.links.static.bus0.map(buses.carrier)
        )

        self.c.stores.static.loc[self.c.stores.static.carrier == "", "carrier"] = (
            self.c.stores.static.bus.map(buses.carrier)
        )

        _update_ports_component_attrs(self)

    @_scenarios_not_implemented
    def lpf(
        n: Network,
        snapshots: Sequence | None = None,
        skip_pre: bool = False,
        distribute_slack: bool = False,
        slack_weights: str | dict = "p_set",
    ) -> None:
        """Linear power flow for generic network.

        Parameters
        ----------
        n : pypsa.Network
            The network to run the power flow on.
        snapshots : list-like|single snapshot
            A subset or an elements of n.snapshots on which to run
            the power flow, defaults to n.snapshots
        skip_pre : bool, default False
            Skip the preliminary steps of computing topology, calculating
            dependent values and finding bus controls.
        distribute_slack : bool, default False
            If `True`, distribute the slack power across generators proportional to generator dispatch by default
            or according to the distribution scheme provided in `slack_weights`.
            If `False` only the slack generator takes up the slack.
        slack_weights : dict|str, default 'p_set'
            Distribution scheme describing how to determine the fraction of the total slack power
            (of each sub network individually) a bus of the sub-network takes up.
            Default is to distribute proportional to generator dispatch ('p_set').
            Another option is to distribute proportional to (optimised) nominal capacity ('p_nom' or 'p_nom_opt').
            Custom weights can be specified via a dictionary that has a key for each
            sub-network index (`n.sub_networks.index`) and a
            pandas.Series/dict with buses or generators of the
            corresponding sub-network as index/keys.
            When specifying custom weights with buses as index/keys the slack power of a bus is distributed
            among its generators in proportion to their nominal capacity (`p_nom`) if given, otherwise evenly.

        """
        sns = as_index(n, snapshots, "snapshots")
        _network_prepare_and_run_pf(
            n,
            sns,
            skip_pre,
            linear=True,
            distribute_slack=distribute_slack,
            slack_weights=slack_weights,
        )

    @_scenarios_not_implemented
    def pf(
        n: Network,
        snapshots: Sequence | None = None,
        skip_pre: bool = False,
        x_tol: float = 1e-6,
        use_seed: bool = False,
        distribute_slack: bool = False,
        slack_weights: str = "p_set",
    ) -> Dict:
        """Full non-linear power flow for generic network.

        Parameters
        ----------
        n : pypsa.Network
            The network to run the power flow on.
        snapshots : list-like|single snapshot
            A subset or an elements of n.snapshots on which to run
            the power flow, defaults to n.snapshots
        skip_pre : bool, default False
            Skip the preliminary steps of computing topology, calculating dependent values and finding bus controls.
        x_tol: float
            Tolerance for Newton-Raphson power flow.
        use_seed : bool, default False
            Use a seed for the initial guess for the Newton-Raphson algorithm.
        distribute_slack : bool, default False
            If `True`, distribute the slack power across generators proportional to generator dispatch by default
            or according to the distribution scheme provided in `slack_weights`.
            If `alse` only the slack generator takes up the slack.
        slack_weights : dict|str, default 'p_set'
            Distribution scheme describing how to determine the fraction of the total slack power
            (of each sub network individually) a bus of the sub-network takes up.
            Default is to distribute proportional to generator dispatch ('p_set').
            Another option is to distribute proportional to (optimised) nominal capacity ('p_nom' or 'p_nom_opt').
            Custom weights can be specified via a dictionary that has a key for each
            sub-network index (`n.sub_networks.index`) and a
            pandas.Series/dict with buses or generators of the
            corresponding sub-network as index/keys.
            When specifying custom weights with buses as index/keys the slack power of a bus is distributed
            among its generators in proportion to their nominal capacity (`p_nom`) if given, otherwise evenly.

        Returns
        -------
        dict
            Dictionary with keys 'n_iter', 'converged', 'error' and dataframe
            values indicating number of iterations, convergence status, and
            iteration error for each snapshot (rows) and sub_network (columns)

        """
        return _network_prepare_and_run_pf(
            n,
            snapshots,
            skip_pre,
            linear=False,
            x_tol=x_tol,
            use_seed=use_seed,
            distribute_slack=distribute_slack,
            slack_weights=slack_weights,
        )  # type: ignore

    @_scenarios_not_implemented
    def lpf_contingency(
        self,
        snapshots: Sequence | str | int | pd.Timestamp | None = None,
        branch_outages: Sequence | None = None,
    ) -> pd.DataFrame:
        """Compute linear power flow for a selection of branch outages.

        Parameters
        ----------
        snapshots : list-like|single snapshot
            A subset or an elements of n.snapshots on which to run
            the power flow, defaults to n.snapshots
            NB: currently this only works for a single snapshot
        branch_outages : list-like
            A list of passive branches which are to be tested for outages.
            If None, it's take as all n.passive_branches_i()

        Returns
        -------
        p0 : pandas.DataFrame
            num_passive_branch x num_branch_outages DataFrame of new power flows

        """
        if snapshots is None:
            snapshots = self.snapshots

        if isinstance(snapshots, Sequence):
            logger.warning(
                "Apologies LPF contingency, this only works for single snapshots at the moment, taking the first snapshot."
            )
            snapshot = snapshots[0]
        else:
            snapshot = snapshots

        self.lpf(snapshot)

        # Store the flows from the base case

        passive_branches = self.passive_branches()

        if branch_outages is None:
            branch_outages = passive_branches.index

        p0_base = pd.concat(
            {
                c: self.c[c].dynamic.p0.loc[snapshot]
                for c in self.passive_branch_components
            },
            names=["component", "name"],
        )
        columns = [p0_base.rename("base")]

        for sub_network in self.c.sub_networks.static.obj:
            sub_network._branches = sub_network.branches()
            sub_network.calculate_BODF()

        for branch in branch_outages:
            if not isinstance(branch, tuple):
                logger.warning("No type given for %s, assuming it is a line", branch)
                branch = ("Line", branch)

            sub_network = self.c.sub_networks.static.obj[
                passive_branches.sub_network[branch]
            ]

            branch_i = sub_network._branches.index.get_loc(branch)
            p0_new = p0_base + pd.Series(
                sub_network.BODF[:, branch_i] * p0_base[branch],
                sub_network._branches.index,
            ).reindex(p0_base.index, fill_value=0)
            p0_new.name = branch
            columns.append(p0_new)

        return pd.concat(columns, axis=1)


class SubNetworkPowerFlowMixin:
    """Mixin class for sub-network power flow methods.

    Class inherits to [pypsa.SubNetwork][]. All attributes and methods can be used
    within any SubNetwork instance.
    """

    # Type Hints
    n: Network
    name: str

    buses_o: pd.Index
    pvpqs: pd.Index
    pqs: pd.Index
    pvs: pd.Index
    slack_bus: str
    B: spmatrix
    K: spmatrix
    C: spmatrix
    PTDF: spmatrix
    BODF: spmatrix

    iterate_components: Callable
    branches_i: Callable

    incidence_matrix: Callable
    branches: Callable

    generators: pd.DataFrame
    buses: pd.DataFrame
    buses_i: pd.Index
    shunt_impedances_i: pd.Index

    @property
    @abstractmethod
    def components(self) -> ComponentsStore:
        """Read only placeholder."""

    @property
    @abstractmethod
    def c(self) -> ComponentsStore:
        """Read only placeholder."""

    def calculate_BODF(self, skip_pre: bool = False) -> None:
        """Calculate the Branch Outage Distribution Factor (BODF) for sub_network.

        Sets sub_network.BODF as a (dense) numpy array.

        The BODF is a num_branch x num_branch 2d array.

        For the outage of branch l, the new flow on branch k is
        given in terms of the flow before the outage

        f_k^after = f_k^before + BODF_{kl} f_l^before

        Note that BODF_{ll} = -1.

        Parameters
        ----------
        skip_pre : bool, default False
            Skip the preliminary step of computing the PTDF.


        """
        if not skip_pre:
            self.calculate_PTDF()

        self.BODF = _bodf(self.PTDF, self.K)

    def calculate_PTDF(self, skip_pre: bool = False) -> None:
        """Calculate the Power Transfer Distribution Factor (PTDF) for sub_network.

        Sets sub_network.PTDF as a (dense) numpy array.

        Parameters
        ----------
        skip_pre : bool, default False
            Skip the preliminary steps of computing topology, calculating dependent values,
            finding bus controls and computing B and H.

        """
        if not skip_pre:
            self.calculate_B_H()

        self.PTDF = _ptdf(self.B, self.H)

    def calculate_B_H(self, skip_pre: bool = False) -> None:
        """Calculate B and H matrices for AC or DC sub-networks."""
        n = self.n

        if not skip_pre:
            n.calculate_dependent_values()
            self.find_bus_controls()

        if self.n.c.sub_networks.static.at[self.name, "carrier"] == "DC":
            attribute = "r_pu_eff"
        else:
            attribute = "x_pu_eff"

        cols = ["active", attribute, "phase_shift"]
        branches = {
            c.name: invariant(c.static[c.static.columns.intersection(cols)]).query(
                "active"
            )
            for c in self.components[sorted(n.passive_branch_components)]
        }

        # following leans heavily on pypower.makeBdc

        z = np.concatenate([static[attribute].values for static in branches.values()])
        self.K = self.incidence_matrix(busorder=self.buses_o)
        b, self.H, self.B = _susceptance_matrices(z, self.K)
        if (z == 0).any():
            logger.warning(
                "Warning! Some series impedances are zero - this will cause a singularity in LPF!"
            )

        phase_shift = np.concatenate(
            [
                (
                    static["phase_shift"].values * np.pi / 180.0
                    if name == "Transformer"
                    else np.zeros(len(static))
                )
                for name, static in branches.items()
            ]
        )
        self.p_branch_shift = np.multiply(
            -b, phase_shift, where=b != np.inf, out=np.zeros_like(b)
        )

        self.p_bus_shift = self.K * self.p_branch_shift

    def calculate_Y(
        self,
        skip_pre: bool = False,
        active_branches_only: bool = True,
    ) -> None:
        """Calculate bus admittance matrices for AC sub-networks."""
        if not skip_pre:
            self.n.calculate_dependent_values()

        if self.n.c.sub_networks.static.at[self.name, "carrier"] != "AC":
            logger.warning("Non-AC networks not supported for Y!")
            return

        branches = self.branches()
        buses_o = self.buses_o

        if active_branches_only:
            branches = branches[branches.active]

        n = self.n

        # following leans heavily on pypower.makeYbus
        # Copyright Richard Lincoln, Ray Zimmerman, BSD-style licence

        num_branches = len(branches)
        num_buses = len(buses_o)

        y_se = 1 / (branches["r_pu"] + 1.0j * branches["x_pu"])

        y_sh = branches["g_pu"] + 1.0j * branches["b_pu"]

        tau = branches["tap_ratio"].fillna(1.0)

        # catch some transformers falsely set with tau = 0 by pypower
        tau[tau == 0] = 1.0

        # define the HV tap ratios
        tau_hv = pd.Series(1.0, branches.index)
        tau_hv[branches.tap_side == 0] = tau[branches.tap_side == 0]

        # define the LV tap ratios
        tau_lv = pd.Series(1.0, branches.index)
        tau_lv[branches.tap_side == 1] = tau[branches.tap_side == 1]

        phase_shift = np.exp(1.0j * branches["phase_shift"].fillna(0.0) * np.pi / 180.0)

        # build the admittance matrix elements for each branch
        Y11 = (y_se + 0.5 * y_sh) / tau_lv**2
        Y10 = -y_se / tau_lv / tau_hv / phase_shift
        Y01 = -y_se / tau_lv / tau_hv / np.conj(phase_shift)
        Y00 = (y_se + 0.5 * y_sh) / tau_hv**2

        # bus shunt impedances
        b_sh = (
            n.c.shunt_impedances.static.b_pu.groupby(n.c.shunt_impedances.static.bus)
            .sum()
            .reindex(buses_o, fill_value=0.0)
        )
        g_sh = (
            n.c.shunt_impedances.static.g_pu.groupby(n.c.shunt_impedances.static.bus)
            .sum()
            .reindex(buses_o, fill_value=0.0)
        )
        Y_sh = g_sh + 1.0j * b_sh

        # get bus indices
        bus0 = buses_o.get_indexer(branches.bus0)
        bus1 = buses_o.get_indexer(branches.bus1)

        # connection matrices
        C0 = csr_matrix(
            (ones(num_branches), (np.arange(num_branches), bus0)),
            (num_branches, num_buses),
        )
        C1 = csr_matrix(
            (ones(num_branches), (np.arange(num_branches), bus1)),
            (num_branches, num_buses),
        )

        # build Y{0, 1} such that Y{0, 1} * V is the vector complex branch currents

        i = r_[np.arange(num_branches), np.arange(num_branches)]
        self.Y0 = csr_matrix(
            (r_[Y00, Y01], (i, r_[bus0, bus1])), (num_branches, num_buses)
        )
        self.Y1 = csr_matrix(
            (r_[Y10, Y11], (i, r_[bus0, bus1])), (num_branches, num_buses)
        )

        # now build bus admittance matrix
        self.Y = (
            C0.T * self.Y0
            + C1.T * self.Y1
            + csr_matrix((Y_sh, (np.arange(num_buses), np.arange(num_buses))))
        )

    def find_slack_bus(self) -> None:
        """Find the slack bus in a connected sub-network."""
        gens = self.c.generators.static
        gen_names = gens.index.get_level_values("name")

        if len(gens) == 0:
            self.slack_generator = None
            self.slack_bus = self.c.buses.static.index.get_level_values("name")[0]

        else:
            slacks = gens[gens.control == "Slack"].index.unique("name")
            network_gen_names = self.n.c.generators.static.index.get_level_values(
                "name"
            )

            if len(slacks) == 0:
                self.slack_generator = gen_names[0]

                is_slack_generators = network_gen_names == self.slack_generator
                self.n.c.generators.static.loc[is_slack_generators, "control"] = "Slack"
                logger.debug(
                    "No slack generator found in sub-network %s, using %s as the slack generator",
                    self.name,
                    self.slack_generator,
                )

            elif len(slacks) == 1:
                self.slack_generator = slacks[0]
            else:
                self.slack_generator = slacks[0]
                non_slack_generators = network_gen_names.isin(slacks[1:])
                self.n.c.generators.static.loc[non_slack_generators, "control"] = "PV"
                logger.debug(
                    "More than one slack generator found in sub-network %s, using %s as the slack generator",
                    self.name,
                    self.slack_generator,
                )

            if isinstance(gens.index, pd.MultiIndex):
                self.slack_bus = gens.bus.xs(self.slack_generator, level="name").values[
                    0
                ]
            else:
                self.slack_bus = gens.bus.loc[self.slack_generator]
        # also put it into the dataframe
        self.n.c.sub_networks.static.at[self.name, "slack_bus"] = self.slack_bus

        logger.debug(
            "Slack bus for sub-network %s is %s",
            self.name,
            self.slack_bus,
        )

    def find_bus_controls(self) -> None:
        """Find slack and all PV and PQ buses for a sub_network.

        This function also fixes sub_network.buses_o, a DataFrame ordered by
        control type.
        """
        n = self.n

        self.find_slack_bus()

        gens = self.c.generators.static
        buses_i = self.c.buses.static.index

        # default bus control is PQ
        n.c.buses.static.loc[buses_i, "control"] = "PQ"

        # find all buses with one or more gens with PV
        pvs = gens[gens.control == "PV"].index.to_series()
        if len(pvs) > 0:
            pvs = pvs.groupby(gens.bus).first()
            n.c.buses.static.loc[pvs.index, "control"] = "PV"
            n.c.buses.static.loc[pvs.index, "generator"] = pvs

        is_slack_bus = n.c.buses.static.index.get_level_values("name") == self.slack_bus
        n.c.buses.static.loc[is_slack_bus, "control"] = "Slack"
        n.c.buses.static.loc[is_slack_bus, "generator"] = (
            self.slack_generator if self.slack_generator is not None else ""
        )

        buses_control = n.c.buses.static.loc[buses_i, "control"]
        self.pvs = buses_control.index[buses_control == "PV"]
        self.pqs = buses_control.index[buses_control == "PQ"]
        if n.has_scenarios:
            # Order buses by name alone, since topology is shared across scenarios
            self.pvs = self.pvs.unique("name")
            self.pqs = self.pqs.unique("name").difference(self.pvs, sort=False)

        self.pvpqs = self.pvs.union(self.pqs, sort=False)

        # order buses
        self.buses_o = self.pvpqs.insert(0, self.slack_bus)

    def pf(
        self,
        snapshots: Sequence | None = None,
        skip_pre: bool = False,
        x_tol: float = 1e-6,
        use_seed: bool = False,
        distribute_slack: bool = False,
        slack_weights: pd.Series | dict | str = "p_set",
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Non-linear power flow for connected sub-network.

        Parameters
        ----------
        snapshots : list-like|single snapshot
            A subset or an elements of n.snapshots on which to run
            the power flow, defaults to n.snapshots
        skip_pre: bool, default False
            Skip the preliminary steps of computing topology, calculating dependent values and finding bus controls.
        x_tol: float
            Tolerance for Newton-Raphson power flow.
        use_seed : bool, default False
            Use a seed for the initial guess for the Newton-Raphson algorithm.
        distribute_slack : bool, default False
            If `True`, distribute the slack power across generators proportional to generator dispatch by default
            or according to the distribution scheme provided in `slack_weights`.
            If `False` only the slack generator takes up the slack.
        slack_weights : pandas.Series|str, default 'p_set'
            Distribution scheme describing how to determine the fraction of the total slack power
            a bus of the sub-network takes up. Default is to distribute proportional to generator dispatch
            ('p_set'). Another option is to distribute proportional to (optimised) nominal capacity ('p_nom' or 'p_nom_opt').
            Custom weights can be provided via a pandas.Series/dict
            that has the buses or the generators of the sub-network as index/keys.
            When using custom weights with buses as index/keys the slack power of a bus is distributed
            among its generators in proportion to their nominal capacity (`p_nom`) if given, otherwise evenly.

        Returns
        -------
        Tuple of three pandas.Series indicating number of iterations,
        remaining error, and convergence status for each snapshot

        """
        if not isinstance(slack_weights, (str | pd.Series | dict)):
            msg = (
                f"Type of 'slack_weights' must be string, pd.Series or dict. Got "
                f"{type(slack_weights)}."
            )
            raise TypeError(msg)

        if isinstance(slack_weights, dict):
            slack_weights = pd.Series(slack_weights)
        elif isinstance(slack_weights, str):
            valid_strings = ["p_nom", "p_nom_opt", "p_set"]
            if slack_weights not in valid_strings:
                msg = (
                    f"String value for 'slack_weights' must be one of {valid_strings}. "
                    f"Is {slack_weights}."
                )
                raise ValueError(msg)

        sns = as_index(self.n, snapshots, "snapshots")
        logger.info(
            "Performing non-linear load-flow on %s sub-network %s for snapshots %s",
            self.n.c.sub_networks.static.at[self.name, "carrier"],
            self,
            sns,
        )

        n = self.n

        if not skip_pre:
            n.calculate_dependent_values()
            self.find_bus_controls()
            _allocate_pf_outputs(n, linear=False)

        # get indices for the components on this sub-network
        branches_i = self.branches_i(active_only=True)
        buses_o = self.buses_o
        sn_buses = self.c.buses.static.index
        sn_generators = self.c.generators.static.index

        generator_slack_weights_b = False
        bus_slack_weights_b = False
        if isinstance(slack_weights, pd.Series):
            if all(i in sn_generators for i in slack_weights.index):
                generator_slack_weights_b = True
            elif all(i in sn_buses for i in slack_weights.index):
                bus_slack_weights_b = True
            else:
                msg = "Custom slack weights pd.Series/dict must only have the"
                raise ValueError(
                    msg,
                    "generators or buses of the sub-network as index/keys.",
                )

        if not skip_pre and len(branches_i) > 0:
            self.calculate_Y(skip_pre=True)

        _calculate_controllable_nodal_power_balance(self, n, sns, buses_o)

        def voltage(guess: np.ndarray, distribute_slack: bool) -> np.ndarray:
            last_pq = -1 if distribute_slack else None
            v_ang = v_ang_now.copy()
            v_mag_pu = v_mag_pu_now.copy()
            v_ang[1:] = guess[: len(self.pvpqs)]
            v_mag_pu[1 + len(self.pvs) :] = guess[len(self.pvpqs) : last_pq]
            return v_mag_pu * np.exp(1j * v_ang)

        def f(
            guess: np.ndarray,
            distribute_slack: bool = False,
            slack_weights: np.ndarray | None = None,
        ) -> np.ndarray:
            V = voltage(guess, distribute_slack)

            if distribute_slack:
                slack_power = slack_weights * guess[-1]
                mismatch = V * np.conj(self.Y * V) - s + slack_power
            else:
                mismatch = V * np.conj(self.Y * V) - s

            if distribute_slack:
                F = r_[mismatch.real[:], mismatch.imag[1 + len(self.pvs) :]]
            else:
                F = r_[mismatch.real[1:], mismatch.imag[1 + len(self.pvs) :]]

            return F

        def dfdx(
            guess: np.ndarray,
            distribute_slack: bool = False,
            slack_weights: np.ndarray | None = None,
        ) -> csr_matrix:
            V = voltage(guess, distribute_slack)

            index = r_[: len(buses_o)]

            # make sparse diagonal matrices
            V_diag = csr_matrix((V, (index, index)))
            V_norm_diag = csr_matrix((V / abs(V), (index, index)))
            I_diag = csr_matrix((self.Y * V, (index, index)))

            dS_dVa = 1j * V_diag * np.conj(I_diag - self.Y * V_diag)

            dS_dVm = V_norm_diag * np.conj(I_diag) + V_diag * np.conj(
                self.Y * V_norm_diag
            )

            J10 = dS_dVa[1 + len(self.pvs) :, 1:].imag
            J11 = dS_dVm[1 + len(self.pvs) :, 1 + len(self.pvs) :].imag

            if distribute_slack:
                J00 = dS_dVa[:, 1:].real
                J01 = dS_dVm[:, 1 + len(self.pvs) :].real
                J02 = csr_matrix(slack_weights, (1, 1 + len(self.pvpqs))).T
                J12 = csr_matrix((1, len(self.pqs))).T
                J_P_blocks = [J00, J01, J02]
                J_Q_blocks = [J10, J11, J12]
            else:
                J00 = dS_dVa[1:, 1:].real
                J01 = dS_dVm[1:, 1 + len(self.pvs) :].real
                J_P_blocks = [J00, J01]
                J_Q_blocks = [J10, J11]

            J = svstack([shstack(J_P_blocks), shstack(J_Q_blocks)], format="csr")

            return J

        # Set what we know: slack V and v_mag_pu for PV buses
        v_mag_pu_set = n.get_switchable_as_dense("Bus", "v_mag_pu_set", sns)
        n.c.buses.dynamic.v_mag_pu.loc[sns, self.pvs] = v_mag_pu_set.loc[:, self.pvs]
        n.c.buses.dynamic.v_mag_pu.loc[sns, self.slack_bus] = v_mag_pu_set.loc[
            :, self.slack_bus
        ]
        n.c.buses.dynamic.v_ang.loc[sns, self.slack_bus] = 0.0

        if not use_seed:
            n.c.buses.dynamic.v_mag_pu.loc[sns, self.pqs] = 1.0
            n.c.buses.dynamic.v_ang.loc[sns, self.pvpqs] = 0.0

        slack_args = {"distribute_slack": distribute_slack}
        slack_variable_b = 1 if distribute_slack else 0

        if distribute_slack:
            if isinstance(slack_weights, str) and slack_weights == "p_set":
                generators_t_p_choice = n.get_switchable_as_dense(
                    "Generator", slack_weights, sns
                )
                bus_generation = generators_t_p_choice.rename(
                    columns=n.c.generators.static.bus
                )
                bus_slack_weights = pd.DataFrame(
                    bus_generation.T.groupby(bus_generation.columns).sum().T,
                    columns=buses_o,
                )
                slack_weights_calc = bus_slack_weights.div(
                    bus_slack_weights.sum(axis=1), axis=0
                ).fillna(0)

            elif isinstance(slack_weights, str) and slack_weights in [
                "p_nom",
                "p_nom_opt",
            ]:
                if all(n.c.generators.static[slack_weights] == 0):
                    msg = (
                        f"Invalid slack weights! Generator attribute {slack_weights} is "
                        f"always zero."
                    )
                    raise ValueError(msg)

                slack_weights_calc = (
                    n.c.generators.static.groupby("bus")[slack_weights]
                    .sum()
                    .reindex(buses_o)
                    .pipe(normed)
                    .fillna(0)
                )

            elif generator_slack_weights_b:
                # convert generator-based slack weights to bus-based slack weights
                slack_weights_calc = (
                    slack_weights.rename(n.c.generators.static.bus)  # type: ignore
                    .groupby(slack_weights.index.name)  # type: ignore
                    .sum()
                    .reindex(buses_o)
                    .pipe(normed)
                    .fillna(0)
                )

            elif bus_slack_weights_b:
                # take bus-based slack weights
                slack_weights_calc = (
                    slack_weights.reindex(buses_o).pipe(normed).fillna(0)  # type: ignore
                )

        ss = np.empty((len(sns), len(buses_o)), dtype=complex)
        roots = np.empty(
            (
                len(sns),
                len(self.pvpqs) + len(self.pqs) + slack_variable_b,
            )
        )
        iters = pd.Series(0, index=sns)
        diffs = pd.Series(index=sns, dtype=float)
        convs = pd.Series(False, index=sns)
        for i, now in enumerate(sns):
            p = n.c.buses.dynamic.p.loc[now, buses_o]
            q = n.c.buses.dynamic.q.loc[now, buses_o]
            ss[i] = s = (p + 1j * q).to_numpy()
            v_mag_pu_now = n.c.buses.dynamic.v_mag_pu.loc[now, buses_o].to_numpy()
            v_ang_now = n.c.buses.dynamic.v_ang.loc[now, buses_o].to_numpy()

            # Make a guess for what we don't know: V_ang for PV and PQs and v_mag_pu for PQ buses
            guess = r_[
                n.c.buses.dynamic.v_ang.loc[now, self.pvpqs],
                n.c.buses.dynamic.v_mag_pu.loc[now, self.pqs],
            ]

            if distribute_slack:
                guess = np.append(guess, [0])  # for total slack power
                if isinstance(slack_weights, str) and slack_weights == "p_set":
                    # snapshot-dependent slack weights
                    slack_args["slack_weights"] = slack_weights_calc.loc[now].to_numpy()
                else:
                    slack_args["slack_weights"] = slack_weights_calc.to_numpy()

            # Now try and solve
            roots[i], n_iter, diff, converged = newton_raphson_sparse(
                f,
                guess,
                dfdx,
                x_tol=x_tol,
                **slack_args,  # type: ignore
            )
            iters[now] = n_iter
            diffs[now] = diff
            convs[now] = converged
        if not convs.all():
            not_converged = sns[~convs]
            logger.warning("Power flow did not converge for %s.", list(not_converged))

        # now set everything
        if distribute_slack:
            last_pq = -1
        else:
            last_pq = None
        n.c.buses.dynamic.v_ang.loc[sns, self.pvpqs] = roots[:, : len(self.pvpqs)]
        n.c.buses.dynamic.v_mag_pu.loc[sns, self.pqs] = roots[
            :, len(self.pvpqs) : last_pq
        ]

        v_mag_pu = n.c.buses.dynamic.v_mag_pu.loc[sns, buses_o].values
        v_ang = n.c.buses.dynamic.v_ang.loc[sns, buses_o].values

        V = v_mag_pu * np.exp(1j * v_ang)

        # add voltages to branches
        buses_indexer = buses_o.get_indexer
        branch_bus0 = []
        branch_bus1 = []
        for c in self.components:
            if c.name not in n.passive_branch_components:
                continue
            branch_bus0 += list(c.static.query("active").bus0)
            branch_bus1 += list(c.static.query("active").bus1)
        v0 = V[:, buses_indexer(branch_bus0)]
        v1 = V[:, buses_indexer(branch_bus1)]

        i0 = np.empty((len(sns), self.Y0.shape[0]), dtype=complex)
        i1 = np.empty((len(sns), self.Y1.shape[0]), dtype=complex)
        for i, _ in enumerate(sns):
            i0[i] = self.Y0 * V[i]
            i1[i] = self.Y1 * V[i]

        s0 = pd.DataFrame(v0 * np.conj(i0), columns=branches_i, index=sns)
        s1 = pd.DataFrame(v1 * np.conj(i1), columns=branches_i, index=sns)
        branch_types = branches_i.unique("type")
        for c in self.components:
            if c.name not in branch_types:
                continue
            s0t = s0.loc[:, c.name]
            s1t = s1.loc[:, c.name]
            n.c[c.name].dynamic.p0.loc[sns, s0t.columns] = s0t.values.real
            n.c[c.name].dynamic.q0.loc[sns, s0t.columns] = s0t.values.imag
            n.c[c.name].dynamic.p1.loc[sns, s1t.columns] = s1t.values.real
            n.c[c.name].dynamic.q1.loc[sns, s1t.columns] = s1t.values.imag

        s_calc = np.empty((len(sns), len(buses_o)), dtype=complex)
        for i in range(len(sns)):
            s_calc[i] = V[i] * np.conj(self.Y * V[i])
        slack_index = int(buses_o.get_loc(self.slack_bus))
        if distribute_slack:
            n.c.buses.dynamic.p.loc[sns, sn_buses] = s_calc.real[
                :, buses_indexer(sn_buses)
            ]
        else:
            n.c.buses.dynamic.p.loc[sns, self.slack_bus] = s_calc[:, slack_index].real
        n.c.buses.dynamic.q.loc[sns, self.slack_bus] = s_calc[:, slack_index].imag
        n.c.buses.dynamic.q.loc[sns, self.pvs] = s_calc[:, buses_indexer(self.pvs)].imag

        # set shunt impedance powers
        shunt_impedances_i = self.c.shunt_impedances.static.index
        if len(shunt_impedances_i):
            # add voltages
            shunt_impedances_v_mag_pu = v_mag_pu[
                :,
                buses_indexer(
                    n.c.shunt_impedances.static.loc[shunt_impedances_i, "bus"]
                ),
            ]
            n.c.shunt_impedances.dynamic.p.loc[sns, shunt_impedances_i] = (
                shunt_impedances_v_mag_pu**2
            ) * n.c.shunt_impedances.static.loc[shunt_impedances_i, "g_pu"].values
            n.c.shunt_impedances.dynamic.q.loc[sns, shunt_impedances_i] = (
                shunt_impedances_v_mag_pu**2
            ) * n.c.shunt_impedances.static.loc[shunt_impedances_i, "b_pu"].values

        # let slack generator take up the slack
        if distribute_slack:
            distributed_slack_power = (
                n.c.buses.dynamic.p.loc[sns, sn_buses]
                - ss[:, buses_indexer(sn_buses)].real
            )
            if isinstance(slack_weights, str) and slack_weights == "p_set":
                generators = self.c.generators.static
                generator_bus = generators.bus
                generator_p = generators_t_p_choice.loc[sns, generators.index]
                bus_p = generator_p.T.groupby(generator_bus).sum().T
                generator_shares = (
                    generator_p / bus_p.loc[:, generator_bus].to_numpy()
                ).fillna(0)
                n.c.generators.dynamic.p.loc[sns, generators.index] += (
                    generator_shares
                    * distributed_slack_power.loc[sns, generator_bus].to_numpy()
                )
            else:
                for bus, group in self.c.generators.static.groupby("bus"):
                    if generator_slack_weights_b:
                        bus_generator_shares = (
                            slack_weights.loc[group.index].pipe(normed).fillna(0)  # type: ignore
                        )
                    else:
                        bus_generators_p_nom = n.c.generators.static.p_nom.loc[
                            group.index
                        ]
                        # distribute evenly if no p_nom given
                        if all(bus_generators_p_nom) == 0:
                            bus_generators_p_nom = 1
                        bus_generator_shares = bus_generators_p_nom.pipe(normed).fillna(
                            0
                        )
                    n.c.generators.dynamic.p.loc[sns, group.index] += (
                        distributed_slack_power.loc[sns, bus].apply(
                            lambda row, shares=bus_generator_shares: row * shares
                        )
                    )
        else:
            n.c.generators.dynamic.p.loc[sns, self.slack_generator] += (
                n.c.buses.dynamic.p.loc[sns, self.slack_bus] - ss[:, slack_index].real
            )

        # set the Q of the slack and PV generators
        n.c.generators.dynamic.q.loc[sns, self.slack_generator] += (
            n.c.buses.dynamic.q.loc[sns, self.slack_bus] - ss[:, slack_index].imag
        )

        n.c.generators.dynamic.q.loc[
            sns, n.c.buses.static.loc[self.pvs, "generator"]
        ] += np.asarray(
            n.c.buses.dynamic.q.loc[sns, self.pvs] - ss[:, buses_indexer(self.pvs)].imag
        )

        return iters, diffs, convs

    def lpf(
        self,
        snapshots: Sequence | None = None,
        skip_pre: bool = False,
        distribute_slack: bool = False,
        slack_weights: pd.Series | dict | str = "p_set",
    ) -> None:
        """Linear power flow for connected sub-network.

        Parameters
        ----------
        snapshots : list-like|single snapshot
            A subset or an elements of n.snapshots on which to run
            the power flow, defaults to n.snapshots
        skip_pre : bool, default False
            Skip the preliminary steps of computing topology, calculating
            dependent values and finding bus controls.
        distribute_slack : bool, default False
            If `True`, distribute the slack power across generators proportional to generator dispatch by default
            or according to the distribution scheme provided in `slack_weights`.
            If `False` only the slack generator takes up the slack.
        slack_weights : pandas.Series|dict|str, default 'p_set'
            Distribution scheme describing how to determine the fraction of the total slack power
            a bus of the sub-network takes up. Default is to distribute proportional to generator dispatch
            ('p_set'). Another option is to distribute proportional to (optimised) nominal capacity ('p_nom' or 'p_nom_opt').
            Custom weights can be provided via a pandas.Series/dict
            that has the buses or the generators of the sub-network as index/keys.
            When using custom weights with buses as index/keys the slack power of a bus is distributed
            among its generators in proportion to their nominal capacity (`p_nom`) if given, otherwise evenly.

        """
        if not isinstance(slack_weights, (str | pd.Series | dict)):
            msg = (
                f"Type of 'slack_weights' must be string, pd.Series or dict. Got "
                f"{type(slack_weights)}."
            )
            raise TypeError(msg)

        if isinstance(slack_weights, dict):
            slack_weights = pd.Series(slack_weights)
        elif isinstance(slack_weights, str):
            valid_strings = ["p_nom", "p_nom_opt", "p_set"]
            if slack_weights not in valid_strings:
                msg = (
                    f"String value for 'slack_weights' must be one of {valid_strings}. "
                    f"Is {slack_weights}."
                )
                raise ValueError(msg)

        sns = as_index(self.n, snapshots, "snapshots")
        logger.info(
            "Performing linear load-flow on %s sub-network %s for snapshot(s) %s",
            self.n.c.sub_networks.static.at[self.name, "carrier"],
            self,
            snapshots,
        )

        n = self.n

        if not skip_pre:
            n.calculate_dependent_values()
            self.find_bus_controls()
            _allocate_pf_outputs(n, linear=True)

        # get indices for the components on this sub-network
        buses_o = self.buses_o
        branches_i = self.branches_i(active_only=True)
        sn_buses = self.c.buses.static.index
        sn_generators = self.c.generators.static.index

        generator_slack_weights_b = False
        bus_slack_weights_b = False
        if isinstance(slack_weights, pd.Series):
            if all(i in sn_generators for i in slack_weights.index):
                generator_slack_weights_b = True
            elif all(i in sn_buses for i in slack_weights.index):
                bus_slack_weights_b = True
            else:
                msg = "Custom slack weights pd.Series/dict must only have the"
                raise ValueError(
                    msg,
                    "generators or buses of the sub-network as index/keys.",
                )

        # allow all shunt impedances to dispatch as set
        shunt_impedances_i = self.c.shunt_impedances.static.index
        n.c.shunt_impedances.dynamic.p.loc[sns, shunt_impedances_i] = (
            n.c.shunt_impedances.static.g_pu.loc[shunt_impedances_i].values
        )

        # allow all one ports to dispatch as set
        for c in self.components:
            if c.name not in n.controllable_one_port_components:
                continue
            c_p_set = n.get_switchable_as_dense(
                c.name, "p_set", sns, c.static.query("active").index.unique("name")
            )
            # power flow calculations require a starting point for the algorithm, while p_set default is n/a
            c_p_set = c_p_set.fillna(0)
            n.c[c.name].dynamic.p.loc[sns, c.static.query("active").index] = c_p_set

        # set the power injection at each node
        n.c.buses.dynamic.p.loc[sns, buses_o] = sum(
            [
                (
                    (
                        c.dynamic.p.loc[sns, c.static.query("active").index]
                        * c.static.loc[c.static.query("active").index, "sign"]
                    )
                    .T.groupby(c.static.loc[c.static.query("active").index, "bus"])
                    .sum()
                    .T.reindex(columns=buses_o, fill_value=0.0)
                )
                for c in [x for x in self.components if x.name in n.one_port_components]
            ]
            + [
                -c.dynamic[f"p{str(i)}"]
                .loc[sns]
                .T.groupby(c.static[f"bus{str(i)}"])
                .sum()
                .T.reindex(columns=buses_o, fill_value=0)
                for c in n.components[n.controllable_branch_components]
                for i in [int(col[3:]) for col in c.static.columns if col[:3] == "bus"]
                if not c.empty
            ]
        )

        if distribute_slack:
            generators = self.c.generators.static.query("active")
            gens = generators.index
            imbalance = -n.c.buses.dynamic.p.loc[sns, buses_o].sum(axis=1).fillna(0.0)

            if isinstance(slack_weights, str) and slack_weights == "p_set":
                gen_weights = n.get_switchable_as_dense("Generator", "p_set", sns, gens)
                gen_shares = gen_weights.div(gen_weights.sum(axis=1), axis=0).fillna(
                    0.0
                )
                bus_shares = (
                    gen_shares.T.groupby(generators.bus)
                    .sum()
                    .T.reindex(columns=buses_o, fill_value=0.0)
                )
                unassigned = (bus_shares.sum(axis=1) == 0) & (imbalance != 0)
                bus_delta: Any = bus_shares.multiply(imbalance, axis=0)
                gen_delta: Any = gen_shares.multiply(imbalance, axis=0)
            else:
                if isinstance(slack_weights, str):
                    if (generators[slack_weights] == 0).all():
                        msg = (
                            f"Invalid slack weights! Generator attribute "
                            f"{slack_weights} is always zero."
                        )
                        raise ValueError(msg)
                    gen_share = generators[slack_weights].pipe(normed).fillna(0.0)
                    bus_share = (
                        gen_share.groupby(generators.bus)
                        .sum()
                        .reindex(buses_o, fill_value=0.0)
                    )
                elif generator_slack_weights_b:
                    gen_share = (
                        slack_weights.reindex(gens, fill_value=0.0)  # type: ignore
                        .pipe(normed)
                        .fillna(0.0)
                    )
                    bus_share = (
                        gen_share.groupby(generators.bus)
                        .sum()
                        .reindex(buses_o, fill_value=0.0)
                    )
                else:
                    bus_share = (
                        slack_weights.reindex(buses_o, fill_value=0.0)  # type: ignore
                        .pipe(normed)
                        .fillna(0.0)
                    )
                    gen_share = pd.Series(0.0, index=gens)
                    for bus, group in generators.groupby("bus"):
                        p_nom = group.p_nom
                        within = (
                            pd.Series(1.0 / len(group), index=group.index)
                            if (p_nom == 0).all()
                            else p_nom.pipe(normed).fillna(0.0)
                        )
                        gen_share.loc[group.index] = bus_share.loc[bus] * within

                unassigned = (bus_share.sum() == 0) & (imbalance != 0)
                bus_delta = np.outer(imbalance, bus_share)
                gen_delta = np.outer(imbalance, gen_share)

            if unassigned.any():
                msg = (
                    f"Invalid slack weights! All slack weights in sub-network "
                    f"{self.name} are zero for snapshots "
                    f"{unassigned.index[unassigned].tolist()}."
                )
                raise ValueError(msg)

            n.c.buses.dynamic.p.loc[sns, buses_o] += bus_delta
            if not gens.empty:
                n.c.generators.dynamic.p.loc[sns, gens] += gen_delta

        if not skip_pre and len(branches_i) > 0:
            self.calculate_B_H(skip_pre=True)

        v_diff = np.zeros((len(sns), len(buses_o)))
        if len(branches_i) > 0:
            p = n.c.buses.dynamic["p"].loc[sns, buses_o].values - self.p_bus_shift
            v_diff[:, 1:] = spsolve(self.B[1:, 1:], p[:, 1:].T).T
            flows = (
                pd.DataFrame(v_diff * self.H.T, columns=branches_i, index=sns)
                + self.p_branch_shift
            )

            branch_types = branches_i.unique("type")
            for c in self.components:
                if c.name not in branch_types:
                    continue
                f = flows.loc[:, c.name]
                n.c[c.name].dynamic.p0.loc[sns, f.columns] = f
                n.c[c.name].dynamic.p1.loc[sns, f.columns] = -f

        if n.c.sub_networks.static.at[self.name, "carrier"] == "DC":
            n.c.buses.dynamic.v_mag_pu.loc[sns, buses_o] = 1 + v_diff
            n.c.buses.dynamic.v_ang.loc[sns, buses_o] = 0.0
        else:
            n.c.buses.dynamic.v_ang.loc[sns, buses_o] = v_diff
            n.c.buses.dynamic.v_mag_pu.loc[sns, buses_o] = 1.0

        if not distribute_slack:
            # set slack bus power to pick up remainder
            slack_adjustment = (
                -n.c.buses.dynamic.p.loc[sns, buses_o[1:]].sum(axis=1).fillna(0.0)
                - n.c.buses.dynamic.p.loc[sns, buses_o[0]]
            )
            n.c.buses.dynamic.p.loc[sns, buses_o[0]] += slack_adjustment

            # let slack generator take up the slack
            if self.slack_generator is not None:
                n.c.generators.dynamic.p.loc[sns, self.slack_generator] += (
                    slack_adjustment
                )  # fmt: skip
