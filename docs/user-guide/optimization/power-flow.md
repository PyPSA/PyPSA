<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Linearised Power Flow

## Kirchhoff's Current Law (KCL)

The Kirchhoff's Current Law (KCL) mandates that the sum of power flows into a
bus must equal the sum of power flows out of the bus at each time step. It is
covered by the more general [Energy Balance](energy-balance.md) constraints
which is also applied to non-electric buses. For electric buses, KCL is the
specific form of the energy balance constraint.

## Kirchhoff's Voltage Law (KVL)

For lines and transformers, whose power flows according the impedances, the
power flow $p_{l,t}$ in AC networks is governed by the cycle-based linearised formulation
of Kirchhoff's Voltage Law (KVL)

$$\sum_l C_{l,c} x_l p_{l,t} = 0  \quad \forall\, c,t$$

where  $C$ is a [cycle basis
matrix](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.cycles.cycle_basis.html)
of the network graph, where the independent cycles $c$ are expressed as directed
linear combinations of lines $l$, and $x_l$ is the series reactance.

While there are different formulations of KVL, the cycle-based formulation was
found to be substantially faster than other formulations due to its sparsity, as
shown in Hörsch et al. (2018)[^1]. This formulation defines the same feasible
space as other standard linearised formulations based on voltage angles that is
commonly found in textbooks (B-Theta) or the formulation based on Power Transfer
Distribution Factors (PTDFs).

By default, PyPSA constructs the cycle basis from breadth-first spanning trees by Deo et
al. (1982)[^2] and refines it through cycle exchanges to shorten the cycles
(`n.optimize(cycle_basis_method="bfs-refined")`).

These constraints are set in the function `define_kirchhoff_voltage_constraints()` and carry the name `Kirchhoff-Voltage-Law`.

!!! tip "Tip: KVL with DC networks"

    For DC networks, replace the series reactance $x_l$ by the series resistance $r_l$.

!!! note "Note: Retrieving the PTDF matrix"

    The PTDF matrix of sub-networks (i.e. synchronous zones) can be calculated with [`sn.calculate_PTDF()`][pypsa.networks.SubNetwork.calculate_PTDF] method.

!!! tip "Tip: Using the [`Link`][pypsa.components.Links] component for Net Transfer Capacities (NTCs)"

    For simplified transmission representation using Net Transfer Capacities (NTCs), use the [`Link`][pypsa.components.Links] component with controllable power flow like a transport model. The [`Link`][pypsa.components.Links] component can also be used to represent a point-to-point HVDC link.

!!! note "Note: Handling impedance changes with transmission expansion"

    If $F_l$ is also subject to optimisation (`s_nom_extendable=True`), the impedance $x$ of the line is **not** automatically changed with the capacity (e.g. to represent added parallel lines).
    However, the extension [`n.optimize.optimize_transmission_expansion_iteratively()`][pypsa.optimization.OptimizationAccessor.optimize_transmission_expansion_iteratively] covers this through an
    iterative process as done Hagspiel et al. (2014)[^3] .

## Zonal PTDF and Generation Shift Keys

Zonal market models, such as a flow-based market coupling, need the sensitivity of each branch to the net position of a whole *zone* rather than to a single bus. A zone's net-position change is distributed to its buses by a *generation shift key* (GSK) $\text{GSK}_{b,z}$, a bus x zone matrix whose columns sum to one, so with the nodal $F = \text{PTDF}\cdot P$ and $P = \text{GSK}\cdot NP$,

$$\text{PTDF}^{\text{zonal}} = \text{PTDF}^{\text{nodal}} \cdot \text{GSK}.$$

The GSK choice (uniform, weighted by installed capacity, ...) shapes the result; see Schönheit et al. (2020)[^gsk] for a comparison of strategies. The nodal PTDF depends on the slack bus. The zonal PTDF depends on it only through a constant per branch, which cancels because the net positions of all zones sum to zero.

[`calculate_zonal_PTDF`][pypsa.SubNetwork.calculate_zonal_PTDF] computes the zonal PTDF per sub-network. It returns one critical network element (CNEC) per branch and flow direction, `"<branch> (+)"` and `"<branch> (-)"`, so the result plugs directly into a [flow-based domain](./global-constraints.md#flow-based-market-coupling) of a zonal network whose buses are the zones:

```python
n.determine_network_topology()
sub = n.c.sub_networks.static.obj.iloc[0]
node_to_zone = n.c.buses.static["country"]  # any bus -> zone mapping (a pandas Series)

s_nom = n.c.lines.static.s_nom
zonal_ptdf = sub.calculate_zonal_PTDF(node_to_zone, gsk="capacity", branches=s_nom.index)
ram = pd.concat([s_nom.add_suffix(" (+)"), s_nom.add_suffix(" (-)")])
n_zonal.c.global_constraints.add_flow_based(zonal_ptdf, ram)
```

The zonal PTDF predicts the nodal flows exactly only if every bus changes its injection as the GSK assumes. Operational flow-based domains also set the RAM below the thermal limit: they subtract a reliability margin and the flow expected at zero net positions, e.g. from trades within a zone. The `s_nom` above ignores both.

The `gsk` argument is a scheme name or a ready bus x zone frame. Two builders are provided: [`gsk_uniform`][pypsa.SubNetwork.gsk_uniform] (equal weight per bus) and [`gsk_by_capacity`][pypsa.SubNetwork.gsk_by_capacity] (weight proportional to generator `p_nom`, or another capacity attribute such as `p_nom_opt` via `attr`, optionally filtered by `carrier`). A zone without capacity falls back to uniform weights. Each zone must lie in one sub-network. Networks with investment periods are supported if all branches (and, for `"capacity"`, all generators) are active in every period; stochastic networks are not yet supported.

## Phase-Shifting Transformers (PSTs)

A phase-shifting transformer (PST) inserts a controllable voltage phase-angle
shift between its terminals to redistribute power flows in a meshed network,
without adding or removing active power. Following the linearised power-flow
treatment of PSTs in Verboomen et al. (2008)[^4] (Section III-A "Linearized
Power Flow", eq. (3)), the phase shift enters the cycle-based KVL constraint
as an additive angle term:

$$\sum_l C_{l,c} \left( x_l p_{l,t} + \alpha_{l,t} \right) = 0  \quad \forall\, c,t$$

where $\alpha_{l,t}$ is the voltage phase-angle shift of branch $l$ in radians
(zero for lines and transformers without phase shift).

For a `Transformer` with `phase_shift_min < phase_shift_max`, the phase shift
becomes a per-snapshot decision variable with bounds

$$\alpha_l^{min} \leq \alpha_{l,t} \leq \alpha_l^{max} \quad \forall\, l,t$$

given by the input attributes `phase_shift_min` and `phase_shift_max` (in
degrees, converted to radians internally). Otherwise the phase shift is fixed
to the static or series input `phase_shift`. The realised per-snapshot
angle is written to the dynamic output `n.transformers_t["phase_shift_opt"]`.

The variables are set in `define_phase_shift_variables()` and carry the name
`Transformer-phase_shift`; the angle term is added within
`define_kirchhoff_voltage_constraints()`.

!!! note "Note: Sign convention"

    PyPSA's power-flow sign convention is $p_{l,t} = (\theta_0 - \theta_1 - \alpha_{l,t}) / x_l$,
    consistent with `n.pf()` and `n.lpf()`. This is the negative of the angle
    convention used in Verboomen et al. (2008)[^4], i.e.
    $\alpha^{PyPSA} = -\alpha^{Verboomen}$.

## Linear Loss Approximation

The AC transmission losses $\psi_{l,t}$ for line $l$ at timestep $t$ are given by the loss parabola

$$
\psi_{l,t} = r_{l} p_{l,t}^2,
$$

where $r_l$ is the resistance of line $l$, following Neumann et al. (2022)[^5].

In PyPSA this non-linear function is linearized with piecewise linear constraints:

$$
0 \leq \psi_{l,t} \leq r_{l} (\bar{p}_{l,t} \overline{P}_{l})^2 \quad \forall l,t
$$

$$
\psi_{l,t} \geq m_k \cdot p_{l,t} + a_k \quad \forall l,t,\ k = 1, \dots, n
$$

$$
\psi_{l,t} \geq -m_k \cdot p_{l,t} + a_k \quad \forall l,t,\ k = 1, \dots, n
$$

where $\bar{p}_{l,t}$ is the maximum per-unit powerflow at time $t$ and $\overline{P}_{l}^2$ is the (maximum) line capacity. The index $k$ denotes the segments of the linear approximation with a total of $n$ segments, with offsets $a_k$ and with slopes $m_k$.

The losses also modify the [power balance](energy-balance.md) by adding the following term to its left-hand side:

$$
-0.5 \cdot \sum_{l} |K_{n,l}| \cdot \psi_{l,t} \quad \forall n,t
$$

splitting losses equally between both connection points.

The dispatch limits of $p_{\ell,t}$ are now subtracted by $\psi_{l,t}$.


Two linearization methods are available in PyPSA: the tangent-based approximation ([`define_tangent_loss_constraints()`][pypsa.optimization.constraints.define_tangent_loss_constraints]) and the secant-based approximation with error control ([`define_secant_loss_constraints()`][pypsa.optimization.constraints.define_secant_loss_constraints]).

The transmission loss approximation is not activated by default, but must be enabled in [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__].

```py
# Secant-based approximation with error control
n.optimize(transmission_losses=True)
# Or with custom tolerances
n.optimize(transmission_losses={"mode": "secants", "atol": 1, "rtol": 0.1})
# Tangent-based approximation
n.optimize(transmission_losses={"mode": "tangents", "segments": 3})
```

When passing a dict, the `mode` key selects the method. Additional keys are forwarded to the corresponding constraint function:

- **Secant mode** (`"secants"`, see [`define_secant_loss_constraints()`][pypsa.optimization.constraints.define_secant_loss_constraints]): `atol`, `rtol`, `max_segments`.
- **Tangent mode** (`"tangents"`, see [`define_tangent_loss_constraints()`][pypsa.optimization.constraints.define_tangent_loss_constraints]): `segments`.

!!! hint "Hint: Calculating transmission losses"

    The losses can be calculated with `n.lines_t.p0 + n.lines_t.p1`.

??? note "Mapping of symbols to component attributes"

| Symbol            | Attribute                                                                                                                                   | Type                          |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| $p_{l,t}$       | `n.lines_t.p0` or `n.transformers_t.p0`                                                                                                 | Decision variable             |
| $\psi_{l,t}$    | `n.lines_t.losses` or `n.transformers_t.losses`                                                                                         | Decision variable             |
| $\bar{p}_{l,t}$ | `n.lines_t.s_max_pu` or `n.transformers_t.s_max_pu`                                                                                     | Parameter                     |
| $\bar{P}_{l}$   | `n.lines.s_nom_opt` and `n.transformers.s_nom_opt` (if extendable) or `n.lines.s_nom` or `n.transformers.s_nom` (if non-extendable) | Decision variable / Parameter |
| $x_l$           | `n.lines.x_pu_eff` or `n.transformers.x_pu_eff`                                                                                         | Parameter                     |
| $r_l$           | `n.lines.r_pu_eff` or `n.transformers.r_pu_eff`                                                                                         | Parameter                     |
| $C_{l,c}$       | Cycle matrix calculated by `find_cycles()`                                                                                                | Parameter                     |
| $K_{n,l}$       | Incidence matrix calculated by [`n.incidence_matrix()`][pypsa.networks.SubNetwork.incidence_matrix]                                       | Parameter                     |

### Secant-Based Linearization with Error Control

The secant-based linearization is designed to overestimate the AC line losses and is guaranteed to stay within the error bounds defined by the specified absolute (`atol`) and relative (`rtol`) error tolerances. The slope $m_k$ and offset $a_k$ are derived as

$$
m_{k, l} = r_l (\rho_{k-1} + \rho_{k})
$$

$$
a_{k, l} = - r_l \rho_{k-1} \rho_{k}
$$

where $\rho_k$ are suitably chosen points on the loss parabola. For details on how these points are derived see the [original PR](https://github.com/PyPSA/PyPSA/pull/1495).

The losses are bounded from above by the secant approximation at full load, $\max_k \left( m_{k,l} \bar{p}_{l,t} \overline{P}_{l} + a_{k,l} \right)$. For extendable lines, $\overline{P}_{l}$ is here the maximum capacity `s_nom_max`.

### Tangent-Based Linearization

!!! hint "Warning: Depending on parameters, some lines can be lossless when the tangent-based linearization is used"
    - The tangent-based approximation is designed to underestimate losses
    - Its segments depend on `s_nom_max`
    - The first segment models zero losses
    - If a line has `s_nom_max > 2 * n_segments * s_nom_opt` then that line is lossless, since all flows stay in the first segment of the approximation.

For the tangent-based linearization the slope $m_k$ and offset $a_k$ are derived as:

$$
\psi_{l,t}(k) = r_{l} \left(\frac{k}{n} \cdot \bar{p}_{l,t} \overline{P}_{l} \right)^2
$$

$$
m_k = \frac{d \psi_{l,t}(k)}{dk} = 2 r_{l} \left(\frac{k}{n} \cdot \bar{p}_{l,t} \overline{P}_{l} \right)
$$

$$
a_k = \psi_{l,t}(k) - m_k \left(\frac{k}{n} \cdot \bar{p}_{l,t} \overline{P}_{l} \right)
$$

The higher the number of tangents, the more accurate the approximation, but also the more constraints are added to the optimisation problem. Typically, 2-4 tangents are sufficient for a reasonably accurate approximation.


More details on this implementation can be found in Neumann et al. (2022)[^5].

## Examples


<div class="grid cards" markdown>

-   :material-notebook:{ .lg .middle } **Meshed AC-DC Networks**

    ---

    Builds a stylized 3-node AC network coupled via AC-DC converters to a 3-node DC network.

    [:octicons-arrow-right-24: Go to example](../../examples/ac-dc-lopf.ipynb)


-   :material-notebook:{ .lg .middle } **Negative LMPs from Line Congestion**

    ---

    Explores how Kirchhoff's Voltage Law can lead to negative locational marginal prices when lines are congested.

    [:octicons-arrow-right-24: Go to example](../../examples/negative-prices-kvl-baker.ipynb)

</div>

[^1]: J. Hörsch, H. Ronellenfitsch, D. Witthaut, T. Brown (2018), [Linear optimal power flow using cycle flows](https://www.sciencedirect.com/science/article/abs/pii/S0378779617305138), Electric Power Systems Research, 158, 126-135, doi:10.1016/j.epsr.2017.12.034.

[^2]: N. Deo, G. M. Prabhu, M. S. Krishnamoorthy (1982), [Algorithms for Generating Fundamental Cycles in a Graph](https://doi.org/10.1145/355984.355988), ACM Transactions on Mathematical Software, 8 (1), 26-42, doi:10.1145/355984.355988.

[^3]: S. Hagspiel, C. Jägemann, D. Lindenberger, T. Brown, S. Cherevatskiy, E. Tröster (2014), [Cost-optimal power system extension under flow-based market coupling](https://doi.org/10.1016/j.energy.2014.01.025), Energy, 66, 654-666, doi:10.1016/j.energy.2014.01.025.

[^4]: J. Verboomen, D. Van Hertem, P. H. Schavemaker, W. L. Kling, R. Belmans (2008), [Analytical Approach to Grid Operation With Phase Shifting Transformers](https://doi.org/10.1109/TPWRS.2007.913197), IEEE Transactions on Power Systems, 23 (1), 41-46, doi:10.1109/TPWRS.2007.913197. See Section III-A "Linearized Power Flow", eq. (3).

[^5]: F. Neumann, V. Hagenmeyer, T. Brown (2022), [Assessments of linear power flow and transmission loss approximations in coordinated capacity expansion problems](https://doi.org/10.1016/j.apenergy.2022.118859), Applied Energy, 314, 118859, doi:10.1016/j.apenergy.2022.118859.

[^gsk]: D. Schönheit, R. Weinhold and C. Dierstein (2020), [The impact of different strategies for generation shift keys (GSKs) on the flow-based market coupling domain: A model-based analysis of Central Western Europe](https://doi.org/10.1016/j.apenergy.2019.114067), Applied Energy, 258, 114067, doi:10.1016/j.apenergy.2019.114067.
