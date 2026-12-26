<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Capacity Limits

!!! note "Process formulation"

    Unless stated otherwise, all formulations shown for [`Link`][pypsa.components.Links] apply analogously to [`Process`][pypsa.components.Processes] by replacing $(f,\hat f,F,k)$ with $(r,\hat r,R,m)$ and `Link-*` with `Process-*` in the constraint names.

## Upper and Lower Bounds

If the nominal capacity of a component is also the subject of optimisation (e.g. with decision variable $G_{i}$ for generators), limits on the installable capacity may also be introduced (e.g. $\underline{G}_{i}$ and $\bar{G}_{i}$). The [trait `capacity`](formulation/traits/capacity.md) states them:

<!-- md:spec-table generators_p_nom_lower generators_p_nom_upper links_p_nom_lower links_p_nom_upper processes_p_nom_lower processes_p_nom_upper lines_s_nom_lower lines_s_nom_upper transformers_s_nom_lower transformers_s_nom_upper stores_e_nom_lower stores_e_nom_upper storage_units_p_nom_lower storage_units_p_nom_upper -->

The dual variables of the lower and upper bounds are only stored in `n.model`, e.g. `n.model.constraints["generators_p_nom_upper"].dual`.

In a [stochastic network](stochastic.md), all scenarios share the built capacity. The bounds may differ by scenario, but only the tightest applies: the largest `p_nom_min` and the smallest `p_nom_max` over the scenarios. A fixed capacity `p_nom_set` must be the same in all scenarios.

## Committable and Extendable Components

When components are both **committable** (`committable=True`) and **extendable** (e.g. `p_nom_extendable=True`), the optimizer co-optimizes both capacity expansion and operational unit commitment. The challenge is that the upper bound on dispatch becomes nonlinear: $g_{i,s,t} \leq u_{i,s,t} \cdot G_{i}$ (the product of binary status $u$ and continuous capacity $G$). To maintain a Mixed-Integer Linear Programme (MILP), PyPSA uses a **big-M formulation** that replaces this nonlinear constraint with linear constraints:

=== "Generator"

    <!-- md:spec-table generators_p_upper_big_m generators_p_upper_commitment generators_p_lower_commitment generators_p_lower_nonnegative -->

=== "Link"

    <!-- md:spec-table links_p_upper_big_m links_p_upper_commitment links_p_lower_commitment links_p_lower_nonnegative -->

=== "Process"

    <!-- md:spec-table processes_p_upper_big_m processes_p_upper_commitment processes_p_lower_commitment processes_p_lower_nonnegative -->

where $M_{i,s}$ is a sufficiently large constant (the "big-M") and $\bar{g}$, $\bar{f}$, $\bar{r}$ are the maximum per-unit dispatch limits (`p_max_pu`, default 1). When the status $u = 0$, the big-M constraint forces dispatch to zero. When $u = 1$, the lower bound becomes $g \geq \underline{g} \cdot G$ (minimum part-load) and the upper bound is $g \leq \bar{g} \cdot G$ (capacity limit).

### Big-M Parameter Configuration

The big-M constant must be large enough to not constrain the optimization, but not so large as to cause numerical issues. PyPSA automatically infers an appropriate value based on the network's peak load:

!!! note "Background"

    $$M = 10 \cdot \max_t \sum_{j \in \mathcal{D}} d_{j,s,t}$$

    where $d_{j,s,t}$ is the demand of load $j$ at snapshot $t$. The factor of 10 provides a safety margin.

The big-M value can be manually overridden using the `committable_big_m` parameter:

```python
n.optimize(committable_big_m=value)
```

!!! warning "Big-M Size Warning"

    If the optimized capacity $G_{i}$, $F_{k}$ or $R_{m}$ exceeds the big-M value, PyPSA will issue a warning. In this case, increase the big-M value manually to ensure the formulation remains valid.

### Ramp Constraints for Extendable Committable Components

For components that are both committable and extendable with ramp limits, a big-M formulation is used to handle the interaction between ramp limits and the commitment status. Four constraints are added — two for ramping up (during normal operation and during start-up) and two for ramping down (during normal operation and during shut-down):

=== "Generator"

    <!-- md:spec-table generators_ramp_limit_up_running generators_ramp_limit_start_up generators_ramp_limit_down_running generators_ramp_limit_shut_down -->

=== "Link"

    <!-- md:spec-table links_ramp_limit_up_running links_ramp_limit_start_up links_ramp_limit_down_running links_ramp_limit_shut_down -->

=== "Process"

    <!-- md:spec-table processes_ramp_limit_up_running processes_ramp_limit_start_up processes_ramp_limit_down_running processes_ramp_limit_shut_down -->

When the unit was running in the previous snapshot ($u_{i,s,t-1} = 1$), the big-M term vanishes and the normal ramp-up limit $\mathrm{ru}_{i,s,t}$ (`ramp_limit_up`) applies, times the hours since the previous snapshot. When $u_{i,s,t-1} = 0$, the big-M relaxes the constraint, allowing unrestricted ramp-up. The start-up ramp limit $\mathrm{rusu}_{i,s}$ (`ramp_limit_start_up`) is enforced only during start-up events ($\mathrm{su}_{i,s,t} = 1$). The same logic applies symmetrically to ramp-down and shut-down constraints.

??? note "Symbols"

    === "Generator"

        <!-- md:spec-legend generators_p_upper_big_m generators_p_upper_commitment generators_p_lower_commitment generators_p_lower_nonnegative generators_ramp_limit_up_running generators_ramp_limit_start_up generators_ramp_limit_down_running generators_ramp_limit_shut_down -->

    === "Link"

        <!-- md:spec-legend links_p_upper_big_m links_p_upper_commitment links_p_lower_commitment links_p_lower_nonnegative links_ramp_limit_up_running links_ramp_limit_start_up links_ramp_limit_down_running links_ramp_limit_shut_down -->


## Modularity Constraints

Extendable components can add an integer decision variable, the module count, to their capacity expansion.
The `build_mode` attribute selects one of three cases per asset:

| `build_mode` | `{p,s,e}_nom_mod` | Capacity | Typical use |
|--------------|-------------------|----------|-------------|
| `"continuous"` (default) | 0¹ | any value between `{p,s,e}_nom_min` and `{p,s,e}_nom_max` | Plain capacity expansion |
| `"semi_continuous"` | 0 | zero, or between `{p,s,e}_nom_min` and `{p,s,e}_nom_max`, decided by a binary build decision | Capacity-independent costs, e.g. grid connection, land acquisition or project development |
| `"modular"` | > 0 | a whole number of modules of size `{p,s,e}_nom_mod` | Fixed block sizes, e.g. a nuclear power plant or a new circuit |

¹ On a fixed, non-committable asset, a module size is unused and [`n.consistency_check()`][pypsa.Network.consistency_check] logs a warning.

For each mode, the figure shows which capacities are feasible and how `build_cost` lifts their cost above the dashed `capital_cost · p_nom` line.

<figure>
--8<-- "docs/assets/images/build-modes.svg"
</figure>

The [trait `capacity`](formulation/traits/capacity.md) reads `build_mode` into two conditions. An extendable asset in either mode gets a module count:

<!-- md:spec generators_modular generators_semi_continuous generators_built_in_modules generators_n_mod -->

Other components follow the same pattern, e.g. `links_n_mod` or `stores_n_mod`.

Optimising raises a `ValueError` for any other value of `build_mode`, for `build_mode="modular"` without a finite `{p,s,e}_nom_mod>0` and for an extendable semi-continuous asset with an infinite `{p,s,e}_nom_max` (see [Fixed Module Sizes](#fixed-module-sizes) and [Semi-continuous Capacity](#semi-continuous-capacity)).
[`n.consistency_check()`][pypsa.Network.consistency_check] raises a `ConsistencyError` for `{p,s,e}_nom_mod>0` with `build_mode="semi_continuous"`, for `{p,s,e}_nom_mod>0` on an extendable or committable asset without `build_mode="modular"`, and for `build_cost` or `build_cost_overnight` on an extendable asset with `build_mode="continuous"`.
On a fixed asset, it logs a warning for `build_mode="semi_continuous"`, `build_cost` and `build_cost_overnight`, because the optimisation does not use them.
That is, a network whose capacities were fixed after an earlier optimisation stays valid.

!!! warning "Module size without `build_mode`"

    PyPSA 1.x treated an extendable or committable asset with `{p,s,e}_nom_mod>0` and the default `build_mode="continuous"` as `build_mode="modular"`.
    Since PyPSA 2.0, this raises a `ConsistencyError`. Set `build_mode="modular"` explicitly, also on non-extendable committable assets whose module size sets the number of committed modules.

Each module, or the build decision of a semi-continuous asset, incurs the capacity-independent `build_cost` in the objective (see [Build Costs](objective.md#build-costs)).
The variables are available as `n.model.variables["generators_n_mod"]` (and likewise for the other components).
The optimised value is written back to the static output `n_mod_opt` (e.g. `n.generators.n_mod_opt`), which is `NaN` for assets without modules or that are not extendable.
The variable carries neither a snapshot nor a scenario dimension.

### Fixed Module Sizes

If `build_mode="modular"`, the nominal capacity is given by:

<!-- md:spec-table generators_p_nom_modularity links_p_nom_modularity processes_p_nom_modularity lines_s_nom_modularity transformers_s_nom_modularity stores_e_nom_modularity storage_units_p_nom_modularity -->

The plain bounds of [Upper and Lower Bounds](#upper-and-lower-bounds) apply to the total capacity.
A modular asset needs a finite module size:

<!-- md:spec generators_modular_has_a_module_size -->

### Semi-continuous Capacity

If `build_mode="semi_continuous"`, the module count is a binary build decision. It decides _whether_ the asset is built, separately from how much capacity is built.
The capacity bounds are scaled by this build decision, so the lower bound only applies if the asset is built:

<!-- md:spec-table generators_p_nom_lower_semi_continuous generators_p_nom_upper_semi_continuous links_p_nom_lower_semi_continuous links_p_nom_upper_semi_continuous processes_p_nom_lower_semi_continuous processes_p_nom_upper_semi_continuous lines_s_nom_lower_semi_continuous lines_s_nom_upper_semi_continuous transformers_s_nom_lower_semi_continuous transformers_s_nom_upper_semi_continuous stores_e_nom_lower_semi_continuous stores_e_nom_upper_semi_continuous storage_units_p_nom_lower_semi_continuous storage_units_p_nom_upper_semi_continuous -->

These bounds replace the plain bounds of [Upper and Lower Bounds](#upper-and-lower-bounds).
The upper bound must be finite, so PyPSA does not need a big-M constant in its place:

<!-- md:spec generators_semi_continuous_has_a_finite_p_nom_max -->

### Modular and Committable Components

When extendable components additionally have **fixed module sizes** (`build_mode="modular"` and `p_nom_mod > 0`) and are **committable** (`committable=True`), the formulation differs from the big-M approach above. Instead of a binary on/off status variable, the status variable becomes an **integer** representing the **number of committed modules** inside the component.

#### Module-Level Commitment Formulation

For modular committable components, two integer variables are introduced:

- $\nu_{i}$: Number of modules built (determines total capacity)
- $u_{i,s,t}$: Number of modules committed at snapshot $t$ (determines operational state)

The capacity is constrained to be a multiple of the module size:

=== "Generator"

    <!-- md:spec-table generators_p_nom_modularity generators_status_upper generators_start_up_upper generators_shut_down_upper -->

=== "Link"

    <!-- md:spec-table links_p_nom_modularity links_status_upper links_start_up_upper links_shut_down_upper -->

At the first snapshot, the shut-downs may also use the modules committed before the horizon. That is, a module that is initially committed can shut down even if no module is built.

The dispatch constraints enforce that power output respects the number of committed modules:

=== "Generator"

    <!-- md:spec-table generators_p_lower_commitment_modular generators_p_upper_commitment_modular -->

=== "Link"

    <!-- md:spec-table links_p_lower_commitment_modular links_p_upper_commitment_modular -->

Note that the minimum and maximum part-load parameters ($\underline{g}$ and $\bar{g}$) apply **per committed module**, not to the total capacity.

#### Start-up and Shut-down for Modular Components

Start-up and shut-down variables track changes in the number of committed modules:

=== "Generator"

    <!-- md:spec-table generators_start_up_transition generators_shut_down_transition -->

=== "Link"

    <!-- md:spec-table links_start_up_transition links_shut_down_transition -->

The start-up and shut-down cost terms in the objective function are multiplied by the number of modules being started or stopped.

!!! warning "Initial status affects start-up costs"

    The status before the first snapshot is reconstructed from `up_time_before` (default 1) and `down_time_before`. A fixed modular unit that was on runs all its installed modules. For an extendable modular unit, the number of modules is a variable, so **one module is assumed to be already committed**. For example, if the optimizer invests in 5 modules and commits all 5 in the first snapshot, only 4 start-up events are counted ($\mathrm{su}_{i,s,t} \geq 5 - 1 = 4$). If no module is built, that module can shut down in the first snapshot, and a minimum up time from `up_time_before` only applies if at least one module is built (see [Semi-continuous Capacity and Unit Commitment](#semi-continuous-capacity-and-unit-commitment)). To start the horizon with no module committed and to charge start-up costs for all modules, set `up_time_before=0`. This also applies to the non-modular (big-M) committable formulation.

??? note "Symbols"

    === "Generator"

        <!-- md:spec-legend generators_p_nom_modularity generators_status_upper generators_start_up_upper generators_shut_down_upper generators_p_lower_commitment_modular generators_p_upper_commitment_modular generators_start_up_transition generators_shut_down_transition -->

    === "Link"

        <!-- md:spec-legend links_p_nom_modularity links_status_upper links_start_up_upper links_shut_down_upper links_p_lower_commitment_modular links_p_upper_commitment_modular links_start_up_transition links_shut_down_transition -->


### Semi-continuous Capacity and Unit Commitment

A committable, semi-continuous asset uses the big-M dispatch formulation of [Committable and Extendable Components](#committable-and-extendable-components).
The status is additionally limited by the build decision, and the dispatch of an offline asset is bounded from below by the big-M constant:

=== "Generator"

    <!-- md:spec-table generators_status_upper_built generators_p_lower_off generators_min_up_time_built -->

=== "Link"

    <!-- md:spec-table links_status_upper_built links_p_lower_off links_min_up_time_built -->

=== "Process"

    <!-- md:spec-table processes_status_upper_built processes_p_lower_off processes_min_up_time_built -->

An asset that is not built has zero capacity and zero status, so its dispatch is zero, also with a negative `p_min_pu`.
An offline asset that is built also has zero dispatch.
An asset that is built behaves exactly as an ordinary committable, extendable component.
The start-up and shut-down variables are not limited by the build decision.
That is, an asset that is committed before the optimisation horizon can shut down in the first snapshot without being built.

The last constraint applies in the snapshots in which a start-up before the optimisation horizon still holds the asset up through its [minimum up time](unit-commitment.md). It replaces the up time brought into the horizon in the minimum up-time constraint, so this only binds if the asset is built.
It also applies to extendable modular committables, where the largest number of modules is `p_nom_max` over `p_nom_mod`, rounded up. For semi-continuous assets it is 1.

With `committable_linearized=True`, the status is relaxed but the build decision stays binary.
In contrast, committables with fixed module sizes cannot be linearised and raise a `ValueError`:

<!-- md:spec generators_relaxed_is_not_modular -->

??? note "Symbols"

    === "Generator"

        <!-- md:spec-legend generators_status_upper_built generators_p_lower_off generators_min_up_time_built generators_up_time_carried -->

    === "Link"

        <!-- md:spec-legend links_status_upper_built links_p_lower_off links_min_up_time_built links_up_time_carried -->

    === "Process"

        <!-- md:spec-legend processes_status_upper_built processes_p_lower_off processes_min_up_time_built processes_up_time_carried -->


## Compatibility of Capacity Expansion with Unit Commitment Features

The following table summarizes which unit commitment features are compatible with the two formulations:

| Feature | Committable + Extendable (Big-M) | Modular + Committable |
|---------|----------------------------------|----------------------|
| Start-up costs | ✓ | ✓ |
| Shut-down costs | ✓ | ✓ |
| Minimum part-load (`p_min_pu`) | ✓ | ✓ (per module)¹ |
| Ramp limits (`ramp_limit_up/down`) | ✓ | ✓² |
| Stand-by costs | ✓ | ✓ |
| Minimum up time (`min_up_time`) | ✓ | ✓³ |
| Minimum down time (`min_down_time`) | ✓ | ✓³ |
| Up time before (`up_time_before`) | ✓ | ✓³ |
| Down time before (`down_time_before`) | ✓ | ✓³ |

---

¹ For modular components, `p_min_pu` and `p_max_pu` apply to **each committed module**. The minimum/maximum power is calculated as `p_min_pu × p_nom_mod × status` where `status` is the number of committed modules.

² For modular + committable components, ramp limits apply to **each committed module**, like the part-load constraints. The ramp-up constraint is `p_t - p_{t-1} ≤ ramp_limit_up × h × p_nom_mod × status_{t-1} + ramp_limit_start_up × p_nom_mod × (status_t - status_{t-1})`, where `status` is the number of committed modules and `h` the hours between the two snapshots. This holds for fixed and extendable modular committable components alike.

³ For modular + committable components, minimum up and down times apply to the **number of committed modules**, which `start_up` and `shut_down` count. A minimum up time from `up_time_before` only applies if at least one module is built.


## Fixed Capacity

Additionally, the nominal capacity can be fixed to a certain value $\tilde{G}_{i}$ for generators, $\tilde{F}_{k}$ for links, $\tilde{R}_{m}$ for processes, $\tilde{P}_{l}$ for lines and transformers, $\tilde{E}_{y}$ for stores, and $\tilde{H}_{v}$ for storage units. In this case, the nominal capacity is given by:

<!-- md:spec-table generators_p_nom_set links_p_nom_set processes_p_nom_set lines_s_nom_set transformers_s_nom_set stores_e_nom_set storage_units_p_nom_set -->

The dual variables of these constraints are only stored in `n.model`.

!!! note "Why not just set `p_nom_extendable=False`?"

    Using `p_nom_extendable=False` means the capacity is fixed and not optimized. However, sometimes we need to fix the capacity to a specific value while still keeping track of the dual variables associated with capacity constraints. Setting `{p,s,e}_nom_set` allows for this while maintaining `p_nom_extendable=True`.

??? note "Symbols"

    === "Generator"

        <!-- md:spec-legend generators_p_nom_lower generators_p_nom_upper generators_p_nom_lower_semi_continuous generators_p_nom_upper_semi_continuous generators_p_nom_modularity generators_p_nom_set -->

    === "Link"

        <!-- md:spec-legend links_p_nom_lower links_p_nom_upper links_p_nom_lower_semi_continuous links_p_nom_upper_semi_continuous links_p_nom_modularity links_p_nom_set -->

    === "Process"

        <!-- md:spec-legend processes_p_nom_lower processes_p_nom_upper processes_p_nom_lower_semi_continuous processes_p_nom_upper_semi_continuous processes_p_nom_modularity processes_p_nom_set -->

    === "Line"

        <!-- md:spec-legend lines_s_nom_lower lines_s_nom_upper lines_s_nom_lower_semi_continuous lines_s_nom_upper_semi_continuous lines_s_nom_modularity lines_s_nom_set -->

    === "Transformer"

        <!-- md:spec-legend transformers_s_nom_lower transformers_s_nom_upper transformers_s_nom_lower_semi_continuous transformers_s_nom_upper_semi_continuous transformers_s_nom_modularity transformers_s_nom_set -->

    === "Store"

        <!-- md:spec-legend stores_e_nom_lower stores_e_nom_upper stores_e_nom_lower_semi_continuous stores_e_nom_upper_semi_continuous stores_e_nom_modularity stores_e_nom_set -->

    === "StorageUnit"

        <!-- md:spec-legend storage_units_p_nom_lower storage_units_p_nom_upper storage_units_p_nom_lower_semi_continuous storage_units_p_nom_upper_semi_continuous storage_units_p_nom_modularity storage_units_p_nom_set -->


## Examples


<div class="grid cards" markdown>

-   :material-notebook:{ .lg .middle } **Modular Capacity Expansion**

    ---

    Models discrete capacity additions with integer constraints on investment
    decisions considering predefined unit sizes.

    [:octicons-arrow-right-24: Go to example](../../examples/modular-expansion.ipynb)

-   :material-notebook:{ .lg .middle } **Committable and Extendable Components**

    ---

    Co-optimize capacity expansion and unit commitment using big-M linearization.
    Demonstrates continuous capacity decisions with start-up/shut-down costs,
    ramp limits, and minimum load constraints.

    [:octicons-arrow-right-24: Go to example](../../examples/committable-extendable.ipynb)

-   :material-notebook:{ .lg .middle } **Modular and Committable Components**

    ---

    Model discrete capacity blocks with unit commitment where status represents
    the number of committed modules. Shows modular gas turbines, HVDC links,
    and multi-module operational dynamics.

    [:octicons-arrow-right-24: Go to example](../../examples/modular-committable.ipynb)

</div>
