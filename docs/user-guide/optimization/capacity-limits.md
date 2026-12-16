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

When the unit was running in the previous snapshot ($u_{i,s,t-1} = 1$), the big-M term vanishes and the normal ramp-up limit $\mathrm{ru}_{i,s,t}$ (`ramp_limit_up`) applies. When $u_{i,s,t-1} = 0$, the big-M relaxes the constraint, allowing unrestricted ramp-up. The start-up ramp limit $\mathrm{rusu}_{i,s}$ (`ramp_limit_start_up`) is enforced only during start-up events ($\mathrm{su}_{i,s,t} = 1$). The same logic applies symmetrically to ramp-down and shut-down constraints.

??? note "Symbols"

    === "Generator"

        <!-- md:spec-legend generators_p_upper_big_m generators_p_upper_commitment generators_p_lower_commitment generators_p_lower_nonnegative generators_ramp_limit_up_running generators_ramp_limit_start_up generators_ramp_limit_down_running generators_ramp_limit_shut_down -->

    === "Link"

        <!-- md:spec-legend links_p_upper_big_m links_p_upper_commitment links_p_lower_commitment links_p_lower_nonnegative links_ramp_limit_up_running links_ramp_limit_start_up links_ramp_limit_down_running links_ramp_limit_shut_down -->


## Modularity Constraints

The capacity expansion can be further constrained to be a whole number of modules (e.g. $\nu_{i} \in \mathbb{N}$) of a modular capacity `p_nom_mod` to represent fixed block sizes of added components (e.g. fixed block size of a nuclear power plant or a fixed capacity of a new circuit).

If `{p,s,e}_nom_mod>0`, the nominal capacity is given by:

<!-- md:spec-table generators_p_nom_modularity links_p_nom_modularity processes_p_nom_modularity lines_s_nom_modularity transformers_s_nom_modularity stores_e_nom_modularity storage_units_p_nom_modularity -->

### Modular and Committable Components

When extendable components additionally have **modular capacities** activated (`p_nom_mod > 0`) and are **committable** (`committable=True`), the formulation differs from the big-M approach above. Instead of a binary on/off status variable, the status variable becomes an **integer** representing the **number of committed modules** inside the component.

#### Module-Level Commitment Formulation

For modular committable components, two integer variables are introduced:

- $\nu_{i}$: Number of modules built (determines total capacity)
- $u_{i,s,t}$: Number of modules committed at snapshot $t$ (determines operational state)

The capacity is constrained to be a multiple of the module size:

=== "Generator"

    <!-- md:spec-table generators_p_nom_modularity generators_status_upper -->

=== "Link"

    <!-- md:spec-table links_p_nom_modularity links_status_upper -->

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

    The status before the first snapshot is reconstructed from `up_time_before` (default 1) and `down_time_before`. A fixed modular unit that was on runs all its installed modules. For an extendable modular unit, the number of modules is a variable, so **one module is assumed to be already committed**. For example, if the optimizer invests in 5 modules and commits all 5 in the first snapshot, only 4 start-up events are counted ($\mathrm{su}_{i,s,t} \geq 5 - 1 = 4$). To charge start-up costs for all modules, set `up_time_before=0`. This also applies to the non-modular (big-M) committable formulation.

??? note "Symbols"

    === "Generator"

        <!-- md:spec-legend generators_p_nom_modularity generators_status_upper generators_p_lower_commitment_modular generators_p_upper_commitment_modular generators_start_up_transition generators_shut_down_transition -->

    === "Link"

        <!-- md:spec-legend links_p_nom_modularity links_status_upper links_p_lower_commitment_modular links_p_upper_commitment_modular links_start_up_transition links_shut_down_transition -->


## Compatibility of Capacity Expansion with Unit Commitment Features

The following table summarizes which unit commitment features are compatible with the two formulations:

| Feature | Committable + Extendable (Big-M) | Modular + Committable |
|---------|----------------------------------|----------------------|
| Start-up costs | ✓ | ✓ |
| Shut-down costs | ✓ | ✓ |
| Minimum part-load (`p_min_pu`) | ✓ | ✓ (per module)¹ |
| Ramp limits (`ramp_limit_up/down`) | ✓ | ✓² |
| Stand-by costs | ✓ | ✓ |
| Minimum up time (`min_up_time`) | ✓ | ✗ |
| Minimum down time (`min_down_time`) | ✓ | ✓ |
| Up time before (`up_time_before`) | ✓ | ✗ |
| Down time before (`down_time_before`) | ✓ | ✗ |

---

¹ For modular components, `p_min_pu` and `p_max_pu` apply to **each committed module**. The minimum/maximum power is calculated as `p_min_pu × p_nom_mod × status` where `status` is the number of committed modules.

² For modular + committable components, ramp limits apply to **each committed module**, like the part-load constraints. The ramp-up constraint is `p_t - p_{t-1} ≤ ramp_limit_up × p_nom_mod × status_{t-1} + ramp_limit_start_up × p_nom_mod × (status_t - status_{t-1})`, where `status` is the number of committed modules. This holds for fixed and extendable modular committable components alike.


## Fixed Capacity

Additionally, the nominal capacity can be fixed to a certain value $\tilde{G}_{i}$ for generators, $\tilde{F}_{k}$ for links, $\tilde{R}_{m}$ for processes, $\tilde{P}_{l}$ for lines and transformers, $\tilde{E}_{y}$ for stores, and $\tilde{H}_{v}$ for storage units. In this case, the nominal capacity is given by:

<!-- md:spec-table generators_p_nom_set links_p_nom_set processes_p_nom_set lines_s_nom_set transformers_s_nom_set stores_e_nom_set storage_units_p_nom_set -->

The dual variables of these constraints are only stored in `n.model`.

!!! note "Why not just set `p_nom_extendable=False`?"

    Using `p_nom_extendable=False` means the capacity is fixed and not optimized. However, sometimes we need to fix the capacity to a specific value while still keeping track of the dual variables associated with capacity constraints. Setting `{p,s,e}_nom_set` allows for this while maintaining `p_nom_extendable=True`.

??? note "Symbols"

    === "Generator"

        <!-- md:spec-legend generators_p_nom_lower generators_p_nom_upper generators_p_nom_modularity generators_p_nom_set -->

    === "Link"

        <!-- md:spec-legend links_p_nom_lower links_p_nom_upper links_p_nom_modularity links_p_nom_set -->

    === "Process"

        <!-- md:spec-legend processes_p_nom_lower processes_p_nom_upper processes_p_nom_modularity processes_p_nom_set -->

    === "Line"

        <!-- md:spec-legend lines_s_nom_lower lines_s_nom_upper lines_s_nom_modularity lines_s_nom_set -->

    === "Transformer"

        <!-- md:spec-legend transformers_s_nom_lower transformers_s_nom_upper transformers_s_nom_modularity transformers_s_nom_set -->

    === "Store"

        <!-- md:spec-legend stores_e_nom_lower stores_e_nom_upper stores_e_nom_modularity stores_e_nom_set -->

    === "StorageUnit"

        <!-- md:spec-legend storage_units_p_nom_lower storage_units_p_nom_upper storage_units_p_nom_modularity storage_units_p_nom_set -->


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
