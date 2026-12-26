<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

Two components are available for modelling storage: [`Store`][pypsa.components.Stores] and [`StorageUnit`][pypsa.components.StorageUnits]. See
the [Store Component](../components/stores.md) and [Storage Unit Component](../components/storage-units.md) descriptions for an overview of
the conceptual differences. The [trait `storage`](formulation/traits/storage.md) states the formulation shared by both.


## Stores

Stores $y$ have three time-dependent variables, the net dispatch $h_{y,s,t}$ in MW (positive when discharging), the charge $h^{+}_{y,s,t}$ in MW and the energy level $e_{y,s,t}$ in MWh. The discharge $h_{y,s,t} + h^{+}_{y,s,t}$ is derived. Only $h_{y,s,t}$ enters the nodal balance.

The energy level $e_{y,s,t}$ is constrained by maximum and minimum energy levels.

The same constraints bound the energy level and the power of both non-extendable (`e_nom_extendable=False`) and extendable (`e_nom_extendable=True`) stores:

<!-- md:spec-table stores_e_lower stores_e_upper stores_p_lower stores_p_upper stores_p_store_lower stores_p_store_upper -->

where the rated capacity $E^{\mathrm{rat}}_{y,s}$ is the energy capacity to be optimised, $E_{y}$, for an extendable store. For a non-extendable store, it is the nominal energy capacity $\hat{e}_{y,s}$ (`e_nom`), or zero where `e_nom` is infinite. $\underline{e}_{y,s,t}$ and $\bar{e}_{y,s,t}$ are time-dependent restrictions on the energy level given per unit of nominal capacity, $\tau_{y,s}$ (`max_hours`) is the number of hours at full power that fill the store, and $\bar{h}_{y,s,t}$ and $\underline{h}_{y,s,t}$ restrict discharging and charging per unit of the power capacity $E^{\mathrm{rat}}_{y,s} / \tau_{y,s}$ (usually $\underline{h}_{y,s,t}$ is negative, -1 by default). The power constraints are only built where `max_hours` is finite; by default (`max_hours` infinite) charging and discharging power are unconstrained. For stores with unit efficiencies, no direction-specific marginal costs and an infinite `cycles_max`, $h^{+}_{y,s,t}$ is fixed to zero ($\bar{h}^{+,\mathrm{pu}}_{y,s,t} = 0$) and the charging bound applies to $h_{y,s,t}$ directly ($\underline{h}^{\mathrm{pu}}_{y,s,t} = \underline{h}_{y,s,t} / \tau_{y,s}$), which avoids a degenerate pair of variables; the outputs `p_dispatch` and `p_store` are then split by sign. Otherwise the discharge floor is zero and the charging bound applies to $h^{+}_{y,s,t}$ ($\bar{h}^{+,\mathrm{pu}}_{y,s,t} = -\underline{h}_{y,s,t} / \tau_{y,s}$).

The dual variables of the energy level bounds are stored in `n.stores_t.mu_e_lower` and `n.stores_t.mu_e_upper`, those of the power bounds in `mu_p_lower`, `mu_p_upper`, `mu_p_store_lower` and `mu_p_store_upper` with `assign_all_duals=True`.

!!! note "Capacity limits of [`Store`][pypsa.components.Stores] components"

    For handling of capacity limits, see the <!-- md:guide optimization/capacity-limits.md --> section.

The variables can also be fixed to certain values:

<!-- md:spec-table stores_e_set stores_p_set -->

The power and energy variables are related by the **storage consistency** equation:

<!-- md:spec stores_energy_balance -->

which is equivalent to $\eta^{\mathrm{store}} h^{+} - (h + h^{+}) / \eta^{\mathrm{dispatch}}$ in terms of charge and discharge.

Here $\eta^{\mathrm{stand}}_{y,s,t}$ is the share of energy kept over the snapshot after standing losses (e.g. thermal losses in thermal storage), $(1 - \text{standing\_loss})^{w^{\mathrm{s}}_t}$, $\eta^{\mathrm{store}}_{y,s,t}$ and $\eta^{\mathrm{dispatch}}_{y,s,t}$ are the efficiencies for power going into and out of the store, and $w^{\mathrm{s}}_t$ is the snapshot weighting (defaulting to 1 hour). The spillage variable is only created for stores with positive inflow. The dual variable of the storage consistency equation represents the marginal storage value (also known as water value in the hydro-electricity literature) and is stored in `n.stores_t.mu_energy_balance`.

The marginal costs enter the objective as $o_{y,s,t}\, h_{y,s,t} + o^{-}_{y,s,t} (h_{y,s,t} + h^{+}_{y,s,t}) + o^{+}_{y,s,t}\, h^{+}_{y,s,t}$, i.e. `marginal_cost` applies to the net dispatch while `marginal_cost_dispatch` and `marginal_cost_store` apply to one direction each. See the [Store component](../components/stores.md#marginal-costs) description.

Furthermore, there are two options for specifying the energy level before the first snapshot:

1. Set `e_cyclic=False` (default) and the value of `e_initial` in MWh.
2. Set `e_cyclic=True` and the optimisation sets the initial energy to be equal to the final energy level.

<!-- md:spec stores_level_carried_in stores_level_before -->

!!! note "[`Store`][pypsa.components.Stores] cyclicity constraints with multiple investment periods"

    For how storage cyclicity constraints are handled with multiple investment periods, see the [Pathway Planning](pathway-planning.md) section.

### Cycle Limits

Stores may wear out with use. The attribute `cycles_max` limits the number of equivalent full cycles over all snapshots of the optimisation, including all investment periods. One cycle is a discharge equal to the energy capacity. The limit stays linear for extendable capacities. The formulation follows eq. (22) in Cardoso et al. (2018).[^1]

<!-- md:spec-table stores_cycles_max -->

Stores with a finite `cycles_max` always get the separate charging variable $h^{+}_{y,s,t}$, so that the discharge $h_{y,s,t} + h^{+}_{y,s,t}$ is well defined. Where unit efficiencies and no direction-specific marginal costs make simultaneous charging and discharging free, the reported `p_store` and `p_dispatch` are netted and split by sign of $h_{y,s,t}$.

In a rolling horizon optimisation, the cycles of previous windows count against `cycles_max`.

A cycle life $N^\textrm{life}$ over a technical lifetime $L^\textrm{life}$ translates into `cycles_max` $= N^\textrm{life} \cdot Y / L^\textrm{life}$ for an optimisation over $Y$ years.

??? note "Symbols"

    <!-- md:spec-legend stores_e_lower stores_e_upper stores_p_lower stores_p_upper stores_p_store_lower stores_p_store_upper stores_e_set stores_p_set stores_energy_balance stores_level_carried_in stores_level_before stores_cycles_max -->

## Storage Units

Storage units $v$ have three time-dependent variables, the discharge $h^{-}_{v,s,t}$ in MW, the charge $h^{+}_{v,s,t}$ in MW and the state of charge $\mathrm{soc}_{v,s,t}$ in MWh.

With a storage unit the nominal state of charge may not be independently optimised from the nominal power output (they are linked by the maximum hours parameter `max_hours`) and the nominal charging power is linked to the maximum discharging power.

The same constraints bound the charge ($h^{+}_{v,s,t}$), discharge ($h^{-}_{v,s,t}$), and state of charge ($\mathrm{soc}_{v,s,t}$) variables of both non-extendable (`p_nom_extendable=False`) and extendable (`p_nom_extendable=True`) storage units:

<!-- md:spec-table storage_units_p_dispatch_lower storage_units_p_dispatch_upper storage_units_p_store_lower storage_units_p_store_upper storage_units_state_of_charge_lower storage_units_state_of_charge_upper -->

where the rated capacity $H^{\mathrm{rat}}_{v,s}$ is the power capacity to be optimised, $H_{v}$, for an extendable storage unit. For a non-extendable storage unit, it is the nominal power capacity $\hat{h}_{v,s}$, or zero where `p_nom` is infinite. $\bar{h}_{v,s,t}$ is a time-dependent restriction on the discharge per unit of nominal capacity, $\underline{h}_{v,s,t}$ is a time-dependent restriction on the maximum charge per unit of nominal capacity (usually negative, -1 by default), and `max_hours` is the number of hours at nominal power that fill the state of charge.

The dual variables of the discharge bounds are stored in `n.storage_units_t.mu_p_dispatch_lower` and `mu_p_dispatch_upper`. Those of the other bounds are stored as `mu_<bound>` with `assign_all_duals=True`, as `mu_state_of_charge_upper` for `storage_units_state_of_charge_upper`.

!!! note "Capacity limits of [`StorageUnit`][pypsa.components.StorageUnits] components"

    For handling of capacity limits, see the <!-- md:guide optimization/capacity-limits.md --> section.

All three variables can also be fixed to certain values $\tilde{h}^{-}_{v,s,t}$, $\tilde{h}^{+}_{v,s,t}$, and $\tilde{\mathrm{soc}}_{v,s,t}$:

<!-- md:spec-table storage_units_p_dispatch_set storage_units_p_store_set storage_units_state_of_charge_set -->

The dual variable of the fixed state of charge is stored in `n.storage_units_t.mu_state_of_charge_set`. An example use case would be if a storage unit must be empty and/or full every day.

The charging, discharging and state of charge variables are related by:

<!-- md:spec storage_units_energy_balance -->

$\eta^{\mathrm{stand}}_{v,s,t}$ is the share of energy kept over the snapshot after standing losses (e.g. thermal losses for thermal storage), $(1 - \text{standing\_loss})^{w^{\mathrm{s}}_t}$. $\eta^{\mathrm{store}}_{v,s,t}$ and $\eta^{\mathrm{dispatch}}_{v,s,t}$ are the efficiencies for power going into and out of the storage unit, and $w^{\mathrm{s}}_t$ is the snapshot weighting for stores (e.g. 1 hour).
The dual variable represents the marginal storage value (also known as water value in the hydro-electricity literature) and is stored in `n.storage_units_t.mu_energy_balance`.

Furthermore, there are two options for specifying the state of charge before the first snapshot:

1. Set `cyclic_state_of_charge=False` (default) and the value of `state_of_charge_initial` in MWh.
2. Set `cyclic_state_of_charge=True` and the optimisation set the initial state of charge to the final state of charge.

<!-- md:spec storage_units_level_carried_in storage_units_level_before -->

!!! note "[`StorageUnit`][pypsa.components.StorageUnits] cyclicity constraints with multiple investment periods"

    For how store cyclicity constraints are handled with multiple investment periods, see the [Pathway Planning](pathway-planning.md) section.


??? note "Symbols"

    <!-- md:spec-legend storage_units_p_dispatch_lower storage_units_p_dispatch_upper storage_units_p_store_lower storage_units_p_store_upper storage_units_state_of_charge_lower storage_units_state_of_charge_upper storage_units_p_dispatch_set storage_units_p_store_set storage_units_state_of_charge_set storage_units_energy_balance storage_units_level_carried_in storage_units_level_before -->

## Examples


<div class="grid cards" markdown>

-   :material-notebook:{ .lg .middle } **Storage Units as Links & Stores**

    ---

    Shows how storage units can be replaced by more fundamental links and stores.

    [:octicons-arrow-right-24: Go to example](../../examples/replace-generator-storage-units-with-store.ipynb)

</div>

[^1]: G. Cardoso, T. Brouhard, N. DeForest, D. Wang, M. Heleno, L. Kotzur (2018), [Battery aging in multi-energy microgrid design using mixed integer linear programming](https://doi.org/10.1016/j.apenergy.2018.09.185), Applied Energy, 231, 1059-1069.
