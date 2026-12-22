<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Migrating Model Code

[`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] builds the
linopy model from a YAML specification of the formulation, see
[Formulation (generated)](formulation/index.md). Before, the
`define_*` functions built it. The results written to the
network do not change. The layout of `n.model` changes. This page is for code
that reads or extends the model, as in `extra_functionality`.

## Quick fixes

Most code needs one of three changes:

``` py
# Select by label, not by position, and drop the new scenario dimension.
n.model["Generator_p"].solution.sel(scenario="base").to_pandas()

# Use the new name: the spec key.
n.model.constraints["Generator_p_upper"]      # was Generator-fix-p-upper
n.model.constraints["Bus_nodal_balance"]      # was Bus-meshed-<k>-nodal_balance
n.model.variables["Link_p_piecewise"].sel(port=2)  # was Link-p2_piecewise

# Change a built-in entry with an override, not with a define_* function.
n.optimize(overrides=[{"constraints": {"Generator_p_upper": None}}])
```

To change the formulation, see
[Overriding the formulation](custom-constraints.md#overriding-the-formulation).

## Dimensions

* **Order.** Each variable and constraint lists the dimension `name` first,
  then its other dimensions by name, as `(name, snapshot)` or
  `(name, scenario, snapshot)`. Before, `snapshot` or `scenario` came first.
  An entry without `name` lists its dimensions by name only, as
  `Cycle_voltage_law` over `(cycle, scenario, snapshot)`. Some piecewise
  entries put `_breakpoint` last. Select by label, as `.sel(name=...)`.
* **Scenario.** A network without scenarios has a `scenario` dimension with
  the one label `"base"` on every entry that depends on the scenario, as
  `Generator_p` over `(name, scenario, snapshot)`. Entries that all scenarios
  share, as `Generator_p_nom`, have no `scenario` dimension. The expressions
  of `n.optimize.expressions` carry the dimension too. Use
  `.sel(scenario="base")` or `.squeeze("scenario")`. See
  [#2139](https://github.com/PyPSA/PyPSA/issues/2139).
* **Shared capacities.** In a network with scenarios, the capacity bounds, as
  `Generator_p_nom_lower`, have one row per asset, not one per asset and
  scenario, because all scenarios share the build. The duals are one value
  per asset. A `p_nom_set` that differs across scenarios raises a `ValueError`.
* **Masks.** An entry lists every unit of its component and masks the units
  without a row. For example, `Generator_p_nom` lists the non-extendable
  generators too, and `FlowBased_net_position` lists every bus. A constraint
  without any row is left out of the model. `Cycle_voltage_law` has no
  empty rows for periods with fewer cycles.

## Renamed and merged entries

| Before | Now |
|---|---|
| `<Component>-<attr>`, as `Generator-p`, `Line-s` | the spec key `<Component>_<attr>`, as `Generator_p`, `Line_s`; the key is the name in `n.model` |
| `Generator-fix-p-upper`, `Generator-ext-p-upper` | `Generator_p_upper`, one constraint for fixed and extendable units; the same for `_lower`, lines (`Line_s_upper`), stores (`Store_e_upper`) and storage units (`StorageUnit_p_dispatch_upper`) |
| `Generator-com-p-lower`, `Generator-com-p-upper` | `Generator_p_lower_commitment`, `Generator_p_upper_commitment` |
| `Generator-p_nom` | `Generator_p_nom`; `Generator_p_nom_given` is the parameter |
| `GlobalConstraint-<label>`, one per global constraint | `GlobalConstraint_upper`, `_lower`, `_equal`, one per sense, over `name`, as `.sel(name="co2_limit")` |
| `Kirchhoff-Voltage-Law` | `Cycle_voltage_law` |
| `Generator-p-ramp_limit_up` | `Generator_ramp_limit_up` |
| `Generator-com-up-time` | `Generator_min_up_time` |
| dual `mu_upper`, `mu_lower`, as `n.generators_t.mu_upper` | `mu_<constraint without the component>`, as `mu_p_upper`, `mu_s_upper`, `mu_e_upper`, `mu_p_dispatch_upper` |
| `Bus-meshed-<k>-nodal_balance` | `Bus_nodal_balance`; `meshed_thresholds` is deprecated and has no effect |
| `Link-p2_piecewise`, one variable per port | `Link_p_piecewise` over the dimension `port` |
| `..._order_binary`, `..._link`, `..._output_link` of a piecewise curve | `<curve>_order`, as `Generator_marginal_cost_incremental_order`, and one constraint per quantity, as `<curve>_p` and `<curve>_cost` |
| dimension `_breakpoint_piece` | `_breakpoint` |
| `CVaR-excess-s1`, one per scenario | `CVaR_excess` over `scenario` |
| `Line-loss_tangents-1-1`, one per cut | `Line_loss_cuts_pos`, `_neg` over `cut` |
| dimension `secant` of the loss secants | `cut` |
| `Line-fix-s-upper-security-for-Line-outage-in-sub-network-0` | `Line_s_upper_security` over `outage`, for all sub-networks and periods |

Transformers follow lines. Only the variable of a piecewise curve, as
`Generator_marginal_cost_piecewise`, has a stable name. The names of its helper
variables and constraints can change between releases.

## Removed functions

The modules `pypsa.optimization.constraints` and `pypsa.optimization.variables`
and the `define_*` functions are removed. Importing a removed name raises an
`ImportError` that names the entries which replace it. In the table,
`<Component>` stands for a component, as `Generator`, and `<attr>` and `<nom>`
for its dispatch and capacity attributes, as `p` and `p_nom`. Files are under
`pypsa/optimization/spec/`.

| Removed from `pypsa.optimization` | Now in the specification |
|---|---|
| `constraints.define_operational_constraints_for_non_extendables`, `define_operational_constraints_for_extendables` | `<Component>_<attr>_lower`, `_upper` |
| `constraints.define_operational_constraints_for_committables` | `<Component>_p_lower_commitment`, `_p_upper_commitment` and more (`traits/commitment.yaml`) |
| `constraints.define_committability_variables_constraints_with_fixed_upper_limit`, `define_committability_variables_constraints_with_variable_upper_limit` | `<Component>_status_upper`, `_start_up_upper`, `_shut_down_upper` |
| `constraints.define_maintenance_constraints` | `<Component>_maintenance_*` (`traits/maintenance.yaml`) |
| `constraints.define_nominal_constraints_for_extendables` | `<Component>_<nom>_lower`, `_upper` |
| `constraints.define_fixed_nominal_constraints` | `<Component>_<nom>_set` |
| `constraints.define_modular_constraints` | `<Component>_<nom>_modularity` |
| `constraints.define_fixed_operation_constraints` | `<Component>_<attr>_set` |
| `constraints.define_ramp_limit_constraints` | `<Component>_ramp_limit_*` (`traits/ramping.yaml`) |
| `constraints.define_ramp_cost_constraints`, `constraints.ramp_down` | `<Component>_ramp_up_lower`, the expression `<Component>_ramp_down` (`traits/ramping.yaml`) |
| `constraints.define_total_supply_constraints` | `<Component>_e_sum_min`, `_e_sum_max` |
| `constraints.define_nodal_balance_constraints` | `Bus_nodal_balance` |
| `constraints.define_kirchhoff_voltage_constraints` | `Cycle_voltage_law` |
| `constraints.define_voltage_angle_constraints` | `Line_v_ang_lower`, `_upper`, `Transformer_v_ang_*` |
| `constraints.define_storage_unit_constraints` | `StorageUnit_energy_balance` |
| `constraints.define_store_constraints` | `Store_energy_balance` |
| `constraints.define_tangent_loss_constraints`, `define_secant_loss_constraints` | `<Component>_loss_upper`, `_loss_cuts_pos`, `_loss_cuts_neg` |
| `variables.define_operational_variables` | `<Component>_<attr>`, as `Generator_p`, `Line_s`, `Store_e` |
| `variables.define_nominal_variables` | `<Component>_<nom>` |
| `variables.define_modular_variables` | `<Component>_n_mod` |
| `variables.define_status_variables`, `define_start_up_variables`, `define_shut_down_variables` | `<Component>_status_strict`, `_start_up_strict`, `_shut_down_strict`, and `_linearized` for relaxed units. The expressions `<Component>_status`, `_start_up`, `_shut_down` pick the one of each unit |
| `variables.define_maintenance_variables`, `define_maintenance_start_variables`, `define_maintenance_capacity_variables`, `define_maintenance_status_variables` | `<Component>_maintenance`, `_maintenance_start`, `_maintenance_capacity`, `_maintenance_status` |
| `variables.define_spillage_variables` | `<Component>_spill` |
| `variables.define_phase_shift_variables` | `Transformer_phase_shift` |
| `variables.define_loss_variables` | `<Component>_loss` |
| `variables.define_cvar_variables` | `CVaR`, `CVaR_a`, `CVaR_theta` |
| `global_constraints.define_primary_energy_limit`, `define_operational_limit`, `define_tech_capacity_expansion_limit`, `define_transmission_volume_expansion_limit`, `define_transmission_expansion_cost_limit` | `GlobalConstraint_upper`, `_lower`, `_equal`, over the expressions `primary_energy`, `operational_limit`, `tech_capacity_expansion`, `transmission_volume_expansion`, `transmission_expansion_cost` |
| `global_constraints.define_growth_limit` | `Carrier_growth_limit` |
| `piecewise.define_piecewise` | `<Component>_<attr>_piecewise`, tuned by `piecewise_options` |
| `optimize.define_objective` | `objective`, over the expression `total_cost` |
| `constraints.DEG2RAD`, `constraints.PHASE_SHIFT`, `constraints.ENERGY_WEIGHTING`, `constraints.ENERGY_LIMITS` | no replacement |

## Other changes

* **Sparse backend.** The model is always built on linopy's sparse backend,
  so a bus with many attached components no longer pads every row of the
  nodal balance. linopy refuses `model_kwargs={"sparse": False}`. Expressions
  in `extra_functionality` are sparse too. See
  [#2141](https://github.com/PyPSA/PyPSA/issues/2141).
* **Order of the problem.** The rows and columns of the problem come in a new
  order. If the optimum is not unique, the solver can return another optimal
  solution, so duals such as the `mu` of a global constraint or the
  `marginal_price` of a bus can differ.
* **Errors.** Unsupported input raises a `ValueError` that quotes the broken
  assumption, where some cases raised `NotImplementedError`. Error messages of
  the model build name the unit dimension after the component, as `Line`,
  while the model itself uses `name`.
