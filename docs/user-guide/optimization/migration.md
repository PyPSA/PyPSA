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
n.model["generators_p"].solution.sel(scenario="base").to_pandas()

# Use the new name: the spec key.
n.model.constraints["generators_p_upper"]  # was Generator-fix-p-upper
n.model.constraints["buses_nodal_balance"]  # was Bus-meshed-<k>-nodal_balance
n.model.variables["links_p_piecewise"].sel(port=2)  # was Link-p2_piecewise

# Change a built-in entry with an override, not with a define_* function.
n.optimize(overrides=[{"constraints": {"generators_p_upper": None}}])
```

To change the formulation, see
[Overriding the formulation](custom-constraints.md#overriding-the-formulation).

## Dimensions

* **Order.** Each variable and constraint lists the dimension of a
  component's units first, then its other dimensions by name, as
  `(name, snapshot)` or `(name, scenario, snapshot)`. Before, `snapshot` or
  `scenario` came first. Every other entry lists its dimensions by their
  name in the specification, and a dimension renamed to `name` keeps its
  place: `buses_nodal_balance` is over `(name, scenario, snapshot)`, but a
  group entry over `zone` is over `(scenario, snapshot, name)`. An entry
  without `name` lists its dimensions by name only, as `cycles_voltage_law`
  over `(cycle, scenario, snapshot)`. Some piecewise
  entries put `_breakpoint` last. Select by label, as `.sel(name=...)`.
* **Scenario.** A network without scenarios has a `scenario` dimension with
  the one label `"base"` on every entry that depends on the scenario, as
  `generators_p` over `(name, scenario, snapshot)`. Entries that all scenarios
  share, as `generators_p_nom`, have no `scenario` dimension. The expressions
  of `n.optimize.expressions` carry the dimension too. Use
  `.sel(scenario="base")` or `.squeeze("scenario")`. See
  [#2139](https://github.com/PyPSA/PyPSA/issues/2139).
* **Shared capacities.** In a network with scenarios, the capacity bounds, as
  `generators_p_nom_lower`, have one row per asset, not one per asset and
  scenario, because all scenarios share the build. The duals are one value
  per asset. A `p_nom_set` that differs across scenarios raises a `ValueError`.
* **Masks.** An entry lists every unit of its component and masks the units
  without a row. For example, `generators_p_nom` lists the non-extendable
  generators too, and `flow_based_net_position` lists every bus. A constraint
  without any row is left out of the model. `cycles_voltage_law` has no
  empty rows for periods with fewer cycles.

## Renamed and merged entries

| Before | Now |
|---|---|
| `<Component>-<attr>`, as `Generator-p`, `Line-s` | the spec key `<list_name>_<attr>`, as `generators_p`, `lines_s`, all in snake case; the key is the name in `n.model` |
| `Generator-fix-p-upper`, `Generator-ext-p-upper` | `generators_p_upper`, one constraint for fixed and extendable units; the same for `_lower`, lines (`lines_s_upper`), stores (`stores_e_upper`) and storage units (`storage_units_p_dispatch_upper`) |
| `Generator-com-p-lower`, `Generator-com-p-upper` | `generators_p_lower_commitment`, `generators_p_upper_commitment` |
| `Generator-p_nom` | `generators_p_nom`; `generators_p_nom_given` is the parameter |
| `Generator-status`, `-start_up`, `-shut_down` | the expressions `n.model.expressions["generators_status"]`, `generators_start_up`, `generators_shut_down`; the variables are split, see [Unit commitment](unit-commitment.md#linearization) |
| a custom constraint `Generator-<name>` or `GlobalConstraint-<name>`, whose dual is written to the network | `generators_<name>`, `global_constraints_<name>`; under the old name the constraint holds, but its dual is not written |
| `GlobalConstraint-<label>`, one per global constraint | `global_constraints_upper`, `_lower`, `_equal`, one per sense, over `name`, as `.sel(name="co2_limit")` |
| `Kirchhoff-Voltage-Law` | `cycles_voltage_law` |
| `Generator-p-ramp_limit_up` | `generators_ramp_limit_up` |
| `Generator-com-up-time` | `generators_min_up_time` |
| dual `mu_upper`, `mu_lower`, as `n.generators_t.mu_upper` | `mu_<constraint without the component>`, as `mu_p_upper`, `mu_s_upper`, `mu_e_upper`, `mu_p_dispatch_upper` |
| dual of a custom constraint `Generator-<x>` with `assign_all_duals=True` | name the constraint `generators_<x>` and lay it over `name`: its dual becomes `mu_<x>`. Under any other name, the dual stays in `n.model` and PyPSA logs it as not assigned |
| `Bus-meshed-<k>-nodal_balance` | `buses_nodal_balance`; `meshed_thresholds` is deprecated and has no effect |
| `Link-p2_piecewise`, one variable per port | `links_p_piecewise` over the dimension `port` |
| `..._order_binary`, `..._link`, `..._output_link` of a piecewise curve | `<curve>_order`, as `generators_marginal_cost_incremental_order`, and one constraint per quantity, as `<curve>_p` and `<curve>_cost` |
| dimension `_breakpoint_piece` | `_breakpoint` |
| dimensions `Carrier`, `periods` of the growth limit | `name`, `period` of `carriers_growth_limit` |
| `CVaR-excess-s1`, one per scenario | `cvar_excess` over `scenario` |
| `Line-loss_tangents-1-1`, one per cut | `lines_loss_cuts_pos`, `_neg` over `cut` |
| dimension `secant` of the loss secants | `cut` |
| `Line-fix-s-upper-security-for-Line-outage-in-sub-network-0` | `lines_s_upper_security` over `outage`, for all sub-networks and periods |

Transformers follow lines. Only the variable of a piecewise curve, as
`generators_marginal_cost_piecewise`, has a stable name. The names of its helper
variables and constraints can change between releases.

## Removed functions

The modules `pypsa.optimization.constraints` and `pypsa.optimization.variables`
and the `define_*` functions are removed. Importing a removed name raises an
`ImportError` that names the entries which replace it. In the table,
`<list_name>` stands for the list name of a component, as `generators`, and
`<attr>` and `<nom>` for its dispatch and capacity attributes, as `p` and
`p_nom`. Files are under `pypsa/optimization/spec/`.

| Removed from `pypsa.optimization` | Now in the specification |
|---|---|
| `constraints.define_operational_constraints_for_non_extendables`, `define_operational_constraints_for_extendables` | `<list_name>_<attr>_lower`, `_upper` |
| `constraints.define_operational_constraints_for_committables` | `<list_name>_p_lower_commitment`, `_p_upper_commitment` and more (`traits/commitment.yaml`) |
| `constraints.define_committability_variables_constraints_with_fixed_upper_limit`, `define_committability_variables_constraints_with_variable_upper_limit` | `<list_name>_status_upper`, `_start_up_upper`, `_shut_down_upper` |
| `constraints.define_maintenance_constraints` | `<list_name>_maintenance_*` (`traits/maintenance.yaml`) |
| `constraints.define_nominal_constraints_for_extendables` | `<list_name>_<nom>_lower`, `_upper` |
| `constraints.define_fixed_nominal_constraints` | `<list_name>_<nom>_set` |
| `constraints.define_modular_constraints` | `<list_name>_<nom>_modularity` |
| `constraints.define_fixed_operation_constraints` | `<list_name>_<attr>_set` |
| `constraints.define_ramp_limit_constraints` | `<list_name>_ramp_limit_*` (`traits/ramping.yaml`) |
| `constraints.define_ramp_cost_constraints` | `<list_name>_ramp_balance` (`traits/ramping.yaml`) |
| `constraints.define_total_supply_constraints` | `<list_name>_e_sum_min`, `_e_sum_max` |
| `constraints.define_nodal_balance_constraints` | `buses_nodal_balance` |
| `constraints.define_kirchhoff_voltage_constraints` | `cycles_voltage_law` |
| `constraints.define_voltage_angle_constraints` | `lines_v_ang_lower`, `_upper`, `transformers_v_ang_*` |
| `constraints.define_storage_unit_constraints` | `storage_units_energy_balance` |
| `constraints.define_store_constraints` | `stores_energy_balance` |
| `constraints.define_tangent_loss_constraints`, `define_secant_loss_constraints` | `<list_name>_loss_upper`, `_loss_cuts_pos`, `_loss_cuts_neg` |
| `variables.define_operational_variables` | `<list_name>_<attr>`, as `generators_p`, `lines_s`, `stores_e` |
| `variables.define_nominal_variables` | `<list_name>_<nom>` |
| `variables.define_modular_variables` | `<list_name>_n_mod` |
| `variables.define_status_variables`, `define_start_up_variables`, `define_shut_down_variables` | `<list_name>_status_strict`, `_start_up_strict`, `_shut_down_strict`, and `_linearized` for relaxed units. The expressions `<list_name>_status`, `_start_up`, `_shut_down` pick the one of each unit |
| `variables.define_maintenance_variables`, `define_maintenance_start_variables`, `define_maintenance_capacity_variables`, `define_maintenance_status_variables` | `<list_name>_maintenance`, `_maintenance_start`, `_maintenance_capacity`, `_maintenance_status` |
| `variables.define_spillage_variables` | `<list_name>_spill` |
| `variables.define_phase_shift_variables` | `transformers_phase_shift` |
| `variables.define_loss_variables` | `<list_name>_loss` |
| `variables.define_cvar_variables` | `cvar`, `cvar_a`, `cvar_theta` |
| `global_constraints.define_primary_energy_limit`, `define_operational_limit`, `define_tech_capacity_expansion_limit`, `define_transmission_volume_expansion_limit`, `define_transmission_expansion_cost_limit` | `global_constraints_upper`, `_lower`, `_equal`, over the expressions `primary_energy`, `operational_limit`, `tech_capacity_expansion`, `transmission_volume_expansion`, `transmission_expansion_cost` |
| `global_constraints.define_growth_limit` | `carriers_growth_limit` |
| `piecewise.define_piecewise` | `<list_name>_<attr>_piecewise`, tuned by `piecewise_options` |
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
  the model build name the unit dimension after the class name of the
  component in snake case, as `line`, while the model itself uses `name`.
