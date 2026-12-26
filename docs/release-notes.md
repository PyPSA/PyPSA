<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Release Notes

## Upcoming Release

!!! info "Upcoming Release"

    The features listed below have not yet been released, but will be included in the
    next update! If you would like to use these features in the meantime, you will need
    to install the `master` branch, e.g. `pip install git+https://github.com/pypsa/pypsa`.

### Breaking Changes

- Ramp limits and minimum up and down times count in hours instead of snapshots, from the `stores` column of `n.snapshot_weightings`. This concerns `ramp_limit_up`, `ramp_limit_down`, `min_up_time`, `min_down_time`, `up_time_before` and `down_time_before`. Networks with hourly snapshots keep their results. See [how to convert the values](./user-guide/v2-guide.md#ramp-limits-and-minimum-times). (<!-- md:pr 2315 -->)
- The `delay` attributes of links and processes count in hours, from the `stores` instead of the `generators` column of `n.snapshot_weightings`, and can have decimals. A delay that ends inside a snapshot is no longer rounded up. Its energy is split over the snapshots it arrives in, so a delay neither creates nor loses energy where snapshots differ in length. `c.get_delay_shares()` replaces `c.get_delay_source_indexer()`. See [how to keep the old delays](./user-guide/v2-guide.md#delays). (<!-- md:pr 2316 -->)
- With `multi_investment_periods=True`, minimum up and down times end with their period, as ramp limits do. (<!-- md:pr 2315 -->)
- `maintenance_duration` counts the hours of the `stores` instead of the `generators` column of `n.snapshot_weightings`. With `multi_investment_periods=True`, a maintenance event no longer runs from one period into the next, and hours between left-out snapshots count. (<!-- md:pr 2317 -->)
- Remove the features deprecated since version 1.0, such as `n.iterate_components()`, `n.df()`, `n.pnl()`, the wrappers in `pypsa.descriptors`, `n.plot.iplot()`, plural map arguments (`bus_sizes`) and `aggregate_across_components` in statistics. The `StorageUnit` component and the components API are not affected. See [Upgrading to PyPSA v2.0](./user-guide/v2-guide.md) for the full list with replacements. (<!-- md:pr 2299 -->)
- `n.objective` now includes the capital cost of the whole capacity of extendable assets. It no longer subtracts the cost of the capacity they already have, and `n.objective_constant` is zero. Pass `include_objective_constant=True` to [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] for the old value. (<!-- md:pr 2299 -->)
- [`n.get_switchable_as_dense()`][pypsa.Network.get_switchable_as_dense] returns columns in the order of `inds`, keeps duplicates and raises a `KeyError` for unknown names. (<!-- md:pr 2299 -->)
- String data keeps the pandas `str` dtype on import, instead of `object`. (<!-- md:pr 2299 -->)
- The arguments after `groupby_method` of the functions in `n.statistics` and `n.optimize.expressions` are keyword-only. (<!-- md:pr 2299 -->)
- Capacity limits in bus columns, as `nom_max_onwind`, raise a `ValueError` in the optimization. Use a global constraint of type `tech_capacity_expansion_limit`. (<!-- md:pr 2299 -->)
- `n.cluster.temporal.segment()` requires `tsam>=3`.
- `{p,s,e}_nom_mod > 0` on an extendable or committable asset needs `build_mode="modular"`. [`n.consistency_check()`][pypsa.Network.consistency_check] raises otherwise; it no longer counts as modular. [`c.modulars`][pypsa.Components.modulars] holds only assets with `build_mode="modular"`. (<!-- md:pr 1945 -->)
- Component names must now be unique across component types. Buses, carriers, sub-networks, line types, transformer types and global constraints are exempt. `n.add` raises on a clash. Importers and spatial clustering rename clashing components with a warning and list them in `n.deduplicated_names`. The storage-hvdc and scigrid-de examples are renamed accordingly. (<!-- md:pr 2229 -->)

### Features

- Add the datarecord format (Python 3.12+, `pip install pypsa[datarecord]`). Write a store with [`n.export_to_datarecord()`][pypsa.network.io.NetworkIOMixin.export_to_datarecord] and open it with `pypsa.Network(path)` or [`Network.from_datarecord()`][pypsa.Network.from_datarecord], optionally at a given `revision=`. Data is loaded lazily on first access. [`n.commit()`][pypsa.network.io.NetworkIOMixin.commit] writes the changes as a new revision and only touches the attributes that were read. A network whose snapshots are not datetime is refused at the call. Custom columns and time series are kept, and data the format cannot hold raises an error. See [Datarecord Storage](./user-guide/datarecord.md). (<!-- md:pr 2229 -->, <!-- md:pr 2298 -->)
- Add the `build_mode` attribute to build extendable capacities as `"continuous"` (default), `"semi_continuous"` (binary build decision) or `"modular"` (fixed-size modules), and the capacity-independent `build_cost`. A new consistency check, `unused_attributes`, flags attributes that an asset does not use. See [capacity limits](./user-guide/optimization/capacity-limits.md#modularity-constraints). (<!-- md:pr 1945 -->)
- New example networks from PyPSA-Eur: [pypsa.examples.british_isles_grid][], the high-voltage grid of Great Britain and Ireland, and [pypsa.examples.europe_bidding_zones][], Europe at bidding-zone resolution. (<!-- md:pr 2260 -->)
- Add `status_max` to cap the number of online modules of a committable generator, link or process over time. See [availability limits](./user-guide/optimization/unit-commitment.md#availability-limits). (<!-- md:pr 2206 -->)
- Add [numerical scaling](./user-guide/optimization/numerical-scaling.md) of optimization problems via linopy. The new attribute `scaling` of [Bus](./user-guide/components/buses.md) and [GlobalConstraint](./user-guide/components/global-constraints.md) sets the solver unit of a bus and a global constraint row, and the new argument `objective_scaling` of [`n.optimize`][pypsa.optimization.OptimizationAccessor.__call__] and related methods scales the objective. Results are reported in original units. Requires `linopy>=0.10.0`. (<!-- md:pr 2052 -->)
- [Store](./user-guide/components/stores.md) components now cover all functionality of [StorageUnit](./user-guide/components/storage-units.md) components. Stores gain a charging variable `p_store` next to the dispatch variable `p` with the efficiencies `efficiency_dispatch` and `efficiency_store`; a finite `max_hours` couples the power limits to the energy capacity `e_nom`; and `inflow` with `spill_cost` model exogenous inflow and spillage. The new attributes `marginal_cost_dispatch` and `marginal_cost_store` price discharging and charging separately, while `marginal_cost` keeps applying to the net dispatch. The outputs `p_dispatch`, `p_store` and `spill` are added. Existing store models, their results and the model variable `Store-p` (net dispatch) are unchanged. The `StorageUnit` component is deprecated and will be removed in PyPSA 2.0; adding storage units raises a `FutureWarning`. Storage units can be converted into equivalent stores with [`n.c.storage_units.convert_to_stores()`][pypsa.components.StorageUnits.convert_to_stores]. See [#1728](https://github.com/PyPSA/PyPSA/issues/1728).
- Add the attribute `cycles_max` to [Store](./user-guide/components/stores.md). It limits the number of equivalent full cycles over all snapshots of the optimisation, also for extendable capacities and across the windows of a rolling horizon. See the [:material-book-open-variant: user guide](./user-guide/optimization/storage.md#cycle-limits). (<!-- md:pr 2006 -->)
- [`add_load_shedding`][pypsa.optimization.optimize.OptimizationAccessor.add_load_shedding] takes a `carrier` argument, defaulting to `"load"`. (<!-- md:pr 2056 -->)
- Add flow-based market coupling as the global constraint type `flow_based`. [`add_flow_based`][pypsa.components.GlobalConstraints.add_flow_based] stores a zonal PTDF and RAM per critical network element, `n.optimize()` constrains the zonal net positions by `PTDF x NP <= RAM`, each zone's generation minus load lands in `n.buses_t.net_position` and the shadow prices in `n.global_constraints_t.mu_ram`. See [Flow-Based Market Coupling](./user-guide/optimization/global-constraints.md#flow-based-market-coupling) and the [example](./examples/fbmc-simple-example.ipynb). Rows may name their `domain` (e.g. Core and Nordic), each with its own zero-sum balance, and a NaN `ram` drops a CNEC in that snapshot. (<!-- md:pr 2069 -->)
- Add the volume limits `e_sum_min` and `e_sum_max` to [Link](./user-guide/components/links.md), [Process](./user-guide/components/processes.md) and [Store](./user-guide/components/stores.md) components. (<!-- md:pr 1987 -->)
    - **Behavior change**: With `multi_investment_periods=True`, `e_sum_min` and `e_sum_max` limit the total over all investment periods weighted by the investment period weighting `years`, as for `operational_limit` global constraints. Before, the energy of each period was counted once.
    - **Behavior change**: The consistency check for `e_sum_min > e_sum_max` raises with `strict=["volume_limits"]` instead of `strict=["generators"]`.
- Speed up writing optimization results back to the network, the calculation of voltage angles after the optimization and the consistency check of `p_max_pu` and `p_min_pu`, which dominated the runtime of [`n.optimize.optimize_with_rolling_horizon()`][pypsa.optimization.OptimizationAccessor.optimize_with_rolling_horizon] on large networks. The rolling horizon now also uses `io_api="direct"` for solvers that support it, unless `io_api` or `problem_fn` is passed, and runs the consistency check once for the whole network instead of for every window.
    - **Behavior change**: With `keep_files=True`, the rolling horizon no longer keeps a problem file unless `io_api` or `problem_fn` is passed, and the solver log follows the direct API.
    - **Behavior change**: The voltage angles `v_ang` after the optimization are now zero at the slack bus of each sub-network, as in [`n.lpf()`][pypsa.Network.lpf]. Before, they were shifted to zero mean per sub-network. Angle differences across lines are unchanged.
- [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] now builds its model from a YAML specification of the PyPSA formulation in `pypsa/optimization/spec/`, which linopy reads. The results written to the network are unchanged. Code that reads or extends `n.model`, as in `extra_functionality`, may need changes; see [Migrating Model Code](./user-guide/optimization/migration.md). (<!-- md:pr 2128 -->)
    - The new argument `include_expressions` builds the named expressions of the specification into `n.model.expressions`, as `total_cost`. See [Reading expressions](./user-guide/optimization/custom-constraints.md#reading-expressions). (<!-- md:pr 2210 -->)
    - [`n.optimize.spec()`][pypsa.optimization.OptimizationAccessor.spec] returns the specification of the next build, with all overrides laid over it.
    - The math in the docs is generated from the YAML files, see [Formulation (generated)](./user-guide/optimization/formulation/index.md).
    - **Behavior change**: PyPSA now requires Python 3.12 and `linopy>=1.0`.
    - **Behavior change**: The modules `pypsa.optimization.constraints` and `pypsa.optimization.variables` and the `define_*` functions are removed. Importing a removed name raises an `ImportError` that names its replacement.
    - **Behavior change**: Variables, constraints and dimensions of `n.model` are renamed, merged and reordered. Each name is its key in the specification: the list name of the component, then the quantity and the bound, all in snake case, as `generators_p_upper`. Fixed and extendable units share one constraint. All global constraints of one sense share one constraint over `name`, as `global_constraints_upper`. Entries of the whole system open with a lower-case prefix, as `cycles_voltage_law`, `cvar_`, `flow_based_` and `outages_`. Shadow prices take the constraint name without the component: `mu_upper` becomes `mu_p_upper` for generators, links and processes, `mu_s_upper` for lines and transformers, `mu_e_upper` for stores and `mu_p_dispatch_upper` for storage units, and likewise for `mu_lower`. The [migration guide](./user-guide/optimization/migration.md) lists the old and new names. Every scenario-dependent entry has a `scenario` dimension, with the label `"base"` in a network without scenarios. The model is always sparse. (<!-- md:pr 2263 -->, <!-- md:pr 2296 -->)
    - **Behavior change**: One rule names the dimensions of `n.model`: the table that prefixes an entry has its dimension renamed to `name`, every other dimension keeps its spec name. So `carriers_growth_limit` is over `name` and `period` instead of `Carrier` and `periods`, `buses_injection`, group entries such as `country_cap` and composite entries such as `battery_duration` are over `name`, and an override entry without such a prefix keeps `generator`. (<!-- md:pr 2296 -->)
- Add overrides, the long-term replacement of `extra_functionality` in a shareable form. An override adds, replaces or removes variables, constraints and other entries of the specification in YAML or as a dictionary, without linopy code. Pass it for one call with `n.optimize(overrides=[...])`, or store it on the network with [`n.optimize.overrides.register()`][pypsa.optimization.overrides.Overrides.register], so copies, saved files and every later build apply it. An override names the unit dimensions by class name in snake case, as `dims: [scenario, snapshot, generator]`, and reads a mapping by its subject, as `generator[bus]`, `generator[country]` for a group or `battery[charger]` for a composite member. An infinite bound is a missing value, so a condition tests the bare name, as `where: generators_p_nom_max`. See [Overriding the formulation](./user-guide/optimization/custom-constraints.md#overriding-the-formulation). (<!-- md:pr 2128 -->, <!-- md:pr 2211 -->, <!-- md:pr 2296 -->)
- Add [composites](./user-guide/optimization/composites.md), reusable and shareable building blocks that bundle several components with the optimization formulation that ties them. A composite type is written in YAML. It holds its parameters, its member components as templates, and the variables and constraints of that formulation, as a battery whose charger and discharger share one inverter rating. Register a type with `n.composites.register("battery.yaml")`, then add and remove instances with `n.add("battery", ...)` and `n.remove("battery", ...)`. Each instance is plain components, so statistics, plots and IO work as before, and `groupby="composite"` groups the results by instance. The network keeps its types, so copies and saved files rebuild the same model. (<!-- md:pr 2205 -->)
- Add the attribute `committable_linearized` to generators, links and processes. It relaxes the unit commitment of single components, so large units can keep integer commitment while small ones are relaxed. See the [:material-book-open-variant: user guide](./user-guide/optimization/unit-commitment.md#linearization). (<!-- md:pr 2297 -->)
    - **Behavior change**: `generators_status`, `generators_start_up` and `generators_shut_down` are no longer variables of `n.model`, also for links and processes. The variables are `generators_status_strict` (integer) and `generators_status_linearized` (relaxed), and likewise for the other two. The unsplit names are expressions over all committable units: read `n.model.expressions["generators_status"]` in custom constraints.
    - **Behavior change**: The patch folder `pypsa/optimization/spec/linearized_uc/` is removed. The tightening constraints, as `generators_p_upper_tightened`, are part of the default specification, and a stored override may edit them.
- Add `ramp_up_cost` and `ramp_down_cost` to generators, links and processes, which price the change in dispatch between snapshots. See the [:material-book-open-variant: user guide](./user-guide/optimization/objective.md#ramp-costs). (<!-- md:pr 2225 -->)
- The attributes `ramp_limit_start_up` and `ramp_limit_shut_down` of [Generator](./user-guide/components/generators.md), [Link](./user-guide/components/links.md) and [Process](./user-guide/components/processes.md) components are now declared as time-varying, as `ramp_limit_up` and `ramp_limit_down` already were. The consistency check now also tests their time series against `p_min_pu`. (<!-- md:pr 2251 -->)
- Add the argument `consistency_check` to [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] to skip the consistency check before building the model.
- Add [`get_segment_map()`][pypsa.clustering.temporal.TemporalClusteringMixin.get_segment_map], [`get_resample_map()`][pypsa.clustering.temporal.TemporalClusteringMixin.get_resample_map] and [`get_downsample_map()`][pypsa.clustering.temporal.TemporalClusteringMixin.get_downsample_map] to `n.cluster.temporal`. Each returns the snapshot map without building the clustered network. [`segment()`][pypsa.clustering.temporal.TemporalClusteringMixin.segment], [`resample()`][pypsa.clustering.temporal.TemporalClusteringMixin.resample] and [`downsample()`][pypsa.clustering.temporal.TemporalClusteringMixin.downsample] now apply their map with [`from_snapshot_map()`][pypsa.clustering.temporal.TemporalClusteringMixin.from_snapshot_map]. `segment()` also supports investment periods and takes `drop_duplicates=True`, which counts identical time series once. On 3030 series with 330 distinct ones, this cut the tsam run time from 94 s to 10 s.
- Add groups for non-physical data, such as countries or bidding zones, as [`n.groups`][pypsa.components.groups.GroupsStore] ([#1474](https://github.com/PyPSA/PyPSA/issues/1474)). See [Groups](./api/components/groups.md). (<!-- md:pr 2238 -->)
    - **Data**: `n.groups.add("country", ["DE", "FR"])` adds a table. A column `country` on a component or on another group maps each row to a row of the group, also through a chain, e.g. generator to bus to country.
    - **Statistics and plots**: `groupby="country"` sums per row of the group, `groupby="bidding_zone.tso"` per value of its column `tso`. Labels and colors come from the columns `nice_name` and `color`. Maps fill the shapes of a group.
    - **Optimisation**: an [override](./user-guide/optimization/custom-constraints.md#constraints-over-groups) can sum over the rows of a group and read its columns as parameters. The shadow prices return to the group.
    - **Components**: [`c.remove`][pypsa.Components.remove] is the new counterpart of `c.add`.
    - **Persistence**: all file formats, copy, slicing, merge, scenarios and clustering keep the groups. [`n.consistency_check()`][pypsa.Network.consistency_check] checks them.
    - **Behavior change**: [`rename_component_names`][pypsa.Components.rename_component_names] raises a `ValueError` if a new name exists already. Before, two components could end up with the same name.
    - **Behavior change**: With `assign_all_duals=True`, the shadow price of an override constraint over the units of one component, or over `bus`, `carrier` or `global_constraint`, is written to that component as `mu_<key>`. Before, it was dropped.

### Deprecations

- Deprecate the argument `linearized_unit_commitment` of [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] and related methods. It still relaxes all committable components for that call and raises a `FutureWarning`. Set the attribute `committable_linearized` instead. (<!-- md:pr 2297 -->)

### Enhancements

- The options `api.new_components_api` and `params.optimize.include_objective_constant` are renamed to `future.components_api` and `future.exclude_objective_constant` (the last inverted). The old names are deprecated. `PYPSA_FUTURE=true` sets both flags. See <!-- md:guide options.md -->. (<!-- md:pr 2163 -->)
- Move the topology algorithms of the passive network (sub-networks, cycle basis, incidence, PTDF, BODF) into private functions that need no network, which the `Network` and `SubNetwork` methods call. Results are unchanged. (<!-- md:pr 2200 -->)
- Declare the reference columns between component tables in one place, split [`Components`][pypsa.Components] into a table layer and an asset layer, and add an internal registry that is saved with the network. This prepares groups ([#1474](https://github.com/PyPSA/PyPSA/issues/1474)). (<!-- md:pr 2218 -->)
    - **Behavior change**: [`rename_component_names`][pypsa.Components.rename_component_names] now also updates `slack_bus` of sub-networks, `type` of lines and transformers, and `sub_network` columns. A custom column such as `carrier2` is no longer renamed together with the carrier.
    - **Behavior change**: A passive branch at a missing bus makes [`n.determine_network_topology()`][pypsa.Network.determine_network_topology] raise a `ValueError` that names the branch and the bus. Before, the error read "graph should be a square array".
- Speed up [`n.lpf_contingency()`][pypsa.Network.lpf_contingency] by building the result in one concat instead of one per outage. On the SciGrid-DE example with all 948 branch outages, it went from 1.7 s to 0.52 s. Results are unchanged. (<!-- md:pr 2233 -->)
- Speed up [`n.pf(distribute_slack=True)`][pypsa.Network.pf] with the default `slack_weights="p_set"` by computing the generator slack shares for all buses at once. (<!-- md:pr 2249 -->)

### Documentation

- Add a new example on [forecast errors and the value of foresight](./examples/forecast-errors.ipynb), which operates a price-taker battery against price forecasts that are reissued every day and settles the committed schedule at realised prices. (<!-- md:pr 1928 -->)
- Added an [example notebook](./examples/data-centre-investment.ipynb) on data centre investment with a willingness to pay, modelled as an extendable generator with negative sign and quadratic marginal costs.
- Extend the [unit commitment example](./examples/unit-commitment.ipynb) with committable demand: load shedding in blocks and flexible demand with start-up cost. (<!-- md:pr 2147 -->)
- Moved the AI-based contribution guidelines to their own page, [AI-based Contributions](contributing/ai.md), reachable at docs.pypsa.org/ai. (<!-- md:pr 2194 -->)

### Bug Fixes

- Report the power of a delayed port, as `n.links_t.p1`, with the efficiency at arrival. Before, a time-dependent efficiency was read when the energy was sent. (<!-- md:pr 2316 -->)
- Fix `n.objective` and `n.objective_constant` after [`n.optimize.optimize_transmission_expansion_iteratively()`][pypsa.optimization.OptimizationAccessor.optimize_transmission_expansion_iteratively], which left out part of the capital cost of the expanded branches. (<!-- md:pr 2299 -->)
- The statistics groupers `bus_carrier`, `country` and `location` take the bus attribute, and `carrier` the nice name, from the same network of a [`NetworkCollection`][pypsa.NetworkCollection] and the same scenario. Before, they could take it from another network or scenario. (<!-- md:pr 2238 -->)
- The shapes check of [`n.consistency_check()`][pypsa.Network.consistency_check] no longer reports every shape as unknown in networks with scenarios. (<!-- md:pr 2238 -->)
- [`n.import_from_netcdf()`][pypsa.Network.import_from_netcdf] keeps the column order of the file. Before, custom string columns moved to the end and the re-imported network did not equal the exported one. (<!-- md:pr 2238 -->)
- [`n.slice_network()`][pypsa.Network.slice_network] and `n[buses]` now keep `n.meta`, as [`n.copy()`][pypsa.Network.copy] does. (<!-- md:pr 2211 -->)
- Exporting to Excel now raises a `ValueError` for an `n.meta` entry longer than an Excel cell holds, instead of cutting it. (<!-- md:pr 2211 -->)
- **Behavior change**: Fix [`n.optimize(linearized_unit_commitment=True)`][pypsa.optimization.OptimizationAccessor.__call__] returning a wrong optimum for a committable component with a [piecewise](./user-guide/optimization/piecewise.md) `marginal_cost`, `efficiency` or `rate` curve. The relaxed status gated the curve so that a unit only partly on could not pass the first segment. Such a component now raises a `ValueError`; use the full unit commitment for it, or make it non-committable. (<!-- md:pr 2128 -->)
- Fix initially committed modular assets always building one module. (<!-- md:pr 1945 -->)
- Fix the carrier growth limit with `multi_investment_periods=True` passing rows without capacity terms to the solver with upcoming linopy releases. (<!-- md:pr 2275 -->)
- Fix the impedance and magnetising admittance of transformers without a standard type in [`n.import_from_pandapower_net()`][pypsa.network.io.NetworkIOMixin.import_from_pandapower_net]. They were scaled by the inverse rating, and the susceptance had the wrong sign. (<!-- md:pr 2259 -->)
- Fix the topology matrices on stochastic networks: `n.incidence_matrix()` and the sub-network methods `incidence_matrix()`, `calculate_B_H()`, `calculate_PTDF()` and `calculate_BODF()` raised an error about branches ending at missing buses. They now work on topology that is identical across scenarios. (<!-- md:pr 2232 -->)
- Fix [`n.merge`][pypsa.Network.merge] filling dynamic output data such as the links' `p0` with default values, even when the data was absent from both input networks. Empty time series are now skipped during the merge.
- Fix modelling-to-generate-alternatives (MGA) objectives that combine weights across component types with different names under linopy v1 semantics.
- Fix building multi-period models with [`n.optimize(multi_investment_periods=True)`][pypsa.optimization.OptimizationAccessor.__call__] when a link is inactive in some investment periods, which raised a `ValueError` about NaN constants with the stricter arithmetic of upcoming linopy releases. (<!-- md:pr 2180 -->)
- Re-exporting a network to an existing CSV folder now removes the files of components that no longer exist. Before, the stale files were kept and the removed components reappeared on import. (<!-- md:pr 2158 -->)
- Fix importing networks from Excel files given as a URL, which raised a `FileNotFoundError`. (<!-- md:pr 2158 -->)
- Fix the warning about zero series impedances in [`sub_network.calculate_B_H()`][pypsa.SubNetwork.calculate_B_H], which never fired. (<!-- md:pr 2200 -->)
- Fix ramp limits raising an error with linopy versions after 0.9.1 when optimizing only part of the snapshots of a network with investment periods, e.g. in [`n.optimize.optimize_with_rolling_horizon()`][pypsa.optimization.OptimizationAccessor.optimize_with_rolling_horizon]. (<!-- md:pr 2079 -->)
- Re-adding an existing component with piecewise data via `n.add()` without `overwrite=True` no longer appends a second curve to it. (<!-- md:pr 2153 -->)
- Fix [`n.pf(distribute_slack=True)`][pypsa.Network.pf] on single-bus sub-networks with `slack_weights` `"p_nom"`, `"p_nom_opt"` or custom weights. (<!-- md:pr 2152 -->)
- Fix compatibility with linopy 1.0. (<!-- md:pr 2129 -->)
- [`n.optimize.create_model()`][pypsa.optimization.OptimizationAccessor.create_model] now applies `pypsa.options.params.optimize.model_kwargs`, like [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__]. (<!-- md:pr 2129 -->)
- Setting `committable` on a component without unit commitment support, such as a StorageUnit or Store, now raises a clear error in the consistency check before the model is built, instead of failing with 'Variable StorageUnit-status already assigned'. (<!-- md:pr 2127 -->)
- Fix compatibility with pandas 3.1: default snapshot weightings are floats again, clustering networks without lines no longer fails, and statistics, HDF5 and netCDF export no longer emit deprecation warnings. (<!-- md:pr 2111 -->)
- Fix [`n.add()`][pypsa.Network.add] leaving `NaN` in attributes that a later call introduces, such as `efficiency2` on links added before the first link with a third bus. Existing components now get the attribute default, so the consistency check no longer warns about missing values for ports they do not have. (<!-- md:pr 2105 -->)
- **Behavior change**: The `{Component}-{attr}_set` constraints (e.g. `Generator-p_nom_set`) use the dimension `name` instead of `{Component}-{attr}_set_i`, like all other constraints. Custom constraints in `extra_functionality` that select on the old dimension need updating. (<!-- md:pr 2052 -->)
- Fix maintenance of modular committable components that are not extendable returning status `('ok', 'unknown')` without a solution. (<!-- md:pr 2100 -->)
- Fix the snapshot weightings and labels of temporal clustering. `segment()` and `downsample()` now sum the weightings of each block, so the total modelled hours stay the same. `segment()` now treats each snapshot as one time step, keeps the labels of non-datetime snapshots and applies `aggregation_rules`.
    - **Behavior change**: The clustered network changes for uneven weightings, non-hourly or non-datetime snapshots, `e_max_pu` and `e_min_pu`, and missing values, which `segment()` no longer counts as zero.
    - **Behavior change**: The snapshot map of `resample()` changes with `drop_leap_day=True` and for offsets labelled at the bin end, such as `"W"`. With `drop_leap_day=True` and no snapshot on March 1, `resample()` raises a `ValueError`. Bins whose objective weighting is zero are kept.
- Fix [`n.statistics.prices()`][pypsa.statistics.StatisticsAccessor.prices] with `groupby` dropping the `scenario` level of stochastic networks and the `network` level of network collections, averaging their prices together. Grouped prices now keep these levels like the ungrouped prices. (<!-- md:pr 2103 -->)
- Fix fixed modular committable components treating their status before the first snapshot as a single module. A unit that was on now starts with all its modules on, so it no longer pays start-ups for the other modules in the first snapshot. A unit that was off keeps all its modules off for `min_down_time`, and a unit that was on keeps them on for `min_up_time`. (<!-- md:pr 2226 -->)
    - **Behavior change**: Results of fixed modular committable components change, since `up_time_before` defaults to 1.
- Fix stochastic networks silently using the first scenario's branch impedances in all scenarios. The consistency check now raises if `v_nom`, `x_pu_eff` or `r_pu_eff` vary across scenarios. (<!-- md:pr 2104 -->)
- Fix `KeyError` in `primary_energy` global constraints with `investment_period` and per-period initial storage levels on networks without scenarios. Only the stated period's storage change is counted. (<!-- md:pr 2099 -->)
- Fix `KeyError` in `primary_energy` and `operational_limit` global constraints with per-period initial storage levels on stochastic networks with investment periods. (<!-- md:pr 2115 -->)
- **Behavior change**: Fix the storage term of `primary_energy` and `operational_limit` [global constraints](./user-guide/optimization/global-constraints.md). They now count the net energy withdrawn from stores and storage units in the counted snapshots. Before, they ignored inflow and spillage, skipped cyclic storage, and a limit on a later investment period also counted what carried-over storage drew in earlier periods. (<!-- md:pr 2133 -->)
- Fix piecewise `marginal_cost` and `efficiency` curves failing with `multi_investment_periods=True`. (<!-- md:pr 2117 -->)
- Fix [`n.optimize.optimize_with_rolling_horizon()`][pypsa.optimization.OptimizationAccessor.optimize_with_rolling_horizon] carrying storage levels to the wrong component on stochastic networks when components were added after `n.set_scenarios()`. (<!-- md:pr 2077 -->)
- Fix [`n.optimize.optimize_with_rolling_horizon()`][pypsa.optimization.OptimizationAccessor.optimize_with_rolling_horizon] skipping one step of `standing_loss` when carrying storage levels into the next window. (<!-- md:pr 2080 -->)
- Fix the `"bfs-refined"` cycle basis depending on `PYTHONHASHSEED`. Start, direction and refinement order of each cycle now follow the bus order, so two runs write the same KVL constraints and LP files. The basis can differ from v1.4.0, the optimum does not. (<!-- md:pr 2023 -->)
- Fix [`n.lpf_contingency()`][pypsa.Network.lpf_contingency] returning `NaN` for branches in AC sub-networks unaffected by the outage. Those branches now keep their base-case flows. (<!-- md:pr 2068 -->)
- Fix [`n.optimize.optimize_with_rolling_horizon()`][pypsa.optimization.OptimizationAccessor.optimize_with_rolling_horizon] leaving `n.buses_t.v_ang` with only the last window's snapshots when a sub-network has a single bus. The voltage angles now cover all snapshots, like the other time-varying outputs. (<!-- md:pr 2064 -->)
- Fix capacity statistics of [Link](./user-guide/components/links.md) and [Process](./user-guide/components/processes.md) ports with a time-varying efficiency using a stale static value. They now use the mean of the series, weighted by the generator snapshot weightings. (<!-- md:pr 2193 -->)
- Fix [`n.add()`][pypsa.Network.add] silently dropping custom time-varying attributes of all but the first call. Later calls now add their columns to the existing frame, and `overwrite=True` replaces them. (<!-- md:pr 2063 -->)
- Fix [`n.statistics.prices(weighting="load")`][pypsa.statistics.StatisticsAccessor.prices] on stochastic networks and network collections. Before, the load weights were dropped and the prices silently fell back to time weighting. Each scenario and each collection member is now weighted by its own withdrawal. (<!-- md:pr 2054 -->)
- Fix `KeyError` in [`rename_component_names`][pypsa.Components.rename_component_names] when renaming non-bus components (such as links, lines, and carriers) in an attached network ([#2057](https://github.com/PyPSA/PyPSA/issues/2057)).
- Fix [`n.optimize.optimize_with_rolling_horizon()`][pypsa.optimization.OptimizationAccessor.optimize_with_rolling_horizon] applying the full `e_sum_min` and `e_sum_max` limits in every window. Each window now gets the part of the limit left open by previous windows and the capacity of later ones. (<!-- md:pr 1987 -->)
- Fix start-up and shut-down costs ignoring the investment period weightings in networks with investment periods. They are now weighted like all other costs of the period, consistent with the pathway objective and with [`opex`][pypsa.statistics.StatisticsAccessor.opex]. (<!-- md:pr 2011 -->)
- **Behavior change**: Fix [MGA](./user-guide/optimization/modelling-to-generate-alternatives.md) near-optimal cost budgets for networks with existing extendable capacity when `include_objective_constant=False`, fixed O&M costs, or multiple investment periods. Budgets now use unrounded total system costs and apply investment-period objective weights once. Resolves [#2025](https://github.com/PyPSA/PyPSA/issues/2025) and [#1984](https://github.com/PyPSA/PyPSA/issues/1984).
- Fix ramp limits of fixed modular committable components being too loose by a factor of the number of modules. The limits multiplied the total capacity `p_nom` by the number of committed modules. They now use the module size `p_nom_mod` times the committed modules, like the dispatch bounds and the extendable case.
- Fix the minimum down time of modular committable components (`p_nom_mod` set) capping the committed modules at 1. The `{c}-com-down-time` constraint is now bounded by the number of installed modules, so only the shut-down modules stay off for `min_down_time`. (<!-- md:pr 2020 -->)
- Fix [`fom`][pypsa.statistics.StatisticsAccessor.fom], and therefore [`system_cost`][pypsa.statistics.StatisticsAccessor.system_cost], ignoring the investment period weightings in networks with investment periods. Fixed operation and maintenance costs are now weighted like capital expenditures, consistent with the objective function. (<!-- md:pr 1923 -->)
- Fix [`n.statistics.expanded_capacity`][pypsa.statistics.StatisticsAccessor.expanded_capacity] rejecting the `storage` argument that [`optimal_capacity`][pypsa.statistics.StatisticsAccessor.optimal_capacity] and [`installed_capacity`][pypsa.statistics.StatisticsAccessor.installed_capacity] accept; it now returns the expanded storage energy capacity. (<!-- md:pr 2060 -->)
- [`optimize_transmission_expansion_iteratively`][pypsa.optimization.OptimizationAccessor.optimize_transmission_expansion_iteratively] now raises a clear `ValueError` on stochastic networks instead of failing with a `KeyError` after all iterations have run.
- Fix [`n.add()`][pypsa.Network.add] to be about twice as fast for single components on mid-sized networks.
- [`n.lpf()`][pypsa.Network.lpf], [`n.pf()`][pypsa.Network.pf] and [`n.lpf_contingency()`][pypsa.Network.lpf_contingency] now raise a clear `ValueError` on stochastic networks instead of failing with `negative axis index: -1`. Power flow does not support stochastic networks yet. See [#1979](https://github.com/PyPSA/PyPSA/issues/1979).
- Speed up [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] on networks without lines and transformers, e.g. market models with only links. The network topology is no longer rebuilt with one sub-network per bus after every solve, which dominated the runtime of rolling horizon optimizations. The voltage angles `v_ang` remain zero and `n.sub_networks` stays empty. (<!-- md:pr 2110 -->)
- A tight `ramp_limit_down` no longer blocks start-ups in the relaxed unit commitment. (<!-- md:pr 2314 -->)
- Delays on sub-hourly snapshots no longer take the neighbouring source snapshot due to float rounding. (<!-- md:pr 2314 -->)

## [**v1.4.0**](https://github.com/PyPSA/PyPSA/releases/tag/v1.4.0) <small>9th October 2026</small> { id="v1.4.0" }

### Changes from bug fixes

!!! note "Fixes that change behavior"

    Breaking changes are reserved for major releases. Some bug fixes, however, change results or the optimization model structure. They are listed below and marked **Behavior change**.

- **Results change** where they were previously wrong:
    - Unit commitment with a rolling horizon, with `linearized_unit_commitment=True`, or with both `up_time_before` and `down_time_before` set. (<!-- md:pr 1973 -->)
    - Ramp limits at the first snapshot of non-committable units with `up_time_before=0` or next to committable units. (<!-- md:pr 1973 -->)
    - [`optimize_security_constrained(multi_investment_periods=True)`][pypsa.optimization.OptimizationAccessor.optimize_security_constrained]. (<!-- md:pr 1951 -->)
- **Optimization model structure changes**, relevant for custom constraints in `extra_functionality`:
    - The `{c}-com-status-min_up_time_must_stay_up` and `{c}-com-status-min_down_time_must_stay_up` constraints are removed. The `{c}-com-up-time` and `{c}-com-down-time` constraints cover their role and now have a row for the first snapshot. (<!-- md:pr 1973 -->)
    - Security constraint names of multi-period runs carry a period suffix, e.g. `...-period-2030`. (<!-- md:pr 1951 -->)
- **Errors instead of silently wrong results** for invalid inputs:
    - Stochastic networks with attributes that must be identical across scenarios but differ, e.g. `delay`, `p_nom_set` or the ports `bus0`, `bus1`, ... (<!-- md:pr 1951 -->)
    - Branch outages that are not active in any optimized period in security-constrained optimization. (<!-- md:pr 1951 -->)
    - Optimization expressions for components with missing variables or attributes. (<!-- md:pr 1969 -->)
- [`n.copy()`][pypsa.Network.copy] now copies `n.meta` instead of sharing it with the original. (<!-- md:pr 1968 -->)

### Features

- Select the cycle basis of the Kirchhoff voltage law constraints with the new `cycle_basis_method` argument of [`n.optimize`][pypsa.optimization.optimize.OptimizationAccessor.__call__]. The new default `"bfs-refined"` gives sparser constraints than the previous default `"paton"`, which remains available. (<!-- md:pr 1898 -->)
- Enforce voltage angle difference limits on [Line](./user-guide/components/lines.md) and [Transformer](./user-guide/components/transformers.md) components in optimization. A finite `v_ang_max` (degrees) caps the angle difference, incl. transformer phase shifts. `v_ang_min` is deprecated. Resolves part of [#1481](https://github.com/PyPSA/PyPSA/issues/1481). (<!-- md:pr 1910 -->)
- Add [`Lines.apply_seasonal_rating`][pypsa.components._types.lines.Lines.apply_seasonal_rating] to scale per-line summer / winter MVA ratings onto `n.lines_t.s_max_pu` by snapshot month, leaving `s_nom` unchanged. (<!-- md:pr 1694 -->)
- `start_up_cost` and `shut_down_cost` of committable [Generator](./user-guide/components/generators.md), [Link](./user-guide/components/links.md) and [Process](./user-guide/components/processes.md) components can now be time series. The linearized unit commitment applies its tightening constraints to each unit whose start-up and shut-down costs are equal in every snapshot. (<!-- md:pr 1909 -->)

### Enhancements

- Deprecation: [`n.get_switchable_as_dense()`][pypsa.Network.get_switchable_as_dense] warns if `inds` has unknown, duplicate or out-of-order names. PyPSA 2.0 will return columns in `inds` order, keep duplicates and raise a `KeyError` for unknown names. To keep the current result, pass `n.c.<component>.static.index.unique('name').intersection(inds)`. See [#1977](https://github.com/PyPSA/PyPSA/issues/1977). (<!-- md:pr 1982 -->)
- Performance: [`n.import_from_netcdf`][pypsa.Network.import_from_netcdf] and the non-linear power flow [`n.pf()`][pypsa.network.power_flow.NetworkPowerFlowMixin.pf] are faster. (<!-- md:pr 1998 -->)
- Stochastic networks now require identical values across scenarios for `p_nom_set`, `s_nom_set`, `e_nom_set`, the ports `bus0`, `bus1`, ... and the [Link](./user-guide/components/links.md) and [Process](./user-guide/components/processes.md) attributes `delay`, `cyclic_delay` and their per-port variants. Model building also raises a `ValueError` if `carrier` of Lines and Links (also in growth limits), `delay`, `cyclic_delay` or `active` in growth limits differ, e.g. with [`create_model(consistency_check=False)`][pypsa.optimization.OptimizationAccessor.create_model]. Previously one scenario's values were silently used, and a link with differing delays had its flow counted twice. Resolves [#1941](https://github.com/PyPSA/PyPSA/issues/1941). (<!-- md:pr 1951 -->)

### Bug Fixes

- [`n.consistency_check()`][pypsa.Network.consistency_check] now warns when a committable generator has `ramp_limit_start_up` or `ramp_limit_shut_down` below `p_min_pu`, which blocks start-up or shut-down. (<!-- md:pr 2053 -->)
- Fix inactive branches (`active=False`) remaining in the cycles of the Kirchhoff voltage law constraints. Resolves [#2004](https://github.com/PyPSA/PyPSA/issues/2004). (<!-- md:pr 2005 -->)
- Fix minimum up and down time constraints of committable components losing their first rows under linopy v1 semantics; legacy semantics are unaffected. (<!-- md:pr 1990 -->)
- Fix `n.objective_constant` being `0` for [multi-period](./user-guide/optimization/pathway-planning.md) optimizations; it again includes the period-weighted capital costs of existing extendable capacity. (<!-- md:pr 1967 -->)
- Fix copying networks with [`n.copy()`][pypsa.Network.copy], `copy.copy`, `copy.deepcopy` and pickling. Resolves [#1930](https://github.com/PyPSA/PyPSA/issues/1930) and [#1937](https://github.com/PyPSA/PyPSA/issues/1937). (<!-- md:pr 1968 -->)
    - Copies get their own sub-networks and no longer modify the original's.
    - Multi-period copies can be optimized. `n.copy()` with only `snapshots` or only `investment_periods` selects the matching counterpart instead of raising.
    - `n.copy(snapshots=...)` works with a non-default CRS. [`n.equals()`][pypsa.Network.equals] no longer compares derived sub-networks.
    - **Behavior change**: `n.copy()` copies `n.meta` instead of sharing it with the original.
- Fix carrier `max_growth` and `max_relative_growth` constraints counting an asset again in every period after it retires. Resolves [#1938](https://github.com/PyPSA/PyPSA/issues/1938). (<!-- md:pr 1958 -->)
- Fix the ramp limit at the first snapshot of non-committable [Generator](./user-guide/components/generators.md), [Link](./user-guide/components/links.md) and [Process](./user-guide/components/processes.md) components. It wrongly used `up_time_before` and the start-up terms of other committable units. Non-committable units now ramp from `p_init`, or are unconstrained if `p_init` is NaN. Resolves [#1943](https://github.com/PyPSA/PyPSA/issues/1943). (<!-- md:pr 1973 -->)
- Fix the state carried into rolling horizon windows for committable components, especially with `linearized_unit_commitment=True`. Start-ups and shut-downs at window seams were missed or counted twice. Resolves [#1905](https://github.com/PyPSA/PyPSA/issues/1905). (<!-- md:pr 1973 -->)
    - **Behavior change**: The `{c}-com-status-min_up_time_must_stay_up` and `{c}-com-status-min_down_time_must_stay_up` constraints are removed (`KeyError` if accessed). `{c}-com-up-time` and `{c}-com-down-time` replace them and gain a row for the first snapshot.
    - **Behavior change**: A positive `down_time_before` overrides `up_time_before` (default 1), so the unit starts off; this can change integer unit commitment results. `n.optimize(snapshots=...)` starting inside `n.snapshots` without a prior solve takes the prior state from both attributes instead of assuming the unit was off.
    - **Behavior change**: The linearized unit commitment tightening constraints also apply at the first snapshot. This changes its results only if `p_init` is set. Integer unit commitment results do not change.
- Fix optimization failing with a `KeyError` for quadratic marginal costs alongside inactive components. Resolves [#1956](https://github.com/PyPSA/PyPSA/issues/1956). (<!-- md:pr 1959 -->)
- Fix [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] raising an `UnboundLocalError` for `primary_energy` and `operational_limit` [GlobalConstraint](./user-guide/components/global-constraints.md) components with an `investment_period` on networks without investment periods. It now raises a `ValueError`. (<!-- md:pr 1961 -->)
- Fix [`n.cycle_matrix(apply_weights=True)`][pypsa.Network.cycle_matrix] returning `NaN` instead of `0` for branches with infinite reactance or resistance outside any cycle, which broke the Kirchhoff voltage law constraints under linopy v1. Resolves [#1944](https://github.com/PyPSA/PyPSA/issues/1944). (<!-- md:pr 1948 -->)
- Fix the replacements suggested by the deprecation warnings of `sub_network.stores_i()`, `sub_network.stores()` and `aggregate_across_components`. (<!-- md:pr 1922 -->)
- Fix [`n.optimize.optimize_transmission_expansion_iteratively()`][pypsa.optimization.OptimizationAccessor.optimize_transmission_expansion_iteratively] setting line reactances to zero in the first iteration on a fresh network. (<!-- md:pr 1910 -->)
- Fix infeasibility of fixed-capacity modular committable components, whose operating bounds used both nominal capacity and module size. (<!-- md:pr 1901 -->)
- **Behavior change**: Fix [`optimize_security_constrained(multi_investment_periods=True)`][pypsa.optimization.OptimizationAccessor.optimize_security_constrained] using the last period's outage distribution factors for all periods, which changes results. Security constraint names carry a period suffix, e.g. `...-period-2030`. Requested outages inactive in all optimized periods raise a `ValueError`; `pandas.MultiIndex` outages are checked to exist. Resolves [#1971](https://github.com/PyPSA/PyPSA/issues/1971). (<!-- md:pr 1951 -->)
- Optimization expressions no longer silently skip a component whose variable or attribute is missing, and raise the underlying `KeyError` or `AttributeError`. Components without a nominal capacity or operational costs are still skipped. (<!-- md:pr 1969 -->)
- Fix stochastic networks (see [`n.set_scenarios()`][pypsa.Network.set_scenarios]):
    - [`n.remove()`][pypsa.Network.remove] raised a `KeyError`. Components are now removed from all scenarios. (<!-- md:pr 1962 -->)
    - [`n.optimize(transmission_losses=True)`][pypsa.optimization.OptimizationAccessor.__call__] failed when assigning line losses in post-processing. (<!-- md:pr 1892 -->)
    - Model builders treated the `(scenario, name)` index as a plain name index (<!-- md:pr 1951 -->):
        - Unit commitment failed, including the linearized one. Minimum up/down times can now differ between scenarios; `{c}-com-up-time` and `{c}-com-down-time` span all committable components, masked where no minimum applies. Resolves [#1913](https://github.com/PyPSA/PyPSA/issues/1913).
        - Cycles with [Transformer](./user-guide/components/transformers.md) components, `p_nom_set`/`s_nom_set`/`e_nom_set` and [`optimize_security_constrained()`][pypsa.optimization.OptimizationAccessor.optimize_security_constrained] failed. Branch outages are now given by name and applied in all scenarios. Resolves [#1942](https://github.com/PyPSA/PyPSA/issues/1942).
        - `transmission_volume_expansion_limit`, `transmission_expansion_cost_limit` and `primary_energy` global constraints with an `investment_period` were silently dropped with multi-period investment. `transmission_expansion_cost_limit` was also dropped in single-period networks and now respects scenario-specific attributes. Resolves [#1939](https://github.com/PyPSA/PyPSA/issues/1939).
        - `e_sum_min` and `e_sum_max` constraints were duplicated for each scenario.
        - `v_ang_max` of Lines and Transformers was silently ignored.
    - [`n.get_switchable_as_dense()`][pypsa.Network.get_switchable_as_dense] and [`n.get_switchable_as_iter()`][pypsa.Network.get_switchable_as_iter] with `inds` failed or returned no data, so e.g. [`n.statistics.opex()`][pypsa.statistics.StatisticsAccessor.opex] missed committable components. (<!-- md:pr 1951 -->)
    - Optimization expressions (`n.optimize.expressions`, see [`StatisticExpressionsAccessor`][pypsa.optimization.expressions.StatisticExpressionsAccessor]) silently returned `0` or failed. They now carry a `scenario` dimension; grouping and filtering require identical static data across scenarios. Resolves [#1952](https://github.com/PyPSA/PyPSA/issues/1952). (<!-- md:pr 1969 -->)
    - Warnings on cyclic [StorageUnit](./user-guide/components/storage-units.md) and [Store](./user-guide/components/stores.md) components overruling their initial storage level raised an `IndexError`. Resolves [#1953](https://github.com/PyPSA/PyPSA/issues/1953). (<!-- md:pr 1969 -->)
    - [`n.optimize.fix_optimal_capacities()`][pypsa.optimization.OptimizationAccessor.fix_optimal_capacities] failed. (<!-- md:pr 1969 -->)
    - Statistics methods (see [`n.statistics`][pypsa.Network.statistics]) raised a `TypeError` with `groupby=False`. (<!-- md:pr 1969 -->)

## [**v1.3.0**](https://github.com/PyPSA/PyPSA/releases/tag/v1.3.0) <small>19th August 2026</small> { id="v1.3.0" }

### Features

- Add support for piecewise linear `marginal_cost` and `capital_cost` curves on [Generator](./user-guide/components/generators.md), [StorageUnit](./user-guide/components/storage-units.md), [Store](./user-guide/components/stores.md), [Link](./user-guide/components/links.md) and [Process](./user-guide/components/processes.md) components, as well as piecewise linear `efficiency`/`rate` curves on `Link` and `Process` components. Breakpoints can be passed directly to [`n.add`][pypsa.Network.add], e.g. `n.add("Generator", "gen", p_nom=100, marginal_cost={0.0: 0.0, 0.5: 60.0, 1.0: 70.0})`. Convex curves are formulated with linear tangent constraints and non-convex curves automatically fall back to an SOS2 formulation. See the [:material-book-open-variant: user guide](./user-guide/optimization/piecewise.md) and [:material-notebook-multiple: example](./examples/piecewise-constraints.ipynb). (<!-- md:pr 1603 -->)

- Add maintenance scheduling optimization for [Generator](./user-guide/components/generators.md), [Link](./user-guide/components/links.md) and [Process](./user-guide/components/processes.md) components via the new attributes `maintainable`, `maintenance_duration` (elapsed time honoring snapshot weightings), `maintenance_events` and `maintenance_pu`. The timing of maintenance windows is co-optimized with dispatch, unit commitment and capacity expansion using binary maintenance start variables. See the [:material-book-open-variant: user guide](./user-guide/optimization/maintenance-scheduling.md) and [:material-notebook-multiple: example](./examples/maintenance-scheduling.ipynb). (<!-- md:pr 1576 -->)

- Phase-shifting transformers (PSTs) are now supported in linear optimal power flow. Setting `phase_shift_min < phase_shift_max` on a [Transformer](./user-guide/components/transformers.md) turns its `phase_shift` into a per-snapshot decision variable bounded by those two attributes (degrees). The optimiser re-taps the PST each snapshot to redistribute flow around cycles, modelling TSO operational tap control. The optimised per-snapshot angle is written to the new dynamic output `n.transformers_t["phase_shift_opt"]`. (<!-- md:pr 1661 -->)

### Enhancements

- Prepare the optimization module for linopy's upcoming v1 semantics, keeping results unchanged and released linopy `0.9.x` supported (<!-- md:pr 1829 -->):
    - Align expression operands explicitly for the v1 arithmetic convention (strict coordinate alignment and NaN handling).
    - Represent the multi-period `snapshot` dimension of `n.model` as a flat dimension with `period`/`timestep` auxiliary coordinates instead of a `pandas.MultiIndex`. The v1 semantics are not active by default, so existing custom constraints keep working unchanged, and [`pypsa.options.optimization.model_snapshot_index`][pypsa.options] selects the representation explicitly. See [custom constraints](./user-guide/optimization/custom-constraints.md#handling-snapshots-in-multi-investment-optimizations) for details. Detailed migration guides will follow with the official release of linopy v1.
- Speed up netCDF I/O for networks with many components. [`export_to_netcdf()`][pypsa.Network.export_to_netcdf] avoids a costly `stack()` when writing dynamic data, and import avoids per-column boxing when coercing string dtypes. The on-disk format and round-trip behaviour are unchanged. (<!-- md:pr 1771 -->)
- Speed up [`create_model()`][pypsa.optimization.OptimizationAccessor.create_model] for large networks by computing the bus membership filter in `define_nodal_balance_constraints` with a pandas hash join instead of `xarray.isin` over object-dtype arrays. (<!-- md:pr 1770 -->)
- PyPSA now requires `pandas>=3.0` and `pyarrow`. pandas 3 infers the `str` dtype for string data, backed by Arrow when `pyarrow` is installed. PyPSA still converts it back to numpy `object` on import, but will keep it in version 2.0. Opt in early with `pypsa.options.api.legacy_string_dtype` (see <!-- md:guide options.md -->). (<!-- md:pr 1858 -->)

### Bug Fixes

- Fix pickling of networks that contain [sub-networks](./user-guide/components/sub-networks.md), which previously failed with `cannot pickle 'weakref.ReferenceType' object`. (<!-- md:pr 1889 -->)
- Fix [`n.optimize(linearized_unit_commitment=True)`][pypsa.optimization.OptimizationAccessor.__call__] excluding the integer optimum for components that are both committable and extendable. The relaxation tightening constraints are no longer applied to extendable committables, where `p_nom` is an optimization variable. (<!-- md:pr 1887 -->)
- Fix [`system_cost`][pypsa.statistics.StatisticsAccessor.system_cost] omitting fixed operation and maintenance costs (`fom_cost`), which are part of the optimization objective. It now returns the sum of `capex`, `fom` and `opex`, consistent with the objective function. (<!-- md:pr 1877 -->)
- Fix [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] failing for stochastic networks (see [`n.set_scenarios()`][pypsa.Network.set_scenarios]) containing components with ramp limits. (<!-- md:pr 1873 -->)
- Fix [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] failing with a `KeyError` when a network contains inactive components alongside committable, modular or ramp-limited ones. (<!-- md:pr 1870 -->)
- [`c.active_assets`][pypsa.Components.active_assets] and [`c.inactive_assets`][pypsa.Components.inactive_assets] are now guaranteed to be mutually exclusive, also for stochastic networks. (<!-- md:pr 1870 -->)
- Fix [`installed_capex`][pypsa.statistics.StatisticsAccessor.installed_capex] ignoring its `cost_attribute` argument and always using `capital_cost`. (<!-- md:pr 1876 -->)
- Fix investment costs being silently dropped for networks specifying costs via `overnight_cost`, where the raw `capital_cost` column was read instead of the annuitized cost. Affected the [`capex`][pypsa.optimization.expressions.StatisticExpressionsAccessor.capex] expression, the `transmission_expansion_cost_limit` global constraint, and the objective correction in [`optimize_transmission_expansion_iteratively()`][pypsa.optimization.OptimizationAccessor.optimize_transmission_expansion_iteratively]. (<!-- md:pr 1876 -->)
- The fixed `phase_shift` on [Transformer](./user-guide/components/transformers.md) components is now included in the cycle-based Kirchhoff Voltage Law constraint in `n.optimize()`. Previously the phase shift was not considered in LOPF (only `n.lpf()` and `n.pf()` respected it), causing optimisation results to diverge from subsequent non-linear power-flow verification. (<!-- md:pr 1661 -->)
- Fixed spurious infeasibility in [`optimize_with_rolling_horizon()`][pypsa.optimization.OptimizationAccessor.optimize_with_rolling_horizon] when a network mixed committable and non-committable generators with ramp limits. At a window seam, non-committable components (which carry no commitment status) were assigned `status=0`, corrupting their start-up/shut-down ramp terms. (<!-- md:pr 1766 -->)
- Fix [`supply`][pypsa.optimization.expressions.StatisticExpressionsAccessor.supply] and [`withdrawal`][pypsa.optimization.expressions.StatisticExpressionsAccessor.withdrawal] expressions dropping the charging contribution of [StorageUnit](./user-guide/components/storage-units.md) components. The supply/withdrawal split now considers the effective coefficients of the operational variable, so the `p_store` term is correctly reported as a withdrawal. (<!-- md:pr 1761 -->)
- The `bus_carrier`, `carrier` and `groupby` arguments of the [statistics](./user-guide/statistics.md) methods now accept any list-like value, not just lists. (<!-- md:pr 1869 -->)
- Fix [`n.graph()`][pypsa.Network.graph] building edges in a non-deterministic order, which could make results that depend on the network's cycles differ between runs. In particular, security-constrained optimization (SCLOPF) now returns consistent results. (<!-- md:pr 1764 -->)

- Fix a large memory spike when reading netCDF networks that store [Shape](./user-guide/components/shapes.md) geometries by reading variable-length string variables as object arrays via the `netCDF4` backend. (<!-- md:pr 1830 -->)

- Fix a `tech_capacity_expansion_limit` global constraint being ignored when no `investment_period` was given. The limit was silently skipped and `n.optimize()` could return capacities above it without warning. (<!-- md:pr 1886 -->)


## [**v1.2.4**](https://github.com/PyPSA/PyPSA/releases/tag/v1.2.4) <small>27th June 2026</small> { id="v1.2.4" }

### Bug Fixes

- Fix `optimize()` and [`export_to_netcdf()`][pypsa.Network.export_to_netcdf] failing under pandas `>= 3.0` / `future.infer_string`. String labels are now converted back to `object` on both import and export. (<!-- md:pr 1687 -->)

- Fixed the `suffix` argument of [`n.add`][pypsa.Network.add] and [`n.remove`][pypsa.Network.remove]. Passing a list to both `name` and `suffix` now raises an error instead of silently pairing them. (<!-- md:pr 1682 -->)

- Fixed a collection of issues in the [`n.statistics.*.plot`/`.iplot`][pypsa.statistics.StatisticsAccessor] accessors (<!-- md:pr 1721 -->):
    - `color=None` now disables color grouping instead of falling back to `"carrier"`.
    - Passing an unsupported filter (e.g. `carrier` to `prices`) now raises a clear error instead of being silently dropped.
    - Distribution plots (`box`/`violin`/`histogram`) default to the full time series so they show real distributions.
    - `box`/`violin` figure height scales with the number of categorical rows (capped at 30 inches).
    - Static `line`/`scatter` plots honor carrier colors via the palette.
    - Requested but empty facets stay visible instead of being silently dropped.
    - `sharex=False`/`sharey=False` keeps tick labels on all faceted subplots.
    - Interactive plots with a categorical y-axis label every bar and scale the figure height with the number of rows (capped at 2000 pixels), instead of thinning tick labels.
    - Static faceted plots now accept `col_wrap` to wrap facets across rows.
    - Multi-period statistics (e.g. `optimal_capacity`) name their per-period columns `period`, so line/area plots no longer fail with `KeyError: 'period'`.
    - A dimension mapped to `x`/`y`/`color` (e.g. `x="period"`) is no longer also used as an automatic facet.
    - Filtering by `carrier`/`bus_carrier` on a [`NetworkCollection`][pypsa.NetworkCollection] (or stochastic network) with `nice_names=True` no longer raises `NotImplementedError`.
    - Non-bar plots of a collection (or stochastic network) of multi-period networks now facet by both the collection/scenario dimension and the period, instead of dropping the period (which made area plots fail with `cannot reshape` and line plots overlap periods).
    - [`n.statistics.prices`][pypsa.statistics.StatisticsAccessor.prices] accepts any static bus attribute (e.g. `country`) in `groupby`, and its plot accessors support these as dimensions (e.g. `prices.plot.box(facet_row="country")`) instead of failing with a `KeyError`.
    - Interactive plots render LaTeX carrier names and categorical axes correctly with `pandas>=3` (string-dtype columns).
- Passing `groupby_time=False` to [`n.statistics.system_cost`][pypsa.statistics.StatisticsAccessor.system_cost] is deprecated and will raise in v2.0; it has no per-snapshot resolution as it includes static capital expenditure. Use `opex(groupby_time=False)` for the time-resolved operational cost. (<!-- md:pr 1721 -->)

- Fix ramp limit constraints spuriously linking across investment period boundaries in multi-investment optimization. Ramp constraints now reset at the first snapshot of each period instead of only at the global first snapshot, which could render feasible pathway models infeasible. (<!-- md:pr 1746 -->)

- Fix temporal clustering producing `*_min_pu > *_max_pu` for some snapshots. Aggregated lower bounds are now clipped to their paired upper bound, both for the floating-point drift in [`segment()`][pypsa.clustering.temporal.TemporalClusteringMixin.segment] and the `e_min_pu`/`e_max_pu` crossover from min/max aggregation rules. (<!-- md:pr 1752 -->)

- Fix `KeyError` in [`n.pf()`][pypsa.network.power_flow.NetworkPowerFlowMixin.pf] and [`n.lpf()`][pypsa.network.power_flow.NetworkPowerFlowMixin.lpf] when a network contains multiple sub-networks and one of them has no transformers (or otherwise lacks a passive branch component present in another sub-network). (<!-- md:pr 1754 -->)

- Fix the sign of the shunt susceptance when importing from pandapower. A shunt with `q_mvar > 0` (inductive) was previously imported with the wrong sign, causing the power flow to diverge from pandapower. (<!-- md:pr 1758 -->)

- A warning is now logged when manually set impedance parameters (`r`, `x`, `g`, `b`, `s_nom`) on transformers or lines with a standard `type` are overridden by the type during [`n.calculate_dependent_values()`][pypsa.network.power_flow.NetworkPowerFlowMixin.calculate_dependent_values], instead of silently discarding them. (<!-- md:pr 1759 -->)

- Fix the `snapshot` index name being dropped from dynamic data when reassigning [`n.snapshots`][pypsa.Network.snapshots]. (<!-- md:pr 1745 -->)


## [**v1.2.3**](https://github.com/PyPSA/PyPSA/releases/tag/v1.2.3) <small>12th June 2026</small> { id="v1.2.3" }

### Features

- Added compatibility with the stricter dimension alignment handling in the upcoming linopy `>=0.8`. (<!-- md:pr 1708 -->)

### Bug Fixes

- Fix [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] silently ignoring a static `p_set` attribute. (<!-- md:pr 1703 -->)

- Fix optimization results being silently zeroed for components which are not yet present in the existing dynamic result data. Regression introduced in `v1.2.0`. (<!-- md:pr 1726 -->)

- Avoid redundant traces and legends in interactive statistics bar plots when the color dimension duplicates an axis. (<!-- md:pr 1710 -->)


## [**v1.2.2**](https://github.com/PyPSA/PyPSA/releases/tag/v1.2.2) <small>25th May 2026</small> { id="v1.2.2" }

### Bug Fixes

- Fix the sign of [Loads](./user-guide/components/loads.md) not being taken into account in the nodal balance constraint when calling [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__]. (<!-- md:pr 1685 -->)

- Fix operational constraints for non-extendable components producing `NaN` bounds when `p_nom` is infinite and `p_min_pu`/`p_max_pu` is zero. The bound now falls back to zero in this case. Relevant for linopy versions `>=0.7` where `NaN` bounds are not dropped explicitly. (<!-- md:pr 1683 -->)

- Lift `xarray<2026.4` upper bound and bump `linopy>=0.7.0` floor. (<!-- md:pr 1686 -->)


### Documentation

- Added an [example notebook](./examples/cfd-ppa-settlement.ipynb) on settling support
  schemes (two-sided CfDs, one-sided feed-in premiums, cap-and-floor, and virtual /
  baseload PPAs) as a post-processing step on a solved network. (<!-- md:pr 1727 -->)


## [**v1.2.1**](https://github.com/PyPSA/PyPSA/releases/tag/v1.2.1) <small>19th May 2026</small> { id="v1.2.1" }

### Documentation

- Updated our contribution guidelines outline what we expect from AI-based contributions. See [AI-based Contributions](https://docs.pypsa.org/latest/contributing/contributing/#ai-based-contributions) in our documentation for more details. (<!-- md:pr 1672 -->)

### Bug Fixes

- Fix ramp limit constraints leaking another [Generator](./user-guide/components/generators.md)'s `p_nom` variable into the constraint when a component held both fixed and extendable generators. (<!-- md:pr 1677 -->)

- Fix [`n.statistics.transmission()`][pypsa.statistics.StatisticsAccessor.transmission] returning zero flows when `bus_carrier` is set. (<!-- md:pr 1662 -->)

- Fix [`n.add(..., overwrite=True)`][pypsa.Network.add] leaving stale dynamic attributes from the previously existing component, which silently shadowed the new static values at solve time. `overwrite=True` now behaves consistently with [`n.remove(...)`][pypsa.Network.remove] followed by `n.add(...)`. (<!-- md:pr 1666 -->)


## [**v1.2.0**](https://github.com/PyPSA/PyPSA/releases/tag/v1.2.0) <small>21st April 2026</small> { id="v1.2.0" }

### Features

- New [Process](./user-guide/components/processes.md) components mirroring the behavior of multi-port [Link](./user-guide/components/links.md) components with explicit rates (efficiency equivalent to the Link) at each bus, including `bus0`. The component allows to flexibly change the reference unit used for associated costs by adjusting the rates. (<!-- md:pr 1333 -->)

- Add weighted-time delays for [Link](./user-guide/components/links.md) outputs via new attributes `delay` and `cyclic_delay` (auto-expanded as `delay2`, `delay3`, ... and `cyclic_delay2`, `cyclic_delay3`, ... for additional ports). Delay is interpreted in units of `snapshot_weightings.generators`, with cyclic or non-cyclic boundary behavior. For [Process](./user-guide/components/processes.md) components the corresponding attributes have explicit numbering (`delay0`, `delay1`, `delay2`, ... and `cyclic_delay0`, `cyclic_delay1`). See [:material-notebook-multiple: example](./examples/transport-delay.ipynb). (<!-- md:pr 1569 -->)

- Add configurable numerical tolerance for consistency checks via the new [`params.consistency.numerical_tolerance`](./user-guide/options.md) option (default `1e-9`). This prevents false warnings from floating-point noise when comparing attributes like `p_min_pu` vs `p_max_pu`, `p_nom_min` vs `p_nom_max`, and `e_sum_min` vs `e_sum_max`. (<!-- md:pr 1609 -->)

- New parameter `meshed_thresholds` in [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] for controlling groups of buses in nodal-balance constraints. Use this to save memory in the optimization definition for large networks with many interconnected buses. (<!-- md:pr 1591 -->)

- `p_set` on [Store](./user-guide/components/stores.md) components is now supported in lopf optimisation. (<!-- md:pr 1623 -->)

### Documentation

- New example modeling oligopolistic behavior in energy markets using Cournot-Nash equilibrium with the fictitious objective approach. See [:material-notebook-multiple: example](./examples/imperfect-competition.ipynb).

- Add an example of how to apply operational limits on assets over user-defined periods of time. See [:material-notebook-multiple: example](./examples/periodic-operational-limits.ipynb).

### Bug Fixes

- Add a `groupby` argument to statistics map plotting, allowing custom bus grouping (defaults to `['bus', 'carrier']`). (<!-- md:pr 1592 -->)

- Fix `capex`, `installed_capex`, and `opex` statistics to apply `investment_period_weightings["objective"]` for multi-investment-period networks, consistent with the optimization objective weighting. (<!-- md:pr 1646 -->)

- Fix `get_operation` to correctly return the reference operational variable (`p`) for [Link](./user-guide/components/links.md) and [Process](./user-guide/components/processes.md) components instead of `p0`. (<!-- md:pr 1614 -->)

- Fix `market_value` to correctly handle multi-port components ([Links](./user-guide/components/links.md), [Processes](./user-guide/components/processes.md)) by always normalizing revenue with the reference operational variable while allowing `bus_carrier` to filter the revenue contribution in the numerator. (<!-- md:pr 1614 -->)

- Fix `ruff check` errors in documentation hooks. (<!-- md:pr 1612 -->)

- Fix `NetworkCollection` statistic functions failing or returning wrong results when networks have different snapshots or snapshot weightings. (<!-- md:pr 1636 -->)

- Fix `NetworkCollection` statistics failing when using `groupby="name"`. (<!-- md:pr 1653 -->)

- Fix call to `DataFrame/Series.groupby()` in pandas 3.0, dropping the `axis` argument (<!-- md:pr 1596 -->)

- Fix ordering of additional port columns (`bus2`, `bus3`, `efficiency2`, etc.) in multi-port component defaults — they now appear right after their base attribute instead of at the end.

- Fixed typo "terminantion_condition" -> "termination_condition" in dictionary returned by `optimize_and_run_non_linear_powerflow` (<!-- md:pr 1333 -->)

- Fixed output of `n.controllable_branches()` to include controllable branches instead of passive branches. (<!-- md:pr 1578 -->)

- Fix `expand_series` losing index name on the resulting DataFrame with pandas >= 3.0, which caused xarray alignment errors in multi-investment period optimization. (<!-- md:pr 1581 -->)

- Fix transmission flows not being displayed on energy balance map plots when `bus_carrier` is specified. The map plot now explicitly requests `at_port=0`, avoiding cancellation from summing both ports. (<!-- md:pr 1592 -->)

- Fix `apply_cmap` failing for `pandas.StringDtype` when using pandas 3.0 (<!-- md:pr 1613 -->)

- Fix identification of port number when checking for missing buses as part of consistency checks (<!-- md:pr 1619 -->)

- Fix `optimize_security_constrained` not supporting MultiIndex `branch_outages` (<!-- md:pr 1637 -->)

- Fix compatibility with pandas 3 (<!-- md:pr 1617 -->)

- Fix spurious `model`/`objective`/`objective_constant` warnings emitted during network export, and clarify the `n.model` warning to distinguish "not optimized yet" from "loaded from file". (<!-- md:pr 1659 -->)

## [**v1.1.2**](https://github.com/PyPSA/PyPSA/releases/tag/v1.1.2) <small>23rd February 2026</small> { id="v1.1.2" }

### Bug Fixes

- Fix inconsistent `at_port` handling in statistics functions. The parameter now accepts integer port numbers and `"all"` with proper port resolution via component methods. Passing `True`/`False` is deprecated. (<!-- md:pr 1386 -->)

- Fix `log_to_console` option breaking solvers that don't support it (e.g. CPLEX). The option is now only passed to the solver when explicitly set. (<!-- md:pr 1574 -->)

- Fix release pipeline branch detection picking the wrong branch when multiple branches contain the tagged commit. (<!-- md:pr 1577 -->)

## ~~v1.1.1~~ <small>23rd February 2026</small> { id="v1.1.1" }

Yanked due to incorrect release from CI pipeline. Use v1.1.2 instead.

## [**v1.1.0**](https://github.com/PyPSA/PyPSA/releases/tag/v1.1.0) <small>17th February 2026</small> { id="v1.1.0" }

### Features

- Enhanced statistics plotting for stochastic networks and network collections (<!-- md:pr 1401 -->):
    - Interactive bar plots ([`iplot.bar`][pypsa.plot.StatisticPlotter.bar]) aggregate scenarios with standard deviation error bars
    - Improved multi-level index handling with automatic grouping/faceting

- Add secant-based transmission loss approximation (see <!-- md:guide optimization/power-flow.md -->). Use `transmission_losses=True` or pass a dict with mode and options, e.g. `transmission_losses={"mode": "secants", "atol": 1, "rtol": 0.1}`. Current tangent-based transmission loss approximation will stay as is, but needs to be chosen explicitly from version 2.0 (e.g. pass `transmission_losses={"mode": "tangents", "segments": 3}` instead of `transmission_losses=3`).

- Add temporal clustering functionality via `n.cluster.temporal.*` accessor. (<!-- md:pr 1508 -->)

    - `resample(offset)` - Aggregate snapshots at regular intervals (e.g., "3h", "24h")
    - `downsample(stride)` - Select every Nth snapshot as representative
    - `segment(num_segments)` - TSAM agglomerative clustering for variable-duration segments
    - `from_snapshot_map(snapshot_map)` - Apply pre-computed temporal aggregation

- New network sanitization and data integrity features (<!-- md:pr 1401 -->):
    - [`n.sanitize()`][pypsa.Network.sanitize]: Run the following methods to fix consistency issues.
        - [`n.components.buses.add_missing_buses()`][pypsa.components.Buses.add_missing_buses]: Add buses referenced by components but not yet defined.
        - [`n.components.carriers.add_missing_carriers()`][pypsa.components.Carriers.add_missing_carriers]: Add carriers used by components but not yet defined.
        - [`n.components.carriers.assign_colors()`][pypsa.components.Carriers.assign_colors]: Assign colors to carriers using matplotlib palettes.
        - [`c.unique_carriers`][pypsa.Components.unique_carriers]: Get all unique carrier values for a component.

- Add environment variable support for options via `PYPSA_*` prefix (e.g., `PYPSA_PARAMS__OPTIMIZE__SOLVER_NAME=gurobi`). (<!-- md:pr 1513 -->)

- Add `n.nyears` property to get total modeled years based on snapshot weightings. (<!-- md:pr 1508 -->)

- Add support for `p_set` time series in `StorageUnit` optimization. When specified, `p_set` now constrains the net power output (`p_dispatch - p_store`) to the given values, consistent with how `p_set` works for other components. (<!-- md:pr 1549 -->)

- In version 2.0, capital costs of existing capacity on extendable assets will no longer be included in the objective by default (`n.objective_constant` will be set to zero), which improves LP numerical conditioning. A new `include_objective_constant` parameter was added to [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] and [`n.optimize.create_model()`][pypsa.optimization.OptimizationAccessor.create_model] to allow controlling this behavior and opt-in to the new default. It can also be configured via `pypsa.options.params.optimize.include_objective_constant` (see <!-- md:guide options.md -->). (<!-- md:pr 1509 -->)

- Add `p_init` attribute to generators and links. This specifies the initial active power for ramp limit constraints at the first snapshot, enabling ramp constraints to be applied from the very start of an optimization horizon. (<!-- md:pr 1553 -->)

- Allow filtering by carrier nice names in statistics methods. When `nice_names=True`, the `bus_carrier` and `carrier` parameters now accept nice names in addition to carrier names. (<!-- md:pr 1565 -->)

- Add support for pandas 3.0, while maintaining compatibility with pandas 2.x. (<!-- md:pr 1556 -->)

- Components can now be both committable and extendable simultaneously. This enables unit commitment with capacity expansion optimization using a big-M formulation that maintains the linear programming structure.

- Components can now be committable and extendable together with modular capacity expansion. This enables unit commitment on single capacity modules within on asset. The formulation is compatible with start-up and shut-down costs, ramp-up and shut-down limit. The feature is not still compatible with min-up and min-down time, up and down time before.


### Bug Fixes

- **Breaking**: Fix `ramp_limit_start_up` and `ramp_limit_shut_down` being ignored in the very first snapshot in binary unit commitment. The constraints are now properly applied when these attributes are explicitly set. (<!-- md:pr 1553 -->)
    - Changed default values of these attributes from `1` to `NaN` to align with `ramp_limit_up` and `ramp_limit_down` defaults and avoiding redundant constraints in the model instance. This allows distinguishing between "no limit" (NaN) and "full ramp allowed" (1). Code that relied on the implicit default of 1 may need updating.
    - Ramp limit constraint names simplified from `{c}-fix-p-ramp_limit_*`, `{c}-ext-p-ramp_limit_*`, `{c}-com-p-ramp_limit_*` to unified `{c}-p-ramp_limit_*` (where `{c}` is `Generator` or `Link`).
- Fix ramp limit constraints failing with mismatched index for multi-investment-period models with extendable or committable components. (<!-- md:pr 1537 -->)
- Fix statistics methods raising an error when called with `groupby_time=True`. (<!-- md:pr 1538 -->)
- Fix spatial clustering filling empty time series with defaults for `aggregate_one_ports`. (<!-- md:pr 1528 -->)
- Fix link-port attribute expansion (`bus2`, `bus3`, `efficiency2`, ...) mutating shared Link defaults across networks. Additional Link ports are now updated only locally per network instance.

### Documentation

- New example notebooks:
    - Demonstrating negative electricity prices in linearized unit commitment problem. See [:material-notebook-multiple: example](./examples/unit-commitment.ipynb). (<!-- md:pr 1434 -->)
    - Combining PyPSA with Global Sensitivity Analysis (GSA) methods. See [:material-notebook-multiple: example](./examples/gsa.ipynb). (<!-- md:pr 1318 -->)

- Add internal constraint and global constraint functions to the API reference (see <!-- md:api networks/constraints.md -->). (<!-- md:pr 1495 -->)


## [**v1.0.7**](https://github.com/PyPSA/PyPSA/releases/tag/v1.0.7) <small>13th January 2026</small> { id="v1.0.7" }

### Enhancements

- Add support for Python 3.14. Note that not all optional dependencies and solvers
  are available for Python 3.14 yet. (<!-- md:pr 1511 -->)
- Add support for splitting `capital_cost` into overnight investment cost and fixed O&M (see <!-- md:guide optimization/objective.md -->). New component attributes `overnight_cost`, `discount_rate`, and `fom_cost` allow specifying overnight costs that are automatically annuitized during optimization. When `overnight_cost` is provided, PyPSA calculates the annuity using `discount_rate` and `lifetime` (supports 0% rate for simple depreciation). When `overnight_cost` is not set (default NaN), `capital_cost` is used. New [`pypsa.costs`][pypsa.costs] module with [`annuity()`][pypsa.costs.annuity] and [`periodized_cost()`][pypsa.costs.periodized_cost] functions. New statistics methods [`n.statistics.overnight_cost()`][pypsa.statistics.StatisticsAccessor.overnight_cost] and [`n.statistics.fom()`][pypsa.statistics.StatisticsAccessor.fom] for reporting. (<!-- md:pr 1507 -->)
- Speed up creating the model by avoiding some redundant checks. (<!-- md:pr 1515 -->)


### Bug Fixes

- Fix `pypsa.common.annuity` function to correctly handle discount rate of 0. (<!-- md:pr 1512 -->)
- Fix NetCDF export corrupting dynamic attributes when DataFrames are directly assigned without proper column names. (<!-- md:pr 1522 -->)

## [**v1.0.6**](https://github.com/PyPSA/PyPSA/releases/tag/v1.0.6) <small>22nd December 2025</small> { id="v1.0.6" }

### Enhancements

- Add [`n.stats`][pypsa.Network.stats] as a shorthand alias for the [`n.statistics`][pypsa.Network.statistics] accessor. Users can now use `n.stats` interchangeably with `n.statistics`. (<!-- md:pr 1448 -->)
- Enable modular expansion option in stochastic optimization problems. (<!-- md:pr 1500 -->)

### Bug Fixes

- Fix issue when assigning duals back to stochastic networks with global constraints. (<!-- md:pr 1498 -->)
- Fix incorrect application of ramp limit constraints to fixed components without defined ramp limits. (<!-- md:pr 1494 -->)
- Fix rolling horizon optimization with linearized unit commitment and ramp limits. (<!-- md:pr 1489 -->)
- Fix `apply_transformer_types` failing in stochastic optimization due to types broadcasting. (<!-- md:pr 1499 -->)

## [**v1.0.5**](https://github.com/PyPSA/PyPSA/releases/tag/v1.0.5) <small>4th December 2025</small> { id="v1.0.5" }

### Bug Fixes

- Fix curtailment, capacity, and capex expressions returning zero for non-extendable generators. (<!-- md:pr 1451 -->)
- Fix using inactive generators in global carrier constraint. (<!-- md:pr 1450 -->)
- Fix CVaR optimization to handle networks with zero operational costs. (<!-- md:pr 1457 -->)
- Fix xarray broadcasting for rolling-horizon with linearized unit commitment optimization. (<!-- md:pr 1464 -->)

## [**v1.0.4**](https://github.com/PyPSA/PyPSA/releases/tag/v1.0.4) <small>21st November 2025</small> { id="v1.0.4" }

### Bug Fixes

- Fix busmap clustering to correctly remap all bus ports in multi-port links. (<!-- md:pr 1441 -->)
- Fix handling of inactive `StorageUnit` or `Store` components (<!-- md:pr 1442 -->)
- Fix snapshot selection in operational limit global constraint with investment period. (<!-- md:pr 1437 -->)

## [**v1.0.3**](https://github.com/PyPSA/PyPSA/releases/tag/v1.0.3) <small>6th November 2025</small> { id="v1.0.3" }

- Fix ramp_limit_up/down constraints: correctly detect components with ramp limits, handle rolling-horizon windows by using previous-window dispatch, and add unit tests for Link ramp limits and ramping constraints in rolling horizon mode. (<!-- md:pr 1428 -->)

## [**v1.0.2**](https://github.com/PyPSA/PyPSA/releases/tag/v1.0.2) <small>24th October 2025</small> { id="v1.0.2" }

### Bug Fixes

- Fix infinite recursion error when pickling networks. (<!-- md:pr 1421 -->)

## [**v1.0.1**](https://github.com/PyPSA/PyPSA/releases/tag/v1.0.1) <small>20th October 2025</small> { id="v1.0.1" }

### Bug Fixes

- Fix [`n.set_snapshots`][pypsa.Network.set_snapshots] to synchronize investment period weightings when snapshots with new periods are set. (<!-- md:pr 1414 -->)

- Fix scenario extraction methods ([pypsa.Network.get_scenario][] and [`n['scenario']`][pypsa.Network.__getitem__]) to properly handle empty components (<!-- md:pr 1402 -->)

- Fix bus validation when adding global constraints via [pypsa.Network.add][], eliminating false warnings for GlobalConstraints. (<!-- md:pr 1413 -->)

- Fix dimension name consistency when adding investment period weightings. (<!-- md:pr 1416 -->)

## [**v1.0.0**](https://github.com/PyPSA/PyPSA/releases/tag/v1.0.0) <small>14th October 2025</small> 🎉 { id="v1.0.0" }

### **PyPSA 1.0** is here!

Check out [What's new in PyPSA v1.0](v1-guide.md).

### Features

- New optimization mode: **Stochastic optimization problems** (<!-- md:pr 1154 -->)

    - Two-stage stochastic optimization: stage 1 investment "here-and-now"; stage 2
      operations "wait-and-see". Uncertainty via user-defined scenarios. Supports
      uncertain model parameters in both static and time-series format.

    - New API: [`n.set_scenarios({name: weight, ...})`][pypsa.Network.set_scenarios] to
      enable scenarios and probabilities (defaults to uniform if weights are not given).
      Component tables and time series gain a new `scenario` level (MultiIndex) for
      scenario-specific data. Inspect via methods [`n.has_scenarios`][pypsa.Network.has_scenarios],
      [`n.scenarios`][pypsa.Network.scenarios] and
      [`n.scenario_weightings`][pypsa.Network.scenario_weightings].

- New feature for stochastic optimization: **CVaR-based risk-averse optimization**
  (<!-- md:pr 1345 -->)

    - Risk-averse optimization mode augments expected operational costs with a Conditional
      Value at Risk (CVaR) penalty, controlled by `omega` (trade-off between expectation
      and risk) and `alpha` (tail level).

    - New API to enable risk preference:
      [`n.set_risk_preference(alpha=..., omega=...)`][pypsa.Network.set_risk_preference].
      Inspect via [`n.has_risk_preference`][pypsa.Network.has_risk_preference]
      and [`n.risk_preference`][pypsa.Network.risk_preference].

- New feature for **interactive map plotting**: PyDeck-based interactive maps (<!-- md:pr 1312 -->)

    - New API: [`n.explore(...)`][pypsa.Network.explore] returns a
      [`pydeck.Deck`](https://deckgl.readthedocs.io/en/latest/deck.html) object:
      Extending the previous folium/geopandas-based interactive html map by all static
      map plotting parameters.

    - Interactive maps can be exported to self-contained HTML files by
      `n.explore(...).to_html("file.html", offline=True)`.

- Introduces additional **MGA functionality**. Allows for solving a network in a direction
  given in the coordinate space of user-specified dimensions, and also
  introduces a parallelized function to solve in multiple directions at
  once. (<!-- md:pr 1269 -->, <!-- md:pr 1272 -->)

  - New API: [`n.optimize.optimize_mga_in_direction()`][pypsa.optimization.OptimizationAccessor.optimize_mga_in_direction] and [`n.optimize.optimize_mga_in_multiple_directions()`][pypsa.optimization.OptimizationAccessor.optimize_mga_in_multiple_directions]

- The **optimization module was heavily refactored**. While the underlying `pandas`-based
  data structure remains the same, the optimization module now uses an `xarray` view via
  [pypsa.Components][] to write the optimization model. It allows for easier problem
  formulation with a single object which contains all components data across
  all dimensions and coordinates (e.g. `name`, `snapshots` with `timesteps` and
  `periods` and `scenarios`). Access it via [`c.da`][pypsa.Components.da].
  (<!-- md:pr 1154 -->)

- **Inactive components** (see [pypsa.Components.inactive_assets][]) are now excluded from the
  the optimization model entirely. This has no effect on the results, but it can
  reduce the memory footprint when solving the model.
  (<!-- md:pr 1310 -->)

- New example networks: [pypsa.examples.carbon_management][] and
  [pypsa.examples.stochastic_network][]
  (<!-- md:pr 1314 -->)

- Various new options to control PyPSA's behavior. See <!-- md:guide options.md -->.

- The option to set bus-level capacity expansion limits per carrier via [`Bus`][pypsa.components.Buses]
  attributes `nom_{min/max}_{carrier}_{period}` is now deprecated. The global
  constraint type `"tech_capacity_expansion_limit"` offers identical functionality.
  (<!-- md:pr 1294 -->)

- Added utility function `pypsa.common.annuity` to calculate the annuity
  factor for a given discount rate and lifetime. Also known as capital recovery
  factor, it is used to convert a capital cost into an annualized cost.
  (<!-- md:pr 1295 -->)

- Add additional standard line types from pandapower. (<!-- md:pr 1342 -->)

- New network indexing methods: [`n.get_network`][pypsa.NetworkCollection.get_network],
  [`n.get_scenario`][pypsa.Network.get_scenario], [`n.slice_network`][pypsa.Network.slice_network]
  and enhanced [`n[...]`][pypsa.Network.__getitem__] for accessing networks.
  (<!-- md:pr 1363 -->)

- When using certain ambiguous attribute names or typos in the [pypsa.Network.add][] method, a
  warning is now raised. (<!-- md:pr 1259 -->)

- [pypsa.Network.add][] now returns `None` by default. Use `return_names=True`
  to get the previous behavior of returning component names which have been added.
  (<!-- md:pr 1347 -->)

- Refactored version attributes: `__version_semver__` → `__version_base__`,
  `__version_short__` → `__version_major_minor__`. Removed tuple versions.
  Old names raise `DeprecationWarning`. (<!-- md:pr 1338 -->)

- Refined statistic arguments across optimization expressions and plotting modules.
  Renamed `comps` → `components`, `aggregate_groups` → `groupby_method`,
  and `aggregate_time` → `groupby_time` for consistency. Old argument names
  are deprecated and will be removed in v2.0.0. (<!-- md:pr 1358 -->)

- Improve performance of loading networks by avoiding re-ordering dataframe columns
  and indices where unnecessary; especially impactful for networks with large numbers
  of components. (<!-- md:pr 1362 -->)

### Bug Fixes

- Fixed inconsistent period weighting application in primary energy and operational limit
  global constraints for non-cyclic storage units and stores. Previously, generators correctly
  applied period weightings to account for yearly repetition within investment periods, while
  storage components did not. This caused inconsistent constraint behavior between generators
  and storage in multi-investment period optimization. Non-cyclic storage units and stores now
  require the `state_of_charge_initial_per_period` and `e_initial_per_period` flags respectively
  to be set to `True` when using primary energy or operational limit constraints. (<!-- md: pr 1361 -->)

- The default values for `cyclic_state_of_charge_per_period` (StorageUnit)
  and `e_cyclic_per_period` (Store) have been changed from `True` to `False`. This
  is to be more consistent with single investment period optimization where cycling behavior
  defaults to `False`. Users who work with multi-investment period optimization
  and want per-period cycling behavior must now explicitly set these attributes to
  `True`.  (<!-- md: pr 1361 -->)

- Fix storage state-of-charge handling in multi-investment period optimizations. The constraint
  logic incorrectly determined when to apply per-period cycling vs. continuous storage state
  tracking, causing storage to behave unexpectedly regardless of flag settings. The fix
  ensures storage units and stores correctly preserve or reset their state across investment
  periods based on the `cyclic_state_of_charge_per_period`/`e_cyclic_per_period` and
  `state_of_charge_initial_per_period`/`e_initial_per_period` flags.
  (<!-- md: pr 1360 -->, <!-- md: pr 1371 -->)

- Fixed issue when copying a solved network after setting `n.model.solver_model` to `None`.
  (<!-- md:pr 1325 -->)

- Correct use of snapshot weighting columns in statistics module. The
  doscstring for [pypsa.Network.snapshot_weightings][] was clarified.
  (<!-- md:pr 1326 -->)

- Resolved an issue where the network version was not correctly identified during I/O,
  resulting in false update information being logged.
  (<!-- md:pr 1300 -->)

- Fix `get_transmission_carriers()` to handle components without carrier attribute
  (e.g., Transformer). (<!-- md:pr 1321 -->)

### Breaking Changes

For a summary of **breaking changes**, see [What's new in PyPSA v1.0](v1-guide.md#breaking-changes).

## [**v0.35.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.35.2) <small>15th August 2025</small> { id="v0.35.2" }

### Bug Fixes

- Make compatible with xarray v2025.07
  (<!-- md:pr 1304 -->)

## [**v0.35.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.35.1) <small>3rd July 2025</small> { id="v0.35.1" }

### Bug Fixes

- Fixed issue when copying a network with an unsolved model.
  (<!-- md:pr 1265 -->)

- Fixed missing dependency issue for `typing-extensions`.
  (<!-- md:pr 1264 -->)

- Fixed Excel import when snapshots sheet is missing.
  (<!-- md:pr 1268 -->)

## [**v0.35.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.35.0) <small>22th June 2025</small> { id="v0.35.0" }

### Features

- New **interactive** plotting library (<!-- md:pr 1189 -->)

    - [`pypsa.Network.statistics.energy_balance.iplot()`][pypsa.plot.StatisticInteractivePlotter.__call__]
      to get the pre defined default plot
    - [`pypsa.Network.statistics.energy_balance.iplot.bar()`][pypsa.plot.StatisticInteractivePlotter.bar]
      to get a bar plot. replace `bar` with `line`, `area`, `map` or `scatter` to get the respective plot.

- The function `n.statistics.opex()` now includes all operational cost
  components: marginal costs, quadratic marginal costs, storage costs, spill
  costs, start-up costs, shut-down costs, and stand-by costs. Previously, only
  marginal costs were considered. A new parameter `cost_types` allows selecting
  which cost components to include. (<!-- md:pr 1195 -->)

- New method `n.equals() <pypsa.Network.equals>` to compare two networks for equality.
  This is similar to the equality operator `==` but allows for more flexibility in the
  comparison which is useful for testing and debugging. (<!-- md:pr 1194 -->, <!-- md:pr 1205 -->)

- The components subpackage was further restructured. The known API remains untouched. (<!-- md:pr 1223 -->)

- New experimental **NetworkCollection** (<!-- md:pr 1212 -->)

    - You can now create a container for multiple `Network` objects. Use is with
      `pypsa.NetworkCollection()` and pass a list of networks. The feature is
      experimental and might change with the next release. Documentation and API
      reference will follow with a stable version of it.

- Add new statistics function `n.statistics.prices()` which can return
  time-averaged or consumption-weighted prices by bus or bus carrier.

### Bug Fixes

- Bugfix: The function `n.statistics.opex()` now considers the correct
  snapshot weightings `n.snapshot_weightings.objective`.
  (<!-- md:pr 1247 -->)

- Fixed unaligned statistics index names when `groupby=False`
  (<!-- md:pr 1205 -->)

- Fixed interactive area plots in stacked more with `facet_row` and `facet_col`.
  (<!-- md:pr 1212 -->)

- The docstrings of the statistics function are now properly displayed again, ie. the output of `n.statistics.energy_balance?`.
  (<!-- md:pr 1212 -->)

- Fixed various some I/O edge cases for better data preservation during import/export (<!-- md:pr 1255 -->, <!-- md:pr 1256 -->, <!-- md:pr 1258 -->)

## [**v0.34.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.34.1) <small>7th April 2025</small> { id="v0.34.1" }

### Bug Fixes

- The static map plots for statistics are fixed, e.g. `n.statistics.energy_balance.map()`.
  (<!-- md:pr 1201 -->)

- The previous maps module under `pypsa/plot` is now modularized. Instead of a
  monolithic module, the maps module is now split into several submodules. The
  submodules are: `.maps.common`, `.maps.interactive`, and `.maps.static`.
  (<!-- md:pr 1190 -->)


- Added new single node capacity expansion example in style of model.energy.
  It can be loaded with [`pypsa.examples.model_energy()`][pypsa.examples.model_energy].

- Add new example for how to run MGA ('modelling-to-generate-alternatives') optimisation.

- Added demand elasticity example.

## [**v0.34.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.34.0) <small>25th March 2025</small> { id="v0.34.0" }

### Features

- New supported file formats for import and export: **Excel**

      - Use [`n.import_from_excel`][pypsa.Network.import_from_excel] and
        [`n.export_to_excel`][pypsa.Network.export_to_excel] to import and export Networks
        from and to Excel files.

      - `openpyxl` and `python-calamine` are required dependencies for this feature, but
        different engines can be passed. By default they are not installed, but can be
        installed via `pip install pypsa[excel]`.

- New plotting library

    - You can now create plots on any PyPSA statistic. Try them with:

        - [`n.statistics.energy_balance.plot()`][pypsa.plot.statistics.plotter.StatisticPlotter.__call__] to get the pre defined default plot
        - [`n.statistics.energy_balance.plot.bar()`][pypsa.plot.statistics.plotter.StatisticPlotter.bar] to get a bar plot
        - [`n.statistics.energy_balance.plot.line()`][pypsa.plot.statistics.plotter.StatisticPlotter.line] to get a line plot
        - [`n.statistics.energy_balance.plot.area()`][pypsa.plot.statistics.plotter.StatisticPlotter.area] to get a area plot
        - [`n.statistics.energy_balance.plot.map()`][pypsa.plot.statistics.plotter.StatisticPlotter.map] to get a map plot

    - `n.plot()`  was moved to `n.plot.map()`

    - `n.explore()` was moved to `n.plot.explore()` and `n.iplot()` was moved to `n.plot.iplot()`

- Statistics module

    - All statistics functions now interpret the bus_carrier argument as a regular
      expression (regex), enabling more flexible filtering options.
      (<!-- md:pr 1155 -->)

    - All statistics functions have a new argument `carrier` to filter by carriers.
      (<!-- md:pr 1176 -->)

    - All statistics functions have two new arguments `drop_zero` and `round` to
      control the output. `drop_zero` drops all rows with zero values and `round`
      rounds the output to the specified number of decimal places. Those settings have been
      used before already via the statistics parameters, but are deprecated now. Use the
      new arguments or the module level settings instead (to set them globally). E.g.
      `pypsa.options.params.statistics.nice_names = False`. List all available parameter
      settings via `pypsa.options.params.describe()`.
      (<!-- md:pr 1173 -->)

### Minor improvements

- Ensuring that the created lp/mps file is deterministic by sorting the strongly meshed
  buses. (<!-- md:pr 1174 -->)

- Added warning for consistent legend circle and semicirle sizes when combining plots
  on a geographical axis.

- Add new statistic `n.statistics.system_cost()` to calculate the total system cost from capital and operational expenditures.

- Added descriptive attribute "location" to Buses. This attribute does not influence the optimisation model but can be used for aggregation in the statistics module.

- Added descriptive attribute "location" to Buses. This attribute does not influence
  the optimisation model but can be used for aggregation in the statistics module.
  (<!-- md:pr 1182 -->)


### Bug fixes

- Fixed `pypsa.plot.add_legend_semicircles()` circle sizing to be consistent with
  `n.plot(bus_size=..., bus_split_circle=True)` argument.
  (<!-- md:pr 1179 -->)

## [**v0.33.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.33.2) <small>12th March 2025</small> { id="v0.33.2" }

### Bug fixes

- **Regression hotfix**: Fixed a critical bug in statistics functions for
  multi-investment networks where built years and lifetimes were not being correctly
  considered. In version `v0.32.0`, only components active in the first time period were
  being included in statistics calculations. The fix ensures all components are properly
  represented according to their respective built years and lifetimes across all
  investment periods. This issue was patched in version `0.33.2`. We also backported the
  fix to version `0.32.2`. (<!-- md:pr 1172 -->)

- The expressions function `n.optimize.expressions.capacity` now uses the absolute
  efficiency to calculate the capacity at link ports, unless a `bus_carrier` is defined
  or `at_port` is set to True. This is in line with the behavior of the statistics
  functions (`statistics.installed_capacity`, `statistics.optimal_capacity`).
  Before, the efficiency was allowed to be negative, which lead to inconsistent results.

## [**v0.33.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.33.1) <small>3rd March 2025</small> { id="v0.33.1" }

### Minor improvements

- Added a `quotechar` parameter to [pypsa.Network.import_from_csv_folder][]   and
  [`n.export_to_csv_folder`][pypsa.Network.export_to_csv_folder] to handle non-standard field quoting in CSV
  import/export, aligning with [`pandas.read_csv`](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html) and
  [`pandas.to_csv`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html). (<!-- md:pr 1143 -->)

### Bug fixes

- `pypsa[cloudpath]` optional dependency will now only install `cloudpathlib` without
  extra cloud storage provider client libraries, these will be left to the user to
  install. (<!-- md:pr 1139 -->)

- [`n.import_from_netcdf`][pypsa.Network.import_from_netcdf] and [`n.import_from_hdf5`][pypsa.Network.import_from_hdf5] now work when a URI is
  passed as a string instead of a CloudPath object.
  (<!-- md:pr 1139 -->)

- Linearized unit commitment with equal startup and shutdown costs.
  (<!-- md:pr 1157 -->)

- Fix pandas dtype warning. (<!-- md:pr 1151 -->)

## [**v0.33.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.33.0) <small>7th February 2025</small> { id="v0.33.0" }

### Features

- New component class structure (<!-- md:pr 1075 -->, <!-- md:pr 1130 -->)

    - Major structural refactoring of how component data is stored and accessed. The new
      structure adds an extra layer to move all component-specific data from the network
      class to a new component class.

    - This is an experimental feature, will be developed further and is not yet
      recommended for general use. More features, documentation and examples will
      follow. Most users will not notice any changes.

    - The new additional layer makes it easy to add new features. If you wanna play around
      with the new components class, see the
      [Components class example](https://docs.pypsa.org/en/latest/examples/experimental-components-class.html)
      in the documentation. You will find an short introduction and some simple examples
      to show which other features could be added in the future. If you have any ideas,
      wishes, feedback or suggestions, please let us know via the
      [issue tracker](https://www.github.com/PyPSA/PyPSA/issues).

- Breaking: Deprecation of custom components (<!-- md:pr 1130 -->)

    - This version of PyPSA deprecates custom components. While we don't see many use
      cases for them, they might be added in an improved way in future again. For a
      potential reimplementation we would be happy to hear your use case and
      requirements via the [issue tracker](https://www.github.com/PyPSA/PyPSA/issues).

    - If you don't know what this is or have never used the `override_components`
      and `override_component_attrs` arguments during Network initialisation, you can
      safely ignore this deprecation.

- Breaking: Behavior of `n.components`

    - Iterating over `n.components` now yields the values instead of keys. Use
      `n.components.keys()` to keep iterating over keys.

    - Checking if a component is in `n.components` using the 'in' operator is deprecated.
      With the deprecation of custom components keys in `n.components` also ever change.

- PyPSA `0.33` provides support for the recent Python 3.13 release and drops support
  for Python 3.9. While Python 3.9 still gets security updates until October 2025,
  core dependencies of PyPSA are dropping support for Python 3.9 (e.g. `numpy`) and
  active support is only provided for the most recent versions
  (see [endoflife.date](https://endoflife.date/python)). It is recommended to upgrade
  to the latest Python version if possible. Note that there might be some issues with
  Windows and Python 3.13, which are not yet resolved.
  (<!-- md:pr 1099 -->)

- Added PyPSA options architecture via [`pypsa.get_option`][pypsa.get_option], [`pypsa.set_option`][pypsa.set_option],
  and [`pypsa.option_context`][pypsa.option_context].
  This allows to set and get global options for PyPSA and
  mimics the options setting behavior of pandas. Currently there are not many options
  available, but this will be extended in future.
  (<!-- md:pr 1134 -->)

- New network attributes [`n.timesteps`][pypsa.Network.timesteps],
  [`n.periods`][pypsa.Network.periods] and
  [`n.has_periods`][pypsa.Network.has_periods] to simplified level access
  of the snapshots dimension. (<!-- md:pr 1113 -->)

- Consistency checks can now be run with the parameter `strict`, which will raise
  them as `ConsistenyError`. Pass checks which should be strict in
  [`n.consistency_check`][pypsa.Network.consistency_check] as e.g.
  `strict=['unknown_buses']`. [`n.optimize`][pypsa.Network.optimize]
  will run some strict checks by default now. (<!-- md:pr 1120 --> <!-- md:pr 1112 -->)

- New example in the documentation showing how to implement reserve power constraints.
  (<!-- md:pr 1133 -->)

- Doctests are now run with the unit tests. They allow to test the documentation
  examples, which will improve the quality of docstrings and documentation in future
  releases. (<!-- md:pr 1114 -->)

### Bug fixes

- The parameter threshold in function get_strong_meshed_buses was not considered
  in the function it self. A kwargs check has been added for providing a own threshold.
  E.g., get_strongly_meshed_buses (network, threshold=10)


## [**v0.32.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.32.2) <small>12th March 2025</small> { id="v0.32.2" }

### Bug fixes

- Backported from version `v0.33.2`: Fixed a critical bug in statistics functions for
  multi-investment networks where built years and lifetimes were not being correctly
  considered. In version `v0.32.0`, only components active in the first time period were
  being included in statistics calculations. The fix ensures all components are properly
  represented according to their respective built years and lifetimes across all
  investment periods. (<!-- md:pr 1172 -->)

## [**v0.32.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.32.1) <small>23th January 2025</small> { id="v0.32.1" }

### Bug fixes

- The expression module now correctly includes the "Load" component in the
  energy balance calculation. Before the fix, the "Load" component was not
  considered. (<!-- md:pr 1110 -->)

- The optimize/expression module now correctly assigns contributions from branch
  components in the `withdrawal` and `supply` functions. Before, there was a wrong
  multiplication by -1 for branch components. (<!-- md:pr 1123 -->)

## [**v0.32.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.32.0) <small>5th December 2024</small> { id="v0.32.0" }

### Features

- Improvements to groupers in the statistics module (<!-- md:pr 1093 -->, <!-- md:pr 1078 -->)

    - The `groupby` argument now accepts keys to allow for more granular and flexible
      grouping.
      For example,
      [`n.statistics.energy_balance(groupby=["bus_carrier", "carrier"])`][pypsa.statistics.StatisticsAccessor.energy_balance]
      groups the energy balance by bus carrier and carrier.

        - Build in groupers include:

            - [`pypsa.statistics.groupers.carrier`][pypsa.statistics.grouping.Groupers.carrier]
            - [`pypsa.statistics.groupers.bus_carrier`][pypsa.statistics.grouping.Groupers.bus_carrier]
            - [`pypsa.statistics.groupers.name`][pypsa.statistics.grouping.Groupers.name]
            - [`pypsa.statistics.groupers.bus`][pypsa.statistics.grouping.Groupers.bus]
            - [`pypsa.statistics.groupers.country`][pypsa.statistics.grouping.Groupers.country]
            - [`pypsa.statistics.groupers.unit`][pypsa.statistics.grouping.Groupers.unit]
            - A list of registered groupers can be accessed via
              [`pypsa.statistics.groupers.list_groupers`][pypsa.statistics.grouping.Groupers.list_groupers]

    - Custom groupers can be registered on module level via
        [`pypsa.statistics.groupers.add_grouper`][pypsa.statistics.grouping.Groupers.add_grouper].
        The key will be used as identifier in the `groupby` argument. Check the API reference
        for more information.

    - Accessing default groupers was moved to module level and an improved API was
        introduced. `n.statistics.get_carrier` can now be accessed as
        [`pypsa.statistics.groupers.carrier`][pypsa.statistics.grouping.Groupers.carrier]
        and a combination of groupers can be accessed as
        [`pypsa.statistics.groupers['bus', 'carrier']`][pypsa.statistics.Groupers]
        instead of `n.statistics.groupers.get_bus_and_carrier`.

- A new module `pypsa.optimize.expressions` was added. It contains functions to quickly
  create expressions for the optimization model. The behavior of the functions is
  mirroring the behavior of the `statistics` module and allows for similar complexity
  in grouping and filtering. Use it with e.g.
  [`n.optimize.expressions.energy_balance()`][pypsa.optimization.expressions.StatisticExpressionsAccessor.energy_balance].
  (<!-- md:pr 1044 -->)

- `pytables` is now an optional dependency for using the HDF5 format. Install
  it via `pip install pypsa[hdf5]`. Otherwise it is not installed by default
  anymore. (<!-- md:pr 1100 -->)

## [**v0.31.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.31.2) <small>27th November 2024</small> { id="v0.31.2" }

### Bug fixes

- The constraint to account for `e_sum_max`/ `e_sum_min` is now skipped if not applied to any asset (<!-- md:pr 1069 -->, <!-- md:pr 1074 -->)


## [**v0.31.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.31.1) <small>1st November 2024</small> { id="v0.31.1" }

### Bug fixes

- Abolishing `min_units` in the post discretization. If the maximum capacity of a
  component is smaller than the specified unit size, the maximum capacity is built as
  soon as the threshold is passed (<!-- md:pr 1052 -->)

- Less verbose logging when using [`n.add`][pypsa.Network.add]
  (<!-- md:pr 1067 -->)

## [**v0.31.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.31.0) <small>1st October 2024</small> { id="v0.31.0" }

### Features

- New `active` attribute (<!-- md:pr 1038 -->)

    - A new attribute for one-port and branch components `active` was added. If set to
        true (default), the asset is considered active for all functionality, including
        optimization and power flow calculation. If set to false, the asset is considered
        inactive and is excluded from the optimization, power flow and statistics modules.

    - The active attribute can be thought of as a global filter on the components. When
        running a multi-horizon optimization, the active attribute is considered a global
        condition for each horizon. Then assets are considered active only if `active` is
        true and the investment period falls within the lifetime of the asset.

- New attributes for the [generator](user-guide/components/generators.md) component
  (<!-- md:pr 1047 -->)

    - `e_sum_min` and `e_sum_max` add a new constraint and allow to set the minimum
        and maximum total energy that can be generated by the generator over one
        optimization horizon.

- New [`n.add`][pypsa.Network.add] method (<!-- md:pr 896 -->)

    - [`n.add`][pypsa.Network.add] now handles the addition of a single or multiple
        components, has more robust index alignment checks allows to overwrite existing
        components using the new argument `overwrite`. Because of the more strict
        alignment checks, this might be a **breaking change** for some users.

    - Therefore the methods `n.madd` and
        `n.mremove` are now deprecated and will point to
        their generalised counterparts.

- New function [`n.optimize_and_run_non_linear_powerflow`][pypsa.optimization.optimize.OptimizationAccessor.optimize_and_run_non_linear_powerflow]
  was added to the set of abstract optimize functions. This function optimizes the
  network and runs a non-linear power flow calculation afterwards. (<!-- md:pr 1038 -->)

- API and structural changes:

    - The [`Component`][pypsa.Components] object is now a refactored
        stand-alone class. This is ongoing work and will change further in future
        releases. (<!-- md:pr 1038 -->)
    - The [`pypsa.SubNetwork`][pypsa.SubNetwork] class has new methods `df`, `pnl`, `component`
        to ease the access of component data for a subnetwork. Use it with e.g.
        `subnetwork.df("Generator")` and alike. (<!-- md:pr 1038 -->)
    - `n.df` and `n.pnl`
        have been renamed to `n.static` and
        `n.dynamic`. But `n.df` and `n.pnl` are still available
        and can be used as aliases without any deprecation warning for now. (<!-- md:pr 1028 -->)

## [**v0.30.3**](https://github.com/PyPSA/PyPSA/releases/tag/v0.30.3) <small>24th September 2024</small> { id="v0.30.3" }

- Bugfix in the post discretization for `Links` with a maximum capacity.
  Furthermore, giving the option to build out only multiples of the specified unit_size
  or allowing to use the full maximum capacity. (<!-- md:pr 1039 -->)

## [**v0.30.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.30.2) <small>11th September 2024</small> { id="v0.30.2" }

- Bugfix in operational limit global constraints, which now directly uses the
  carrier of the `Store` rather than the carrier of the bus it is attached to.
  (<!-- md:pr 1029 -->)

## [**v0.30.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.30.1) <small>9th September 2024</small> { id="v0.30.1" }

- Added option for importing and exporting CSV, netCDF and HDF5 files in cloud
  object storage. This requires the installation of the optional dependency
  `cloudpathlib`, e.g. via `pip install pypsa[cloudpath]`.

- Bugfix of `n.plot()` when single buses have no coordinates.

## [**v0.30.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.30.0) <small>30th August 2024</small> { id="v0.30.0" }

- Added `n.explore()` function based on `folium` and `geopandas` to
  interactively explore networks. (<!-- md:pr 1009 -->)

- Added new `spill_cost` input parameter for storage units which penalizes
  spilling excess energy. (<!-- md:pr 1012 -->)

- Added new `marginal_cost_storage` input parameter for stores and storage
  units to represent the cost of storing energy in currency/MWh/h.
  (<!-- md:pr 603 -->)

- Added type annotations to all functions. (<!-- md:pr 1010 -->)

- Updated documentation. (<!-- md:pr 1004 -->)

## [**v0.29.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.29.0) <small>31st July 2024</small> { id="v0.29.0" }

- Removed `n.lopf()` pyomo-based and nomopyomo-based optimisation modules. Use
  linopy-based optimization with `n.optimize()` instead.
  (<!-- md:pr 884 -->)

- HiGHS becomes the new default solver for `n.optimize()`.
  (<!-- md:pr 884 -->)

- Changes to the `statistics` module:

    - The statistics functions `n.statistics.capex()`,
        `n.statistics.installed_capex()`, and `expanded_capex` now have an
        optional `cost_attribute` argument, which defaults to `capital_cost`. The
        default behavior of the functions is not changed.
        (<!-- md:pr 989 -->)

    - The functions `n.statistics.optimal_capacity()` and
        `n.statistics.expanded_capacity()` now return positive and negative
        capacity values if a `bus_carrier` is selected. Positive values correspond
        to production capacities, negative values to consumption capacities.
        (<!-- md:pr 885 -->)

    - The statistics module now supports the `nice_name` argument for bus
        carriers. Previously, nice names were only supported for components
        carriers. (<!-- md:pr 991 -->)

    - The statistics module now features functionality to set global style
        parameters (e.g. `nice_names`, `drop_zero` and `round`) which is then
        applied to all statistics methods without the need to set them individually.
        To set parameters one can run
        `n.statistics.set_parameters(nice_names=False, round=2)` and to view
        current parameters setting `n.statistics.parameters`.
        (<!-- md:pr 886 -->)

- Changes to the `clustering` module:

    - Add attribute-based exemptions for clustering lines and links. With the
        argument `custom_line_groupers` in the function `aggregatelines()` one
        can specify additional columns besides `bus0` and `bus1` to consider as
        unique criteria for clustering. This is useful, for example, to avoid the
        aggregation of lines/links with different `build_year` or `carrier`.
        (<!-- md:pr 982 -->)

- Changes to the `plot` module:

    - Add option to add semicircle legends by running
        `pypsa.plot.add_legend_semicircle(ax, sizes=[1000/scaling_factor],
        labels=["1 GWh"])`. (<!-- md:pr 986 -->)

    - Add functionality to provide list of colors in `add_legend_lines()`.
        (<!-- md:pr 902 -->)

- Bugfixes:

    - The security-constrained optimization via
        `n.optimize.optimize_security_constrained()` was fixed to correctly handle
        multiple subnetworks. (<!-- md:pr 946 -->)

    - The global constraint on the total transmission costs now includes the
        weight of the investment periods and persistence of investment costs of
        active assets in multi-horizon optimisations.

    - Retain investment periods and weightings when clustering networks.
        (<!-- md:pr 891 -->)

    - Removed performance regression of `statistics` module.
        (<!-- md:pr 990 -->)

    - When adding bus ports on the fly with `add` methods, the dtype of the
        freshly created column is now fixed to `string`. (<!-- md:pr 893 -->)

    - Using timezone information in `n.snapshots` raises an error now, since it
        leads to issues with `numpy`/ `xarray`. (<!-- md:pr 976 -->)

- Improvements to consistency checks and model debugging:

    - When adding components with bus ports greater than 1, e.g. `bus2`, pypsa
        checks if the bus exists and prints a warning if it does not.
        (<!-- md:pr 893 -->)

    - Also check for missing values of default attributes in the
        `n.consistency_check()` function. (<!-- md:pr 903 -->)

    - Restructure `n.consistency_check()`.
        (<!-- md:pr 903 -->, <!-- md:pr 918 -->, <!-- md:pr 920 -->)

    - Add option `n.optimize(compute_infeasibilities=True)` to compute Irreducible
        Inconsistent Subset (IIS) in case an infeasibility was encountered and Gurobi
        is installed. (<!-- md:pr 978 -->)

    - Improved error messages. (<!-- md:pr 897 -->)

- Add functionality to compare two networks for equality via equality operator
  (`==`). (<!-- md:pr 924 -->)

- Add single-node electricity-only and sector-coupled capacity expansion
  example. (<!-- md:pr 904 -->)

- Added new line type "Al/St 490/64 4-bundle 380.0".
  (<!-- md:pr 887 -->)

- Use `ruff`. (<!-- md:pr 900 -->, <!-- md:pr 901 -->)

- Improve CI and auto-release process. <!-- md:pr 907 -->, <!-- md:pr 921 -->)

- Restructured API reference. (<!-- md:pr 960 -->)

- Compatibility with `numpy>=2.0`. (<!-- md:pr 932 -->)

## [**v0.28.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.28.0) <small>8th May 2024</small> { id="v0.28.0" }

- When using iterative optimisation functionality
  `n.optimize_transmission_expansion_iteratively()`, add option to discretize
  optimised line and link capacities in the final iteration based on new keyword
  arguments `line_unit_size`, `link_unit_size`, `line_threshold` and
  `link_threshold`. This allows to round the optimised capacities to a
  multiple of the unit size based on the threshold.
  (<!-- md:pr 871 -->)

- A new function `n.merge()` was added allowing the components and
  time-dependent data of one network to be added to another network. The
  function is also available via `n + m` with default settings. The function
  requires disjunct component indices and identical snapshots and snapshot
  weightings. (<!-- md:pr 783 -->)

- New features in the statistics module (<!-- md:pr 860 -->):

    - The statistics module introduces a new keyword argument `at_port` to all
        functions. This allows considering the port of a component when calculating
        statistics. Depending on the function, the default of `at_port` is set to
        `True` or `False`, for example for the dispatch all ports are
        considered.

    - The statistics module now supports an optional `port` argument in
        `groupby` functions. This allows to group statistics while considering the
        port of a component.

    - The `statistics.revenue` function introduces a new keyword argument
        `kind` to optionally calculate the revenue based on the `input`
        commodity or the `output` commodity of a component.

    - The `statistics.energy_balance` function introduces a new keyword argument
        `kind` to optionally calculate the `supply` and `withdrawal` of a
        component.

    - Deprecation warnings are added to the statistics module for the
        functionalities that will be removed in the next major release.

- Updated `environment_doc.yml` to include the latest required `pip`
  dependencies for the documentation environment. (<!-- md:pr 862 -->)

- Bugfix: calling `n.create_model()` or `n.optimize()` when a global
  operational limit is defined will no longer set the carrier attribute of
  stores to the carrier of the bus they are attached to.
  (<!-- md:pr 880 -->)

- Added warning to `plot.py` with instructions to handle the case where the
  `requests` dependency is missing. (<!-- md:pr 882 -->)

- Bugfix: calling `n.optimize.*` functions (e.g. `n.optimize.optimize_mga`)
  now correctly returns each functions return values. (<!-- md:pr 871 -->)


## [**v0.27.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.27.1) <small>22nd March 2024</small> { id="v0.27.1" }

- Fixed sometimes-faulty total budget calculation for single-horizon MGA optimisations.

- Fixed assignment of active assets in multi-horizon optimisation with `n.optimize`.

- Fixed setting of investment periods when copying a multi-horizon network.

- Always use name and mask keys in variable and constraint assignment to protect against future changes in argument order.

- Rewrite function `get_switchable_as_dense` so that it consumes less memory when calling it with large dataframes.

- Fix of the capex description in the attribute CSV files.

## [**v0.27.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.27.0) <small>18th February 2024</small> { id="v0.27.0" }

- Bugfix: If plotting a network map with split buses
  (`n.plot(bus_split_circle=True)`), the bus sizes are now scaled by factor 2
  to account for the fact that the bus sizes are split into half circles. This
  makes the area scaling of the buses consistent with the area of non-split
  buses.

- The global constraint `define_tech_capacity_expansion_limit` now also takes
  branch components into account. If defined per bus, the `bus0` of the branch
  is considered as a reference bus.

- Bugfixes in building of global constraints in multi-horizon optimisations.

- Fixed total budget calculation for MGA on multi-horizon optimisations.

- The `extra_functionality` argument is now also supported in `solve_model`
  accessor.

- `optimize_mga` now returns the solver termination status and condition.

- The deprecated functions `_make_consense`, `aggregategenerators`,
  `get_buses_linemap_and_lines` and `get_clustering_from_busmap` were
  removed.

- The minimum `networkx` version was bumped from `1.10` to `2`.

- `pyomo` is no longer supported for Python 3.12 or higher.


## [**v0.26.3**](https://github.com/PyPSA/PyPSA/releases/tag/v0.26.3) <small>25th January 2024</small> { id="v0.26.3" }

- Bugfix: With line transmission losses there was a sign error in the
  calculation of the line capacity constraints.

- Approximated transmission losses of lines are now stored after optimisation as
  the difference between `n.lines_t.p0` and `n.lines_t.p1` so that they
  appear in the energy balance (e.g. `n.statistics.energy_balance()`) and when
  calculating losses with `n.lines_t.p0 + n.lines_t.p1`.

## [**v0.26.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.26.2) <small>31st December 2023</small> { id="v0.26.2" }

- Bugfix in the definition of spillage variables for storage units. Previously,
  the spillage variable creation was skipped in some cases due to a wrong
  condition check even though there was a positive inflow.

## [**v0.26.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.26.1) <small>29th December 2023</small> { id="v0.26.1" }

- The output attribute `n_mod` introduced in the previous version was removed
  since it contains duplicate information. Calculate the number of expanded
  modules with `p_nom_opt / p_nom_mod` instead.

- Bugfix in MGA function to correctly parse the `sense` keyword argument.

- Fix strict type compatibility issues with `pandas>=2.1` causing problems for
  clustering.

- Removed `numexpr` version constraint.

## [**v0.26.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.26.0) <small>4th December 2023</small> { id="v0.26.0" }

### New Features

- The `Network` class has a **new component for geometric shapes** under
  `n.shapes`. It consists of a `geopandas` dataframe which can be used to
  store network related geographical data (for plotting, calculating potentials,
  etc). The dataframe has the columns `geometry`, `component`, `idx` and `type`.
  The columns `component`, `idx` and `type` do not require specific values, but
  allow for storing information about which components the shapes belong to. The
  coordinate reference system (CRS) of the shapes can be accessed and set via a
  new attribute `n.crs`. For a transition period, the attribute `n.srid`,
  which independently refers to the projection of the bus coordinates, is kept.

- Improvements to the network **statistics module**:

    - The statistics module now supports the consideration of multi-port links. An
        additional argument `bus_carrier` was added to the statistics functions to
        select the components that are attached to buses of a certain carrier.

    - The statistics module now supports the consideration of multiple investment
        periods. As soon as `n.snapshots` is a MultiIndex, the network statistics
        are calculated separately for each investment period.

    - A new function `transmission` was added to the statistics accessor. This
        function considers all lines and links that connect buses of the same carrier.

    - The statistics functions now support the selection of single components in
        the `comps` argument.

- The plotting function `n.plot()` now supports **plotting of only a subset of
  network components** by allowing that arguments like `bus_size`,
  `link_widths` or `link_color` do no longer require to contain the full
  set of indices of a component.

- Add option to specify **time-varying ramp rates** for generators and links
  (`ramp_limit_up` and `ramp_limit_down`, e.g. under
  `n.links_t.ramp_limit_up`).

- Added attributes `p_nom_mod`, `e_nom_mod`, and `s_nom_mod` to components
  to consider capacity modularity. When this attribute is non-zero and the
  component is extendable, the component's capacity can only be extended in
  multiples of the capacity modularity. The optimal number of components is
  stored as `n_mod` (such that `p_nom_mod * n_mod == p_nom_opt`). The
  default is kept such that extendable components can be expanded continuously.

### Bugfixes and Compatibiliity

- Bugfix: In rolling horizon optimisation with unit commitment constraints, the
  generator status of the previously optimized time step is now considered.

- Bugfix: Allow optimising the network for just subset of investment periods by
  using `n.optimize(multi_investment_periods=True, snapshots=...)`.

- Bugfix: The function `n.import_from_netcdf()` failed when trying to import
  data from an `xarray` object.

- Bugfix: Fix global constraints for primary energy and transmission volume
  limits for networks with multiple investment periods.

- Bugfix: Fix stand-by-costs optimization for latest `linopy` version.

- Resolve performance regression for multi-decade optimisation in highly meshed
  networks.

- Compatibility with `pandas==2.1`.

- Added Python 3.12 to CI and supported Python versions.


## [**v0.25.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.25.2) <small>30th September 2023</small> { id="v0.25.2" }

* Add option to enable or disable nice carrier name in the statistics module,
  e.g. `n.statistics(nice_name=False)``.

* Add example in documentation for the statistics module.

* Add example for stochastic optimization with PyPSA to the documentation.

* Extended documentation for multi-decade optimization.

* Bugfix: Use of ``nice_names`` keyword argument in
  ``n.statistics.energy_balance()``.

* Bugfix: Correctly handle ``p_nom`` or ``p_nom_opt`` in power flow distributed
  slack.

* Bugfix: After the optimization the right-hand side and sign of global
  constraints were previously overwritten by altered values.

* Bugfix: In netCDF export, typecasting to float32 after setting the compression
  encoding led to ignored compression encodings.

* Bugfix: Handle solver options for CBC and GLPK for ``n.lopf(pyomo=False)``.

* Bugfix: Handle cases with multi-decade optimisation, activated transmission
  limit and an empty list of lines or DC links.

## [**v0.25.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.25.1) <small>27th July 2023</small> { id="v0.25.1" }

**New Features**

* The function ``get_clustering_from_busmap`` has a new argument
  ``line_strategies``.

* The ``n.optimize()`` function gets a new keyword argument
  ``assign_all_duals=False`` which controls whether all dual values or only
  those that already have a designated place in the network are assigned.
  (<!-- md:pr 635 -->)

**Changes**

* The function ``get_buses_linemap_and_lines`` was deprecated, in favor of
  direct use of ``aggregatebuses`` and ``aggregate_lines``.

* Improve logging printout for rolling horizon optimization.
  (<!-- md:pr 697 -->, <!-- md:pr 699 -->)

* The CI environment handling was migrated to ``micromamba``
  (<!-- md:pr 688 -->).

**Bugfixes**

* The aggregation functions in the clustering module were adjusted to correctly
  handle infinity values (see https://github.com/pandas-dev/pandas/issues/54161
  for more details). (<!-- md:pr 684 -->)

* The unit commitment formulation with a rolling horizon horizon was fixed in
  case of non-committable and committable generators with ramp limits.
  (<!-- md:pr 686 -->)

* The clustering functionality was fixed in case of passing a subset of carriers
  that should be aggregated. (<!-- md:pr 696 -->)

* When clustering, allow safe clustering of component attributes which are both
  static and dynamic. (<!-- md:pr 700 -->)

* When assigning a new user-defined variable to the underlying optimization
  model, the assignment of the solution resulted in an error if the variable
  name did not match the pattern ``{Component}-{Varname}``. This has been fixed
  by ignoring variables that do not match the pattern during solution
  assignment. (<!-- md:pr 693 -->)

* Multilinks are now also handled automatically when importing a network from
  file. (<!-- md:pr 702 -->)

* Multilink default efficiencies are always set to 1.0.
  (<!-- md:pr 701 -->)

* For linearized unit commitment relaxation, some tightening additional
  constraints are only valid if start-up and shut-down costs are equal. These
  constraints are now skipped if this is not the case and a warning message is
  printed. (<!-- md:pr 690 -->)

* Fix division in capacity factor calculation in statistics module when not
  aggregating in the time dimension. (<!-- md:pr 687 -->)

## [**v0.25.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.25.0) <small>13th July 2023</small> { id="v0.25.0" }

**New Features**

* **Stand-by costs:** PyPSA now supports stand-by cost terms. A new column
  ``stand_by_cost`` was added to generators and links. The stand-by cost is
  added to the objective function when calling ``n.optimize()``.
  (<!-- md:pr 659 -->)

* **Rolling horizon function:** The ``n.optimize`` accessor now provides
  functionality for rolling horizon optimisation using
  ``n.optimize.optimize_with_rolling_horizon()`` which splits whole optimization
  of the whole time span into multiple subproblems which are solved
  consecutively. This is useful for operational optimizations with a high
  spatial resolution. (<!-- md:pr 668 -->)

* **Modelling-to-generate-alternatives (MGA) function** The ``n.optimize``
  accessor now provides functionality for running
  modelling-to-generate-alternatives (MGA) on previously solved networks using
  ``n.optimize.optimize_mga(slack=..., weights=...)``. This is useful for
  exploring the near-optimal feasible space of the network.
  (<!-- md:pr 672 -->)

**Changes**

* **Multilinks by default:** Links with multiple inputs/outputs are now
  supported by default. The Link component attributes are automatically extended
  if a link with ``bus2``, ``bus3``, etc. are added to the network. Overriding
  component attributes at network initialisation is no longer required.
  (<!-- md:pr 669 -->)

* **Spatial clustering refactored:** The spatial clustering module was
  refactored. The changes lead to performance improvements and a more consistent
  clustering API. (<!-- md:pr 673 -->)

  * The network object has a new accessor ``cluster`` which allows accessing
    clustering routines from the network itself. For example,
    ``n.cluster.cluster_spatially_by_kmeans`` returns a spatially clustered
    version of the network.

  * The default clustering strategies were refined. Per default, columns like
    ``efficiency`` and ``p_max_pu`` are now aggregated by the capacity weighted
    mean.

  * The clustering module now applies the custom strategies to time-dependant
    data.

  * The function ``pypsa.clustering.spatial.get_clustering_from_busmap`` and
    ``pypsa.clustering.spatial.aggregategenerators`` now allows the passing of a
    list of buses for which aggregation of all carriers is desired. Generation
    from a carrier at a bus is aggregated now if: It is either in the passed
    list of aggregated carriers, or in the list of aggregated buses.

  * Take generator strategies for time-series into account. Before, time-series
    would always be aggregated by summing.
    (<!-- md:pr 670 -->)

  * The deprecated ``networkclustering`` module was removed.
    (<!-- md:pr 675 -->)

* A new function `get_country_and_carrier` was added to the statistics module in
  order to group statistics by country and carrier.
  (<!-- md:pr 678 -->)

* NetCDF file compression is now disabled by default when exporting networks.
  (<!-- md:pr 679 -->)

**Breaking Changes**

* The ``Clustering`` class no longer contains a positive and negative linemap.

* Outdated examples were removed. (<!-- md:pr 674 -->)

**Bugfixes**

* In the statistics module, the calculation of operational costs of storage
  units was corrected. (<!-- md:pr 671 -->)


## [**v0.24.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.24.0) <small>27th June 2023</small> { id="v0.24.0" }

* PyPSA now supports quadratic marginal cost terms. A new column
  `marginal_cost_quadratic` was added to generators, links, stores and storage
  units. The quadratic marginal cost is added to the objective function when
  calling ``n.optimize()``. This requires a solver that is able to solve quadratic problems, for instance,
  HiGHS, Gurobi, Xpress, or CPLEX.
* The statistics function now allows calculating energy balances
  ``n.statistics.energy_balance()`` and dispatch ``n.statistics.dispatch()``, as
  well as time series (e.g. ``n.statistics.curtailment(aggregate_time=False)``).
  The energy balance can be configured to yield energy balance time series for
  each bus.
* The statistics function ``n.statistics()`` now also supports the calculation
  of the market values of components.
* The function ``n.set_snapshots()`` now takes two optional keyword arguments; ``default_snapshot_weightings``
  to change the default snapshot weightings, and ``weightings_from_timedelta``
  to compute the weights if snapshots are of type ``pd.DatetimeIndex``.
* The function ``n.lopf()`` is deprecated in favour of the linopy-based
  implementation ``n.optimize()`` and will be removed in PyPSA v1.0. We will
  have a generous transition period, but please start migrating your
  ``extra_functionality`` functions, e.g. by following our [migration guide
 ](https://docs.pypsa.org/en/latest/examples/optimization-with-linopy-migrate-extra-functionalities.html).
* The module ``pypsa.networkclustering`` was moved to
  ``pypsa.clustering.spatial``. The module ``pypsa.networkclustering`` is now
  deprecated but all functionality will continue to be accessible until PyPSA v0.25.
* Bug fix in linearized unit commitment implementation correcting sign.
* The minimum required version of ``linopy`` is now ``0.2.1``.
* Dropped support for Python 3.8. The minimum required version of Python is now 3.9.


## [**v0.23.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.23.0) <small>10th May 2023</small> { id="v0.23.0" }

* Transmission losses can now be represented during optimisation with
  ``n.optimize()`` or ``n.lopf()`` using a piecewise linear approximation of the
  loss parabola as presented in [this paper
 ](https://doi.org/10.1016/j.apenergy.2022.118859). The number of segments can
  be chosen with the argument ``n.optimize(transmission_losses=3)``. The default
  remains that transmission losses are neglected with
  ``n.optimize(transmission_losses=0)``, and analogously for
  ``n.lopf(pyomo=True)`` and ``n.lopf(pyomo=False)``. (<!-- md:pr 462 -->)

* Efficiencies and standing losses of stores, storage units and generators can
  now be specified as time-varying attributes (``efficiency``,
  ``efficiency_dispatch``, ``efficiency_store``, ``standing_loss``). For
  example, this allows specifying temperature-dependent generator efficiencies
  or evaporation in hydro reservoirs. (<!-- md:pr 572 -->)

* Unit commitment constraints (ramp limits, start up and shut down costs) can
  now also be applied to links in addition to generators. This is useful to
  model the operational restrictions of fuel synthesis plants. (<!-- md:pr 582 -->)

* Added implementation for a linearized unit commitment approximation (LP-based)
  that can be activated when calling
  ``n.optimize(linearized_unit_commitment=True)``. The implementation follows
  Hua et al. (2017), [10.1109/TPWRS.2017.2735026
 ](https://doi.org/10.1109/TPWRS.2017.2735026). This functionality is not
  implemented for ``n.lopf()``. (<!-- md:pr 472 -->)

* NetCDF (``.nc``) and HDF5 (``.h5``) network files can now be read directly
  from URL:
  ``pypsa.Network("https://github.com/PyPSA/PyPSA/raw/master/examples/scigrid-de/scigrid-with-load-gen-trafos.nc")``
  (<!-- md:pr 569 -->)

* Networks are now compressed when exporting the NetCDF
  ``n.export_to_netcdf(...)`` step using the native compression feature of
  netCDF files. Additionally, a typecasting option from float64 to float 32 was
  added. Existing network files are not affected. To also compress existing
  networks, load and save them using ``xarray`` with compression specified, see
  [the xarray documentation
 ](https://docs.xarray.dev/en/stable/generated/xarray.Dataset.to_netcdf.html)
  for details. The compression can be disabled with
  ``n.export_to_netcdf(compression=None)``. Use
  ``n.export_to_netcdf(float32=True, compression={'zlib': True, 'complevel': 9, 'least_significant_digit': 5})``
  for high compression. (<!-- md:pr 583 -->, <!-- md:pr 614 -->)

* Time aggregation for OPEX, curtailment, supply, withdrawal, and revenue now
  default to 'sum' rather than 'mean'.

* A new type of ``GlobalConstraint`` called `operational_limit` is now supported
  through the ``n.optimize()`` function. It allows to limit the total
  production of a carrier analogous to `primary_energy_limit` with the
  difference that it applies directly to the production of a carrier rather than
  to an attribute of the primary energy use. (<!-- md:pr 618 -->)

* The attributes ``lifetime`` and ``build_year`` are now aggregated with a
  capacity-weighted mean when clustering the network. Previously, these
  attributes had to carry identical values for components that were to be
  merged. (<!-- md:pr 571 -->)

* To enable better backwards compatibility with the ``n.lopf()`` function, the
  ``n.optimize()`` functions has now the explicit keyword argument
  ``solver_options``. It takes a dictionary of options passed to the solver.
  Before, these were passed as keyword arguments to the ``n.optimize()``
  function. Note that both functionalities are supported. (<!-- md:pr 595 -->)

* Fixed interference of io routines with linopy optimisation (<!-- md:pr 564 -->, <!-- md:pr 567 -->)

* Fix a bug where time-dependant generator variables could be forgotten during
  aggregation in a particular case. (<!-- md:pr 576 -->)

* A new type of ``GlobalConstraint`` called `operational_limit` is now supported through the `Network.optimize` function. It allows to limit the total production of a carrier analogous to `primary_energy_limit` with the difference that it applies directly to the production of a carrier rather than to an attribute of the primary energy use.

* Fix an issue appeared when processing networks which were reduced to a set of
  isolated nodes in course of clustering. Previously, an empty ``Line``
  component has lead to problems when processing empty lines-related dataframes.
  That has been fixed by introducing special treatment in case a lines dataframe
  is empty. (<!-- md:pr 599 -->)


## [**v0.22.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.22.1) <small>15th February 2023</small> { id="v0.22.1" }

* The model creation for large, sector-coupled models is now much quicker.
* The FICO Xpress solver interface now skips loading a basis if there is an
  error associated with the basis function and continues without it.
* The colors of borders and coastlines can now be controlled with
  ``n.plot(color_geomap=dict(border='b', coastline='r'))``.
* Plotting multiple legends was fixed for applying a tight layout with ``matplotlib>=3.6``.
* The plotting function now supports plotting negative and positive values
  separately per bus using the argument ```n.plot(bus_split_circles=...)``. This
  results in drawing separate half circles for positive and negative values.


## [**v0.22.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.22.0) <small>3rd February 2023</small> { id="v0.22.0" }

* Python 3.11 is now tested. The support of Python 3.7 was dropped. The minimum supported python version is now 3.8.
* The linopy based optimization (``n.optimize()``) now allows to limit the carrier's growth by an additional linear term, so that one can limit an expansion growth by multiples of what was installed in the preceding investment period.
* The linopy based optimization now requires ``linopy`` v0.1.1 or higher. The new version eases the creation of custom constraint through a better display of linear expression and variables.
* Wrapped functions defined by the ``Network.optimize`` accessor are now wrapping meta information of the original functions more coherently. This enables better feedback in interactive sessions.
* Checking of datatypes in the ``consistency_check`` is now deactivated by default. Set ``n.consistency_check(check_dtypes=True)`` to activate it.
* The plotting functionality ``n.plot()`` now supports setting alpha values on the branch components individually.
* The plotting functionality ``n.plot()`` now allows independent control of arrow size and branch width using ``line_widths`` and ``flow`` in conjunction.
* The documentation shines in a new look using the ``sphinx-book-theme``. Limit ``sphinx`` to versions below 6.
* Address various deprecation warnings.

## [**v0.21.3**](https://github.com/PyPSA/PyPSA/releases/tag/v0.21.3) <small>16th December 2022</small> { id="v0.21.3" }

* Bugfix: Time-varying marginal cost of a component were removed if at least one of its value was zero.
* Bugfix: Due to xarray's ``groupby`` operation not fully supporting multi-indexes in recent version (see https://github.com/pydata/xarray/issues/6836), parts of the multi investment optimization code was adjusted.
* Update HiGHS parsing function in linopt for HiGHS version 1.4.0. Minimum version of HiGHS is v1.3.0. Older versions have not been tested.
* Update of gas boiler example to ``linopy``.
* New standard line types for DC lines.
* Included code of conduct.

## [**v0.21.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.21.2) <small>30th November 2022</small> { id="v0.21.2" }

* Compatibility with ``pyomo>=6.4.3``.

## [**v0.21.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.21.1) <small>10th November 2022</small> { id="v0.21.1" }

* Default of ``n.lopf()`` changed to ``n.lopf(pyomo=False)``.
* Bugfix in calculating statistics of curtailment.
* Bugfix in IO of netCDF network files for datetime indices.
* Bugfix for warning about imports from different PyPSA versions.
* Add linopy and statistics module to API reference.

## [**v0.21.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.21.0) <small>7th November 2022</small> { id="v0.21.0" }

* A new optimization module `optimization` based on [Linopy](https://github.com/PyPSA/linopy) was introduced. It aims at being as fast as the in-house optimization code and as flexible as the optimization with ``Pyomo``. A introduction to the optimization can be found at the [examples section
 ](https://docs.pypsa.org/en/latest/examples/optimization-with-linopy.html) a migration guide for extra functionalities can be found at [here
 ](https://docs.pypsa.org/en/latest/examples/optimization-with-linopy-migrate-extra-functionalities.html)
* A new module for a quick calculation of system relevant quantities was introduced. It is directly accessible via the new accessor `Network.statistics` which returns a table of values often calculated manually. At the same time `Network.statistics` allows to call individual functions, as `capex`, `opex`, `capacity_factor` etc.
* Add reference to [Discord server](https://discord.gg/AnuJBk23FU) for support and discussion.
* Restore import of pandapower networks. Issues regarding the transformer component and indexing as well as missing imports for shunts are fixed. (<!-- md:pr 332 -->)
* The import performance of networks was improved. With the changes, the import time for standard netcdf imports decreased by roughly 70%.

## [**v0.20.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.20.1) <small>6th October 2022</small> { id="v0.20.1" }

* The representation of networks was modified to show the number of components and snapshots.
* The performance of the consistency check function was improved. The consistency check was extended by validating the capacity expansion limits as well as global constraint attributes.
* When applying network clustering algorithms, per unit time series are now aggregated using a capacity-weighted average and default aggregation strategies were adjusted.
* The value of ``n.objective`` is now set to NaN for failed optimisation runs.
* Added example notebook on how to model redispatch with PyPSA.
* Added new network plotting example.
* Bugfix for non-pyomo version of ``n.sclopf()``.
* Accept ``pathlib.Path`` objects when importing networks with ``pypsa.Network()``.
* Addressed ``.iteritems()`` deprecations.

## [**v0.20.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.20.0) <small>26th July 2022</small> { id="v0.20.0" }

This release contains new features for plotting and storing metadata with Network objects.

* A new attribute ``n.meta`` was added to the Network object. This can be an arbitrary dictionary, and is used to store meta data about the network.

* Improved support for individually normed colorbars in ``n.plot()`` for buses, lines, links, transformers with keyword arguments ``bus_norm``, ``line_norm``, ``link_norm``, ``transformer_norm``.

  ```python title="Colorbar plotting example"
  import pypsa
  import matplotlib.pyplot as plt
  n = pypsa.examples.ac_dc_meshed()
  norm = plt.Normalize(vmin=0, vmax=10)
  n.plot(
      bus_colors=n.buses.x,
      bus_cmap='viridis',
      bus_norm=norm
  )
  plt.colorbar(plt.cm.ScalarMappable(cmap='viridis', norm=norm))
  ```

* New utility functions to add legends for line widths (`pypsa.plot.add_legend_lines`), circles and pie chart areas (`pypsa.plot.add_legend_circles`), and patch colors (`pypsa.plot.add_legend_patches`).
  See the following example:

  ```python title="Legend plotting example"
  import pypsa
  import matplotlib.pyplot as plt
  import cartopy.crs as ccrs
  from pypsa.plot import add_legend_circles

  n = pypsa.examples.ac_dc_meshed()

  fig, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
  n.plot(ax=ax, bus_sizes=1)

  add_legend_circles(
      ax,
      [1, 0.5],
      ["reference size", "reference size 2"],
      legend_kw=dict(frameon=False, bbox_to_anchor=(1,0.1))
  )
  ```

* When iterating over components of a Subnetwork, only a those assets are included in the dataframes which are included in the subnetwork.

* In ``n.plot()``, compute boundaries in all cases for consistent circle sizes. This is realised by setting a new default margin of 0.05.

* Compatibility with pyomo 6.4.1.

* Removed ``pypsa.stats`` module.

* Extended defaults for the clustering of attributes in ``pypsa.networkclustering``.

* Removed deprecated clustering algorithms in ``pypsa.networkclustering``.

* Improved documentation and README.

* Fix a few deprecations.

* Improved test coverage, e.g. when copying networks.

* Testing: ``pypower`` is not importable with newest numpy versions. Skip test if import fails.

Special thanks for this release to @Cellophil,
@txelldm and @rockstaedt for improving test coverage and documentation.


## [**v0.19.3**](https://github.com/PyPSA/PyPSA/releases/tag/v0.19.3) <small>22nd April 2022</small> { id="v0.19.3" }

* Apply pre-commit formats to support development (incl. black formatting,
  jupyter cleanup, import sorting, preventing large file uploads). This will
  distort ``git blame`` functionality, which can be fixed by running ``git
  config blame.ignoreRevsFile .git-blame-ignore-revs`` inside the PyPSA
  repository. Run ``pre-commit install`` to set up locally.
* Change message when exporting and importing networks without a set ``network_name``.
  Fixes [[#381](https://github.com/PyPSA/PyPSA/issues/381)].
* Greedy Modularity Maximisation was introduced as new spatial
  clustering method (<!-- md:pr 377 -->).

## [**v0.19.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.19.2) <small>7th March 2022</small> { id="v0.19.2" }

* Add standard line type for 750 kV transmission line.

## [**v0.19.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.19.1) <small>18th February 2022</small> { id="v0.19.1" }

* When setting ramp limits for links and calling ``Network.lopf`` with ``pyomo=False``, an unexpected KeyError was raised. This was fixed by correctly accessing the data frame referring to the power dispatch of links.

## [**v0.19.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.19.0) <small>11th February 2022</small> { id="v0.19.0" }

This release contains new features for ramping constraints in link components,
hierarchical network clustering functionality, and an interface to the
open-source HiGHS solver.

**New Features**

* Ramp limits for ``Links``. The ``Link`` component has two new attributes, :code:`ramp_limit_up` and
  :code:`ramp_limit_down`, which limits the marginal power increase equivalent to the
  implementation for generators. The new attributes are only considered when
  running ``network.lopf(pyomo=False)``.

* Hierarchical Agglomerative Clustering (HAC) was introduced as new spatial
  clustering method (<!-- md:pr 289 -->).

* Clustering networks now also supports the clustering of time-series associated
  to lines.

* Add open-source [HiGHS solver](https://github.com/ERGO-Code/HiGHS).

* A new convenience function ``Network.get_committable_i`` was added. This returns
  an index containing all committable assets of component ``c``. In case that
  component ``c`` does not support committable assets, it returns an empty
  dataframe.

* A warning message is shown if a network contains one or more links with an
  :code:`efficiency` smaller than 1 and a negative value for :code:`p_min_pu`
  (<!-- md:pr 320 -->).

* New example for spatial clustering.

* Speed-up of ``network.plot()`` by only plotting buses with non-zero size.

* Increased test coverage.

**Changes**

* The names of the indexes in static dataframes are now set to the component
  names. So, the index of ``n.generators`` has the name 'Generator'. The same
  accounts for the columns of the timeseries.

* The snapshot levels of a multi-indexed snapshot were renamed to ['period',
  'timestep'], the name of the index was set to 'snapshot'. This makes the
  snapshot name coherent for single and multi-indexed snapshots.

**Bugs and Compatibility**

* Compatibility with ``pandas>=1.4``.

* Drop support for Python 3.6 in accordance with its
  [end-of-life](https://endoflife.date/python).

* Use ``nx.Graph`` instead of ``nx.OrderedGraph`` which guarantees order is
  preserved for Python 3.7 and above.

* Add assert: CBC solver does not work with '>' and '<'.

* When running ``network.lopf(pyomo=False)``, the ramp limits did not take
  the time step right before the optimization horizon into account (relevant for
  rolling horizon optimization). This is now fixed.

* Fix bug when multi-links are defined but the network has no links.

Special thanks for this release to Samuel Matthew Dumlao (@smdumlao) for
implementing the ramp limits for Links in PyPSA, Martha Frysztacki (@martacki) for
implementing the hierarchical network clustering, and Max Parzen (@pz-max) for
implementing the HiGHS solver interface.

## [**v0.18.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.18.1) <small>15th October 2021</small> { id="v0.18.1" }

* Compatibility with ``pyomo>=6.1``.

* Bugfix: specifying the ``solver_logfile`` is no longer mandatory with CPLEX for
  ``n.lopf(pyomo=False)``.

* The distance measures for the network clustering functions ``busmap_by_spectral()``
  and ``busmap_by_louvain()`` were adapted to use electrical distance
  (``s_nom/|r+i*x|``} <small>before: ``num_parallel``).

* Deprecations: The functions ``busmap_by_linemask()``, ``busmap_by_length()``, ``length_clustering()``,
  ``busmap_by_spectral_clustering()``, ``spectral_clustering()``, ``busmap_by_louvain()``,
  ``louvain_clustering()``, ``busmap_by_rectangular_grid()``, ``rectangular_grid_clustering()``
  and ``stubs_clustering()`` were deprecated and will be removed in v0.20.

* Distance measures for function ``busmap_by_spectral()`` and ``busmap_by_louvain()``
  were adapted to electrical distance (``s_nom/|r+i*x|``) (before: ``num_parallel``)

* In ``pypsa.networkclustering``, strip the string of the clustered
  component name. Not doing this had caused troubles for components with an
  empty carrier column.

* Various documentation updates.


## [**v0.18.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.18.0) <small>12th August 2021</small> { id="v0.18.0" }

This release contains new features for pathway optimisation, improvements of the
documentation's examples section as well as compatibility and bug fixes.

**Licensing**

* With this release, we have changed the licence from the copyleft GPLv3
  to the more liberal MIT licence with the consent of all contributors
  (for the reasoning why, see (<!-- md:pr 274 -->)).

**New features**

* Added support for the optimisation of multiple investment periods, also known
  as pathway optimization. With this feature, snapshots can span over multiple
  years or decades which are divided into investment periods. Within each
  investment period, assets can be added to the network. The optimization only
  works with ``pyomo=False``. For more information see the multi-horizon documentation. Endogenous learning curves can be applied as ``extra_functionality``.

* ``n.snapshot_weightings`` is now a ``pandas.DataFrame`` rather than
  a ``pandas.Series`` with weightings now subdivided into weightings
  for the objective function, generators and stores/storage
  units. This separation of weightings is relevant for temporal
  snapshot clustering, where the weight in the objective function may
  differ from the number of hours represented by each snapshot for
  storage purposes.

  * Objective weightings determine the multiplier of the marginal costs in the
    objective function of the LOPF.

  * Generator weightings specify the impact of generators in a
    ``GlobalConstraint`` (e.g. in a carbon dioxide emission constraint).

  * Store weightings define the elapsed hours for the charge, discharge,
    standing loss and spillage of storage units and stores in order to determine
    the current state of charge.

  PyPSA still supports setting ``n.snapshot_weightings`` with a ``pandas.Series``.
  In this case, the weightings are uniformly applied to all columns of the new
  ``n.snapshot_weightings`` ``pandas.DataFrame``.

* All functionalities except for optimisation with ``pyomo=True`` now work
  with multi-indexed snapshots.

* Many example notebooks are now also integrated in the
  documentation. See [Examples](examples/examples.md).


* A new module ``examples`` was added which contains frontend functions for
  retrieving/loading example networks provided by the PyPSA project.

* When solving ``n.lopf(pyomo=False)``, PyPSA now supports setting lower and
  upper capacity bounds per bus and carrier. These are specified in the columns
  ``n.buses['nom_min_{carrier}']`` and ``n.buses['nom_max_{carrier}']``
  respectively. For example, if multiple generators of carrier ``wind`` are at bus
  ``bus1``, the combined capacity is limited to 1000 MW by setting
  ``n.buses.loc['bus1', 'nom_max_wind'] = 1000`` (a minimal capacity is forced by
  setting ``n.buses.loc['bus1', 'nom_min_wind']``). In the same manner the
  combined ``p_nom`` of components ``StorageUnit`` and ``e_nom`` of components
  ``Store`` can be limited.

* Add new attribute ``carrier`` to the components ``Line``, ``Link``, ``Store``
  and ``Load``, defining the energy carrier of the components. Its default is an
  empty string. When calling ``n.calculate_dependent_values()``, empty carriers
  are replaced by the carriers of the buses to which the components are attached.

* Add new descriptive attribute ``unit`` to ``bus`` component.

* Automated upload of code coverage reports for pull requests.

**Changes**

* When using iterative LOPF with ``n.ilopf()`` to consider impedance updates of
  reinforced transmission lines, the attributes ``p_nom`` and ``s_nom`` of lines
  and links are reset to their original values after final iteration.

* ``n.snapshots`` are now a property, hence assigning values with
  ``n.snapshots = values`` is the same as ``n.set_snapshots(values)``.

* Remove deprecated function ``geo.area_from_lon_lat_poly``.

**Deprecations**

* The function ``geo.area_from_lon_lat_poly()`` was deprecated and will be removed in v0.19.

* The deprecated argument ``csv_folder_name`` in ``pypsa.Network`` was removed.

* The deprecated column names ``source``, ``dispatch``, ``p_max_pu_fixed``,
  ``p_min_pu_fixed`` for the class ``Generator``, ``current_type`` for the class
  ``Bus`` and ``s_nom`` for the class ``Link`` were removed.

**Bugs and Compatibility**

* Added support for ``pandas`` version 1.3.

* Adjust log file creation for CPLEX version 12.10 and higher.

* ``n.snapshot_weightings`` is no longer copied for ``n.copy(with_time=False)``.

* Bugfix in ``n.ilopf()`` where previously all links were fixed in the final
  iteration when it should only be the HVDC links.

* Fix setting ``margin`` and ``boundaries`` when plotting a network with  ``geomap=False``.

Special thanks for this release to Lisa Zeyen (@lisazeyen) for implementing the
multi-horizon investment in PyPSA and to Fabian Hofmann (@FabianHofmann) for
thoroughly reviewing it and adding the example notebooks to the documentation.


## [**v0.17.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.17.1) <small>15th July 2020</small> { id="v0.17.1" }

This release contains bug fixes and extensions to the features for optimization when not using Pyomo.

* N-1 security-constrained linear optimal power flow is now also supported without pyomo by running ``network.sclopf(pyomo=False)``.

* Added support for the FICO Xpress commercial solver for optimization without pyomo, i.e. ``pyomo=False``.

* There was a bug in the LOPF with ``pyomo=False`` whereby if some Links
  were defined with multiple outputs (i.e. bus2, bus3, etc. were
  defined), but there remained some Links without multiple outputs
  (bus2, bus3, etc. set to ``""``), then the Links without multiple
  outputs were assigned erroneous non-zero values for p2, p3, etc. in
  the LOPF with ``pyomo=False``. Now p2, p3, etc. revert to the default
  value for Links where bus2, bus3, etc. are not defined, just like
  for the LOPF with ``pyomo=True``.

* Handle double-asterisk prefix in ``solution_fn`` when solving ``n.lopf(pyomo=False)`` using CBC.

* When solving ``n.lopf(pyomo=False, store_basis=True, solver_name="cplex")`` an error raised by trying to store a non-existing basis is caught.

* Add compatibility for Pyomo 5.7. This is also the new minimum requirement.

* Fixed bug when saving dual variables of the line volume limit. Now using dual from the second last iteration in ``pypsa.linopf``,
  because last iteration returns NaN (no optimisation of line capacities in final iteration).

* Added tracking of iterations of global constraints in the optimisation.

* When solving ``n.lopf(pyomo=False)``, PyPSA now constrains the dispatch variables for non extendable components with actual constraints, not with standard variable bounds. This allows retrieving shadow prices for all dispatch variables when running ``n.lopf(pyomo=False, keep_shadowprices=True)``.

* Can now cluster lines with different static ``s_max_pu`` values. Time-varying ``s_max_pu`` are not supported in clustering.

* Improved handling of optional dependencies for network clustering functionalities (``sklearn`` and ``community``).

Thanks to Pietro Belotti from FICO for adding the Xpress support, to Fabian Neumann (KIT) and Fabian Hofmann (FIAS) for all their
hard work on this release, and to all those who fixed bugs and reported issues.

## [**v0.17.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.17.0) <small>23rd March 2020</small> { id="v0.17.0" }

This release contains some minor breaking changes to plotting, some
new features and bug fixes.


* For plotting geographical features ``basemap`` is not supported anymore.  Please use ``cartopy`` instead.
* Changes in the plotting functions ``n.plot()`` and ``n.iplot()`` include some **breaking changes**:

    * A set of new arguments were introduced to separate style parameters of the different branch components:  ``link_colors``, ``link_widths``, ``transformer_colors``, ``transformer_widths``, ``link_cmap``, ``transformer_cmap``
    * ``line_widths``, ``line_colors``, and ``line_cmap`` now only apply for lines and can no longer be used for other branch types (links and transformers). Passing a pandas.Series with a pandas.MultiIndex will raise an error.
    * Additionally, the function `n.iplot()` has new arguments ``line_text``, ``link_text``, ``transformer_text`` to configure the text displayed when hovering over a branch component.
    * The function ``directed_flow()`` now takes only a pandas.Series with single pandas.Index.
    * The argument ``bus_colorscale`` in ``n.iplot()`` was renamed to ``bus_cmap``.
    * The default colours changed.

* If non-standard output fields in the time-dependent ``network.components_t`` (e.g. ``network.links_t.p2`` when there are multi-links) were exported, then PyPSA will now also import them automatically without requiring the use of the ``override_component_attrs`` argument.
* Deep copies of networks can now be created with a subset of
  snapshots, e.g. ``network.copy(snapshots=network.snapshots[:2])``.
* When using the ``pyomo=False`` formulation of the LOPF (``network.lopf(pyomo=False)``):

    * It is now possible to alter the objective function.
      Terms can be added to the objective via ``extra_functionality``
      using the function `pypsa.linopt.write_objective`.
      When a pure custom objective function needs to be declared,
      one can set ``skip_objective=True``.
      In this case, only terms defined through ``extra_functionality``
      will be considered in the objective function.
    * Shadow prices of capacity bounds for non-extendable passive branches
      are parsed (similar to the ``pyomo=True`` setting)
    * Fixed `pypsa.linopf.define_kirchhoff_constraints` to handle
      exclusively radial network topologies.
    * CPLEX is now supported as an additional solver option. Enable it by installing the [cplex](https://pypi.org/project/cplex/) package (e.g. via ``pip install cplex`` or ``conda install -c ibmdecisionoptimization cplex``) and setting ``solver_name='cplex'``

* When plotting, ``bus_sizes`` are now consistent when they have a ``pandas.MultiIndex``
  or a ``pandas.Index``. The default is changed to ``bus_sizes=0.01`` because the bus
  sizes now relate to the axis values.
* When plotting, ``bus_alpha`` can now be used to add an alpha channel
  which controls the opacity of the bus markers.
* The argument ``bus_colors`` can a now also be a pandas.Series.
* The ``carrier`` component has two new columns 'color' and 'nice_name'.
  The color column is used by the plotting function if ``bus_sizes`` is
  a pandas.Series with a MultiIndex and ``bus_colors`` is not explicitly defined.
* The function `pypsa.linopf.ilopf` can now track the intermediate branch capacities
  and objective values for each iteration using the ``track_iterations`` keyword.
* Fixed unit commitment:

    * when ``min_up_time`` of committable generators exceeds the length of snapshots.
    * when network does not feature any extendable generators.

* Fixed import from pandapower for transformers not based on standard types.
* The various Jupyter Notebook examples are now available on the [binder](https://mybinder.org/) platform. This allows new users to interactively run and explore the examples without the need of installing anything on their computers.
* Minor adjustments for compatibility with pandas v1.0.0.
* After optimizing, the network has now an additional attribute ``objective_constant`` which reflects the capital cost of already existing infrastructure in the network referring to ``p_nom`` and ``s_nom`` values.

Thanks to Fabian Hofmann (FIAS) and Fabian Neumann (KIT) for all their
hard work on this release, and to all those who reported issues.


## [**v0.16.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.16.1) <small>10th January 2020</small> { id="v0.16.1" }

This release contains a few minor bux fixes from the introduction of
nomopyomo in the previous release, as well as a few minor features.

* When using the ``nomopyomo`` formulation of the LOPF with
  ``network.lopf(pyomo=False)``, PyPSA was not correcting the bus
  marginal prices by dividing by the ``network.snapshot_weightings``, as is done
  in the ``pyomo`` formulation. This correction is now applied in the
  ``nomopyomo`` formulation to be consistent with the ``pyomo``
  formulation. (The reason this correction is applied is so that the
  prices have a clear currency/MWh definition regardless of the
  snapshot weightings. It also makes them stay roughly the same when
  snapshots are aggregated: e.g. if hourly simulations are sampled
  every n-hours, and the snapshot weighting is n.)
* The ``status, termination_condition`` that the ``network.lopf`` returns
  is now consistent between the ``nomopyomo`` and ``pyomo``
  formulations. The possible return values are documented in the LOPF
  docstring, see also the [LOPF documentation
 ](https://docs.pypsa.org/en/latest/user-guide/optimal-power-flow.html#pypsa.Network.lopf).
  Furthermore in the ``nomopyomo`` formulation, the solution is still
  returned when gurobi finds a suboptimal solution, since this
  solution is usually close to optimal. In this case the LOPF returns
  a ``status`` of ``warning`` and a ``termination_condition`` of
  ``suboptimal``.
* For plotting with ``network.plot()`` you can override the bus
  coordinates by passing it a ``layouter`` function from ``networkx``. See
  the docstring for more information. This is particularly useful for
  networks with no defined coordinates.
* For plotting with ``network.iplot()`` a background from [mapbox
 ](https://www.mapbox.com/) can now be integrated.

Please note that we are still aware of one implementation difference
between ``nomopyomo`` and ``pyomo``, namely that ``nomopyomo`` doesn't read
out shadow prices for non-extendable branches, see the `github issue
<https://github.com/PyPSA/PyPSA/issues/119>`_.


## [**v0.16.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.16.0) <small>20th December 2019</small> { id="v0.16.0" }

This release contains major new features. It is also the first release
to drop support for Python 2.7. Only Python 3.6 and 3.7 are supported
going forward. Python 3.8 will be supported as soon as the gurobipy
package in conda is updated.

* A new version of the linear optimal power flow (LOPF) has been
  introduced that uses a custom optimization framework rather than
  Pyomo. The new framework, based on [nomoypomo
 ](https://github.com/PyPSA/nomopyomo), uses barely any memory and
  is much faster than Pyomo. As a result the total memory usage of
  PyPSA processing and gurobi is less than a third what it is with
  Pyomo for large problems with millions of variables that take
  several gigabytes of memory (see this [graphical comparison
 ](https://github.com/PyPSA/PyPSA/pull/99)
  for a large network optimization). The new framework is not enabled
  by default. To enable it, use ``network.lopf(pyomo=False)``. Almost
  all features of the regular ``network.lopf`` are implemented with
  the exception of minimum down/up time and start up/shut down costs
  for unit commitment. If you use the ``extra_functionality`` argument
  for ``network.lopf`` you will need to update your code for the new
  syntax. There is [documentation
 ](https://docs.pypsa.org/en/latest/user-guide/optimal-power-flow.html#pyomo-is-set-to-false)
  for the new syntax as well as a [Jupyter notebook of examples
 ](https://github.com/PyPSA/PyPSA/blob/master/examples/lopf_with_pyomo_False.ipynb).

* Distributed active power slack is now implemented for the full
  non-linear power flow. If you pass ``network.pf()`` the argument
  ``distribute_slack=True``, it will distribute the slack power across
  generators proportional to generator dispatch by default, or
  according to the distribution scheme provided in the argument
  ``slack_weights``. If ``distribute_slack=False`` only the slack
  generator takes up the slack. There is further [documentation
 ](https://docs.pypsa.org/en/latest/user-guide/power-flow.html#full-non-linear-power-flow)_.

* Unit testing is now performed on all of GNU/Linux, Windows and MacOS.

* NB: You may need to update your version of the package ``six``.

Special thanks for this release to Fabian Hofmann for implementing the
nomopyomo framework in PyPSA and Fabian Neumann for providing the
customizable distributed slack.


## [**v0.15.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.15.0) <small>8th November 2019</small> { id="v0.15.0" }

This release contains new improvements and bug fixes.

* The unit commitment (UC) has been revamped to take account of
  constraints at the beginning and end of the simulated ``snapshots``
  better. This is particularly useful for rolling horizon UC. UC now
  accounts for up-time and down-time in the periods before the
  ``snapshots``. The generator attribute ``initial_status`` has been
  replaced with two attributes ``up_time_before`` and
  ``down_time_before`` to give information about the status before
  ``network.snapshots``. At the end of the simulated ``snapshots``, minimum
  up-times and down-times are also enforced. Ramping constraints also
  look before the simulation at previous results, if there are
  any. See the [unit commitment documentation
 ](https://docs.pypsa.org/en/latest/user-guide/optimal-power-flow.html#generator-unit-commitment-constraints)
  for full details. The [UC example
 ](https://docs.pypsa.org/en/latest/examples/unit-commitment.html) has been updated
  with a rolling horizon example at the end.
* Documentation is now available on [readthedocs
 ](https://docs.pypsa.org/), with information about functions
  pulled from the docstrings.
* The dependency on cartopy is now an optional extra.
* PyPSA now works with pandas 0.25 and above, and networkx above 2.3.
* A bug was fixed that broke the Security-Constrained Linear Optimal
  Power Flow (SCLOPF) constraints with extendable lines.
* Network plotting can now plot arrows to indicate the direction of flow by passing ``network.plot`` an ``flow`` argument.
* The objective sense (``minimize`` or ``maximize``) can now be set (default
  remains ``minimize``).
* The ``network.snapshot_weightings`` is now carried over when the network
  is clustered.
* Various other minor fixes.

We thank colleagues at TERI for assisting with testing the new unit
commitment code, Clara Büttner for finding the SCLOPF bug, and all
others who contributed issues and pull requests.


## [**v0.14.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.14.1) <small>27th May 2019</small> { id="v0.14.1" }

This minor release contains three small bug fixes:

* Documentation parses now correctly on PyPI
* Python 2.7 and 3.6 are automatically tested using Travis
* PyPSA on Python 2.7 was fixed

This will also be the first release to be available directly from
[conda-forge](https://conda-forge.org/).

## [**v0.14.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.14.0) <small>15th May 2019</small> { id="v0.14.0" }

This release contains a new feature and bug fixes.

* Network plotting can now use the mapping library [cartopy
 ](https://scitools.org.uk/cartopy/) as well as [basemap
 ](https://matplotlib.org/basemap/), which was used in previous
  versions of PyPSA. The basemap developers will be phasing out
  basemap over the next few years in favour of cartopy (see their
  [end-of-life announcement
 ](https://matplotlib.org/basemap/users/intro.html#cartopy-new-management-and-eol-announcement)). PyPSA
  now defaults to cartopy unless you tell it explicitly to use
  basemap. Otherwise the plotting interface is the same as in previous
  versions.
* Optimisation now works with the newest version of Pyomo 5.6.2 (there
  was a Pyomo update that affected the opt.py expression for building
  linear sums).
* A critical bug in the networkclustering sub-library has been fixed
  which was preventing the capital_cost parameter of conventional
  generators being handled correctly when networks are aggregated.
* Network.consistency_check() now only prints necessary columns when
  reporting NaN values.
* Import from [pandapower](https://www.pandapower.org/)_ networks has
  been updated to pandapower 2.0 and to include non-standard lines and
  transformers.

We thank Fons van der Plas and Fabian Hofmann for helping with the
cartopy interface, Chloe Syranidis for pointing out the problem with
the Pyomo 5.6.2 update, Hailiang Liu for the consistency check update
and Christian Brosig for the pandapower updates.

## [**v0.13.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.13.2) <small>10th January 2019</small> { id="v0.13.2" }

This minor release contains small new features and fixes.

* Optimisation now works with Pyomo >= 5.6 (there was a Pyomo update
  that affected the opt.py LConstraint object).
* New functional argument can be passed to Network.lopf:
  extra_postprocessing(network,snapshots,duals), which is called after
  solving and results are extracted. It can be used to get the values
  of shadow prices for constraints that are not normally extracted by
  PyPSA.
* In the lopf kirchhoff formulation, the cycle constraint is rescaled
  by a factor 1e5, which improves the numerical stability of the
  interior point algorithm (since the coefficients in the constraint
  matrix were very small).
* Updates and fixes to networkclustering, io, plot.

We thank Soner Candas of TUM for reporting the problem with the most
recent version of Pyomo and providing the fix.


## [**v0.13.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.13.1) <small>27th March 2018</small> { id="v0.13.1" }

This release contains bug fixes for the new features introduced in
0.13.0.

* Export network to netCDF file bug fixed (components that were all
  standard except their name were ignored).
* Import/export network to HDF5 file bug fixed and now works with more
  than 1000 columns; HDF5 format is no longer deprecated.
* When networks are copied or sliced, overridden components
  (introduced in 0.13.0) are also copied.
* Sundry other small fixes.

We thank Tim Kittel for pointing out the first and second bugs. We
thank Kostas Syranidis for not only pointing out the third issue with
copying overridden components, but also submitting a fix as a pull
request.

For this release we acknowledge funding to Tom Brown from the
[RE-INVEST project](http://www.reinvestproject.eu/).



## [**v0.13.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.13.0) <small>25th January 2018</small> { id="v0.13.0" }

This release contains new features aimed at coupling power networks to
other energy sectors, fixes for library dependencies and some minor
internal API changes.

* If you want to define your own components and override the standard
  functionality of PyPSA, you can now override the standard components
  by passing pypsa.Network() the arguments ``override_components`` and
  ``override_component_attrs``, see the section on
  [custom components](user-guide/components.md). There are examples for defining new
  components in the git repository in ``examples/new_components/``,
  including an example of overriding ``network.lopf()`` for
  functionality for combined-heat-and-power (CHP) plants.
* The ``Link`` component can now be defined with multiple outputs in
  fixed ratio to the power in the single input by defining new columns
  ``bus2``, ``bus3``, etc. (``bus`` followed by an integer) in
  ``network.links`` along with associated columns for the efficiencies
  ``efficiency2``, ``efficiency3``, etc. The different outputs are
  then proportional to the input according to the efficiency; see
  the [Link component documentation](user-guide/components/links.md) and
  the [LOPF documentation](user-guide/network-optimization.md) and the [example of a CHP with a fixed power-heat
  ratio](https://docs.pypsa.org/en/latest/examples/chp-fixed-heat-power-ratio.html).
* Networks can now be exported to and imported from netCDF files with
  ``network.export_to_netcdf()`` and
  ``network.import_from_netcdf()``. This is faster than using CSV
  files and the files take up less space. Import and export with HDF5
  files, introduced in v0.12.0, is now deprecated.
* The export and import code has been refactored to be more general
  and abstract. This does not affect the API.
* The internally-used sets such as ``pypsa.components.all_components``
  and ``pypsa.components.one_port_components`` have been moved from
  ``pypsa.components`` to ``network``, i.e. ``network.all_components``
  and ``network.one_port_components``, since these sets may change
  from network to network.
* For linear power flow, PyPSA now pre-calculates the effective per
  unit reactance ``x_pu_eff`` for AC lines to take account of the
  transformer tap ratio, rather than doing it on the fly; this makes
  some code faster, particularly the kirchhoff formulation of the
  LOPF.
* PyPSA is now compatible with networkx 2.0 and 2.1.
* PyPSA now requires Pyomo version greater than 5.3.
* PyPSA now uses the [Travis CI](https://travis-ci.org/PyPSA/PyPSA)
  continuous integration service to test every commit in the [PyPSA
  GitHub repository](https://github.com/PyPSA/PyPSA). This will
  allow us to catch library dependency issues faster.

We thank Russell Smith of Edison Energy for the pull request for the
effective reactance that sped up the LOPF code and Tom Edwards for
pointing out the Pyomo version dependency issue.

For this release we also acknowledge funding to Tom Brown from the
[RE-INVEST project](http://www.reinvestproject.eu/).




## [**v0.12.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.12.0) <small>30th November 2017</small> { id="v0.12.0" }

This release contains new features and bug fixes.

* Support for Pyomo's persistent solver interface, so if you're making
  small changes to an optimisation model (e.g. tweaking a parameter),
  you don't have to rebuild the model every time. To enable this,
  ``network_lopf`` has been internally split into ``build_model``,
  ``prepare_solver`` and ``solve`` to allow more fine-grained control of the
  solving steps.  Currently the new Pyomo PersistentSolver interface
  is not in the main Pyomo branch, see
  [#223](https://github.com/Pyomo/pyomo/pull/223); you can obtain it with
  ``pip install git+https://github.com/Pyomo/pyomo@persistent_interfaces``
* Lines and transformers (i.e. passive branches) have a new attribute
  ``s_max_pu`` to restrict the flow in the OPF, just like ``p_max_pu``
  for generators and links. It works by restricting the absolute value
  of the flow per unit of the nominal rating ``abs(flow) <=
  s_max_pu*s_nom``. For lines this can represent an n-1 contingency
  factor or it can be time-varying to represent weather-dependent
  dynamic line rating.
* The ``marginal_cost`` attribute of generators, storage units, stores
  and links can now be time dependent.
* When initialising the Network object, i.e. ``network =
  pypsa.Network()``, the first keyword argument is now ``import_name``
  instead of ``csv_folder_name``. With ``import_name`` PyPSA
  recognises whether it is a CSV folder or an HDF5 file based on the
  file name ending and deals with it appropriately. Example usage:
  ``nw1 = pypsa.Network("my_store.h5")`` and ``nw2 =
  pypsa.Network("/my/folder")``. The keyword argument
  ``csv_folder_name`` is still there but is deprecated.
* The value ``network.objective`` is now read from the Pyomo results
  attribute ``Upper Bound`` instead of ``Lower Bound``. This is
  because for MILP problems under certain circumstances CPLEX records
  the ``Lower bound`` as the relaxed value. ``Upper bound`` is correctly
  recorded as the integer objective value.
* Bug fix due to changes in pandas 0.21.0: A bug affecting various
  places in the code, including causing ``network.lopf`` to fail with
  GLPK, is fixed. This is because in pandas 0.21.0 the sum of an empty
  Series/DataFrame returns NaN, whereas before it returned zero. This
  is a subtle bug; we hope we've fixed all instances of it, but get in
  touch if you notice NaNs creeping in where they shouldn't be. All
  our tests run fine.
* Bug fix due to changes in scipy 1.0.0: For the new version of scipy,
  ``csgraph`` has to be imported explicit.
* Bug fix: A bug whereby logging level was not always correctly being
  seen by the OPF results printout is fixed.
* Bug fix: The storage unit spillage had a bug in the LOPF, whereby it
  was not respecting ``network.snapshot_weightings`` properly.

We thank René Garcia Rosas, João Gorenstein Dedecca, Marko Kolenc,
Matteo De Felice and Florian Kühnlenz for promptly notifying us about
issues.


## [**v0.11.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.11.0) <small>21st October 2017</small> { id="v0.11.0" }

This release contains new features but no changes to existing APIs.

* There is a new function ``network.iplot()`` which creates an
  interactive plot in Jupyter notebooks using the [plotly
 ](https://plot.ly/python/) library. This reveals bus and branch
  properties when the mouse hovers over them and allows users to
  easily zoom in and out on the network. See the (sparse) documentation
  [Plotting documentation](api/networks/plot.md).
* There is a new function ``network.madd()`` for adding multiple new
  components to the network. This is significantly faster than
  repeatedly calling ``network.add()`` and uses the functions
  ``network.import_components_from_dataframe()`` and
  ``network.import_series_from_dataframe()`` internally.
* There are new functions ``network.export_to_hdf5()`` and
  ``network.import_from_hdf5()`` for exporting and importing networks
  as single files in the [Hierarchical Data Format
 ](https://en.wikipedia.org/wiki/Hierarchical_Data_Format).
* In the ``network.lopf()`` function the KKT shadow prices of the
  branch limit constraints are now outputted as series called
  ``mu_lower`` and ``mu_upper``.

We thank Bryn Pickering for introducing us to `plotly
<https://plot.ly/python/>`_ and helping to `hack together
<https://forum.openmod-initiative.org/t/breakout-group-on-visualising-networks-with-plotly/>`_
the first working prototype using PyPSA.


## [**v0.10.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.10.0) <small>7th August 2017</small> { id="v0.10.0" }

This release contains some minor new features and a few minor but
important API changes.

* There is a new component [GlobalConstraint](user-guide/components/global-constraints.md) for implementing
  constraints that effect many components at once (see also the
  [LOPF global constraints documentation](user-guide/optimization/global-constraints.md)).  Currently only
  constraints related to primary energy (i.e. before conversion with
  losses by generators) are supported, the canonical example being CO2
  emissions for an optimisation period. Other primary-energy-related
  gas emissions also fall into this framework. Other types of global
  constraints will be added in future, e.g. "final energy" (for limits
  on the share of renewable or nuclear electricity after conversion),
  "generation capacity" (for limits on total capacity expansion of
  given carriers) and "transmission capacity" (for limits on the total
  expansion of lines and links). This replaces the ad hoc
  ``network.co2_limit`` attribute. If you were using this, instead of
  ``network.co2_limit = my_cap`` do ``network.add("GlobalConstraint",
  "co2_limit", type="primary_energy",
  carrier_attribute="co2_emissions", sense="<=",
  constant=my_cap)``. The shadow prices of the global constraints
  are automatically saved in ``network.global_constraints.mu``.
* The LOPF output ``network.buses_t.marginal_price`` is now defined
  differently if ``network.snapshot_weightings`` are not 1. Previously
  if the generator at the top of the merit order had ``marginal_cost``
  c and the snapshot weighting was w, the ``marginal_price`` was
  cw. Now it is c, which is more standard. See also
  the [nodal power balance documentation](user-guide/optimization/energy-balance.md).
* ``network.pf()`` now returns a dictionary of pandas DataFrames, each
  indexed by snapshots and sub-networks. ``converged`` is a table of
  booleans indicating whether the power flow has converged; ``error``
  gives the deviation of the non-linear solution; ``n_iter`` the
  number of iterations required to achieve the tolerance.
* ``network.consistency_check()`` now includes checking for
  potentially infeasible values in ``generator.p_{min,max}_pu``.
* The PyPSA version number is now saved in
  ``network.pypsa_version``. In future versions of PyPSA this
  information will be used to upgrade data to the latest version of
  PyPSA.
* ``network.sclopf()`` has an ``extra_functionality`` argument that
  behaves like that for ``network.lopf()``.
* Component attributes which are strings are now better handled on
  import and in the consistency checking.
* There is a new [generation investment screening curve example
 ](https://docs.pypsa.org/en/latest/examples/generation-investment-screening-curve.html)
  showing the long-term equilibrium of generation investment for a
  given load profile and comparing it to a screening curve
  analysis.
* There is a new [logging example
 ](https://docs.pypsa.org/en/latest/examples/logging-demo.html) that demonstrates
  how to control the level of logging that PyPSA reports back,
  e.g. error/warning/info/debug messages.
* Sundry other bug fixes and improvements.
* All examples have been updated appropriately.


Thanks to Nis Martensen for contributing the return values of
``network.pf()`` and Konstantinos Syranidis for contributing the
improved ``network.consistency_check()``.



## [**v0.9.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.9.0) <small>29th April 2017</small> { id="v0.9.0" }

This release mostly contains new features with a few minor API
changes.

* Unit commitment as a MILP problem is now available for generators in
  the Linear Optimal Power Flow (LOPF). If you set ``committable ==
  True`` for the generator, an addition binary online/offline status
  is created. Minimum part loads, minimum up times, minimum down
  times, start up costs and shut down costs are implemented. See the
  [unit commitment documentation](user-guide/optimization/unit-commitment.md) and the [unit commitment
  example](https://docs.pypsa.org/en/latest/examples/unit-commitment.html). Note
  that a generator cannot currently have both unit commitment and
  capacity expansion optimisation.
* Generator ramping limits have also been implemented for all
  generators. See the [ramping limits documentation](user-guide/optimization/unit-commitment.md) and the [unit
  commitment example](https://docs.pypsa.org/en/latest/examples/unit-commitment.html).
* Different mathematically-equivalent formulations for the Linear
  Optimal Power Flow (LOPF) are now documented
  and the arXiv preprint paper [Linear Optimal Power Flow Using Cycle
  Flows](https://arxiv.org/abs/1704.01881). The new formulations can
  solve up to 20 times faster than the standard angle-based
  formulation.
* You can pass the ``network.lopf`` function the ``solver_io``
  argument for pyomo.
* There are some improvements to network clustering and graphing.
* API change: The attribute ``network.now`` has been removed since it
  was unnecessary. Now, if you do not pass a ``snapshots`` argument to
  network.pf() or network.lpf(), these functions will default to
  ``network.snapshots`` rather than ``network.now``.
* API change: When reading in network data from CSV files, PyPSA will
  parse snapshot dates as proper datetimes rather than text strings.


João Gorenstein Dedecca has also implemented a MILP version of the
transmission expansion, see
<https://github.com/jdedecca/MILP_PyPSA>, which properly takes
account of the impedance with a disjunctive relaxation. This will be
pulled into the main PyPSA code base soon.


## [**v0.8.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.8.0) <small>25th January 2017</small> { id="v0.8.0" }

This is a major release which contains important new features and
changes to the internal API.

* Standard types are now available for lines and transformers so that
  you do not have to calculate the electrical parameters yourself. For
  lines you just need to specify the type and the length, see
  the [line types documentation](user-guide/components/line-types.md). For transformers you just need to specify the
  type, see the [transformer types documentation](user-guide/components/transformer-types.md). The implementation of PyPSA's
  standard types is based on [pandapower's standard types](https://pandapower.readthedocs.io/en/latest/std_types/basic.html). The
  old interface of specifying r, x, b and g manually is still available.
* The transformer model has been substantially overhauled, see
  the [transformer model documentation](user-guide/components/transformers.md). The equivalent model now defaults to the
  more accurate T model rather than the PI model, which you can control
  by setting the attribute ``model``. Discrete tap steps are implemented
  for transformers with types. The tap changer can be defined on the
  primary side or the secondary side. In the PF there was a sign error in the implementation of the transformer
  ``phase_shift``, which has now been fixed. In the LPF and LOPF angle formulation the ``phase_shift`` has now been
  implemented consistently. See the new [transformer example](https://docs.pypsa.org/en/latest/examples/transformer_example.html).
* There is now a rudimentary import function for pandapower networks,
  but it doesn't yet work with all switches and 3-winding
  transformers.
* The object interface for components has been completely
  removed. Objects for each component are no longer stored in
  e.g. ``network.lines["obj"]`` and the descriptor
  interface for components is gone. You can only access component
  attributes through the dataframes, e.g. ``network.lines``.
* Component attributes are now defined in CSV files in
  ``pypsa/data/component_attrs/``. You can access these CSVs in the code
  via the dictionary ``network.components``,
  e.g. ``network.components["Line"]"defaults"]`` will show a pandas
  DataFrame with all attributes and their types, defaults, units and
  descriptions.  These CSVs are also sourced for the documentation in
  the [Components documentation](user-guide/components.md), so the documentation will always be up-to-date.
* All examples have been updated appropriately.




## [**v0.7.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.7.1) <small>26th November 2016</small> { id="v0.7.1" }

This release contains bug fixes, a minor new feature and more
warnings.

* The unix-only library ``resource`` is no longer imported by default,
  which was causing errors for Windows users.
* Bugs in the setting and getting of time-varying attributes for the
  object interface have been fixed.
* The ``Link`` attribute ``efficiency`` can now be make time-varying
  so that e.g. heat pump Coefficient of Performance (COP) can change
  over time due to ambient temperature variations (see the [heat pump
  example
 ](https://docs.pypsa.org/en/latest/examples/power-to-heat-water-tank.html)).
* ``network.snapshots`` is now cast to a ``pandas.Index``.
* There are new warnings, including when you attach components to
  non-existent buses.


Thanks to Marius Vespermann for promptly pointing out the ``resource``
bug.





## [**v0.7.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.7.0) <small>20th November 2016</small> { id="v0.7.0" }

This is a major release which contains changes to the API,
particularly regarding time-varying component attributes.

* ``network.generators_t`` are no longer pandas.Panels but
  dictionaries of pandas.DataFrames, with variable columns, so that
  you can be flexible about which components have time-varying
  attributes; please read the section on time-varying attributes carefully. Essentially
  you can either set a component attribute e.g. ``p_max_pu`` of
  ``Generator``, to be static by setting it in the DataFrame
  ``network.generators``, or you can let it be time-varying by
  defining a new column labelled by the generator name in the
  DataFrame ``network.generators_t["p_max_pu"]`` as a series, which
  causes the static value in ``network.generators`` for that generator
  to be ignored. The DataFrame ``network.generators_t["p_max_pu"]``
  now only includes columns which are specifically defined to be
  time-varying, thus saving memory.
* The following component attributes can now be time-varying:
  ``Link.p_max_pu``, ``Link.p_min_pu``, ``Store.e_max_pu`` and
  ``Store.e_min_pu``. This allows the demand-side management scheme of
  [https://arxiv.org/abs/1401.4121](https://arxiv.org/abs/1401.4121) to be implemented in PyPSA.
* The properties ``dispatch``, ``p_max_pu_fixed`` and
  ``p_min_pu_fixed`` of ``Generator`` and ``StorageUnit`` are now
  removed, because the ability to make ``p_max_pu`` and
  ``p_min_pu`` either static or time-varying removes the need for this
  distinction.
* All messages are sent through the standard Python library
  ``logging``, so you can control the level of messages to be
  e.g. ``debug``, ``info``, ``warning`` or ``error``. All verbose
  switches and print statements have been removed.
* There are now more warnings.
* You can call ``network.consistency_check()`` to make sure all your
  components are well defined; see the [Troubleshooting documentation](user-guide/troubleshooting.md).


All [examples](https://docs.pypsa.org/en/latest/examples-basic.html) have been updated to
accommodate the changes listed below.


## [**v0.6.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.6.2) <small>4th November 2016</small> { id="v0.6.2" }

This release fixes a single library dependency issue:

* pf: A single line has been fixed so that it works with new pandas
  versions >= 0.19.0.

We thank Thorben Meiners for promptly pointing out this issue with the
new versions of pandas.


## [**v0.6.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.6.1) <small>25th August 2016</small> { id="v0.6.1" }

This release fixes a single critical bug:

* opf: The latest version of Pyomo (4.4.1) had a bad interaction with
  pandas when a pandas.Index was used to index variables. To fix this,
  the indices are now cast to lists; compatibility with less recent
  versions of Pyomo is also retained.

We thank Joao Gorenstein Dedecca for promptly notifying us of this
bug.



## [**v0.6.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.6.0) <small>23rd August 2016</small> { id="v0.6.0" }

Like the 0.5.0 release, this release contains API changes, which
complete the integration of sector coupling. You may have to update
your old code. Models for Combined Heat and Power (CHP) units, heat
pumps, resistive Power-to-Heat (P2H), Power-to-Gas (P2G), battery
electric vehicles (BEVs) and chained hydro reservoirs can now be built
(see the `sector coupling examples
<https://docs.pypsa.org/en/latest/examples-index/sector-coupling.html>`_). The
refactoring of time-dependent variable handling has been postponed
until the 0.7.0 release. In 0.7.0 the object interface to attributes
may also be removed; see below.

All [examples](https://docs.pypsa.org/en/latest/examples-basic.html) have been updated to
accommodate the changes listed below.

**Sector coupling**

* components, opt: A new ``Store`` component has been introduced which
  stores energy, inheriting the energy carrier from the bus to which
  it is attached. The component is more fundamental than the
  ``StorageUnit``, which is equivalent to a ``Store`` and two ``Link``
  for storing and dispatching. The ``Generator`` is equivalent to a
  ``Store`` with a lossy ``Link``. There is an [example which shows
  the equivalences
 ](https://docs.pypsa.org/en/latest/examples/replace-generator-storage-units-with-store.html).

* components, opt: The ``Source`` component and the ``Generator``
  attribute ``gen.source`` have been renamed ``Carrier`` and
  ``gen.carrier``, to be consistent with the ``bus.carrier``
  attribute. Please update your old code.

* components, opt: The ``Link`` attributes ``link.s_nom*`` have been
  renamed ``link.p_nom*`` to reflect the fact that the link can only
  dispatch active power. Please update your old code.

* components, opt: The ``TransportLink`` and ``Converter`` components,
  which were deprecated in 0.5.0, have been now completely
  removed. Please update your old code to use ``Link`` instead.

**Downgrading object interface**

The intention is to have only the pandas DataFrame interface for
accessing component attributes, to make the code simpler. The
automatic generation of objects with descriptor access to attributes
may be removed altogether.

* examples: Patterns of for loops through ``network.components.obj`` have
  been removed.

* components: The methods on ``Bus`` like ``bus.generators()`` and
  ``bus.loads()`` have been removed.

* components: ``network.add()`` no longer returns the object.

**Other**

* components, opf: Unlimited upper bounds for
  e.g. ``generator.p_nom_max`` or ``line.s_nom_max`` were previous set
  using ``np.nan``; now they are set using ``float("inf")`` which is
  more logical. You may have to update your old code accordingly.

* components: A memory leak whereby references to
  ``component.network`` were not being correctly deleted has been
  fixed.



## [**v0.5.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.5.0) <small>21st July 2016</small> { id="v0.5.0" }

This is a relatively major release with some API changes, primarily
aimed at allowing coupling with other energy carriers (heat, gas,
etc.). The specification for a change and refactoring to the handling
of time series has also been prepared (see the section on time-varying attributes), which will
be implemented in the next major release v0.6.0 in the late
summer of 2016.

An example of the coupling between electric and heating sectors can be
found in the GitHub repository at
``pypsa/examples/coupling-with-heating/`` and at
<https://docs.pypsa.org/en/latest/examples/lopf-with-heating.html>.


* components: To allow other energy carriers, the attribute
  ``current_type`` fur buses and sub-neworks (sub-networks inherit the
  attribute from their buses) has been replaced by ``carrier`` which
  can take generic string values (such as "heat" or "gas"). The values
  "DC" and "AC" have a special meaning and PyPSA will treat lines and
  transformers within these sub-networks according to the load flow
  equations. Other carriers can only have single buses in sub-networks
  connected by passive branches (since they have no load flow).

* components: A new component for a controllable directed link
  ``Link`` has been introduced; ``TransportLink`` and ``Converter``
  are now *deprecated* and will be removed soon in an 0.6.x
  release. Please move your code over now. See
  the [controllable link documentation](user-guide/components/links.md) for more details and a description of how
  to update your code to work with the new ``Link`` component. All the
  examples in the GitHub repository in ``pypsa/examples/`` have been
  updated to us the ``Link``.

* graph: A new sub-module ``pypsa.graph`` has been introduced to
  replace most of the networkx functionality with scipy.sparse
  methods, which are more performant the pure python methods of
  networkx. The discovery of network connected components is now
  significantly faster.

* io: The function ``network.export_to_csv_folder()`` has been
  rewritten to only export non-default values of static and series
  component attributes. Static and series attributes of all components
  are not exported if they are default values.  The functionality to
  selectively export series has been removed from the export function,
  because it was clumsy and hard to use.


* plot: Plotting networks is now more performant (using matplotlib
  LineCollections) and allows generic branches to be plotted, not just
  lines.

* test: Unit testing for Security-Constrained Linear Optimal Power
  Flow (SCLOPF) has been introduced.


## [**v0.4.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.4.2) <small>17th June 2016</small> { id="v0.4.2" }

This release improved the non-linear power flow performance and
included other small refactorings:

* pf: The non-linear power flow ``network.pf()`` now accepts a list of
  snapshots ``network.pf(snapshots)`` and has been refactored to be much
  more performant.
* pf: Neither ``network.pf()`` nor ``network.lpf()`` accept the
  ``now`` argument anymore - for the power flow on a specific
  snapshot, either set ``network.now`` or pass the snapshot as an
  argument.
* descriptors: The code has been refactored and unified for each
  simple descriptor.
* opt: Constraints now accept both an upper and lower bound with
  ``><``.
* opf: Sub-optimal solutions can also be read out of pyomo.


## [**v0.4.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.4.1) <small>3rd April 2016</small> { id="v0.4.1" }

This was mostly a bug-fixing and unit-testing release:

* pf: A bug was fixed in the full non-linear power flow, whereby the
  reactive power output of PV generators was not being set correctly.
* io: When importing from PYPOWER ppc, the generators, lines,
  transformers and shunt impedances are given names like G1, G2, ...,
  L1, T1, S1, to help distinguish them. This change was introduced
  because the above bug was not caught by the unit-testing because the
  generators were named after the buses.
* opf: A Python 3 dict.keys() list/iterator bug was fixed for the
  spillage.
* test: Unit-testing for the pf and opf with inflow was improved to
  catch bugs better.

We thank Joao Gorenstein Dedecca for a bug fix.


## [**v0.4.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.4.0) <small>21st March 2016</small> { id="v0.4.0" }

Additional features:

* New module ``pypsa.contingency`` for contingency analysis and
  security-constrained LOPF
* New module ``pypsa.geo`` for basic manipulation of geographic data
  (distances and areas)
* Re-formulation of LOPF to improve optimisation solving time
* New objects pypsa.opt.LExpression and pypsa.opt.LConstraint to make
  the bypassing of pyomo for linear problem construction easier to use
* Deep copying of networks with ``network.copy()`` (i.e. all
  components, time series and network attributes are copied)
* Stricter requirements for PyPI (e.g. pandas must be at least version
  0.17.1 to get all the new features)
* Updated SciGRID-based model of Germany
* Various small bug fixes

We thank Steffen Schroedter, Bjoern Laemmerzahl and Joao Gorenstein
Dedecca for comments and bug fixes.


## [**v0.3.3**](https://github.com/PyPSA/PyPSA/releases/tag/v0.3.3) <small>29th February 2016</small> { id="v0.3.3" }

Additional features:

* ``network.lpf`` can be called on an iterable of ``snapshots``
  i.e. ``network.lpf(snapshots)``, which is more performant that
  calling ``network.lpf`` on each snapshot separately.
* Bug fix on import/export of transformers and shunt impedances (which
  were left out before).
* Refactoring of some internal code.
* Better network clustering.


## [**v0.3.2**](https://github.com/PyPSA/PyPSA/releases/tag/v0.3.2) <small>17th February 2016</small> { id="v0.3.2" }

In this release some minor API changes were made:

* The Newton-Raphson tolerance ``network.nr_x_tol`` was moved to being
  an argument of the function ``network.pf(x_tol=1e-6)`` instead. This
  makes more sense and is then available in the docstring of
  ``network.pf``.
* Following similar reasoning ``network.opf_keep_files`` was moved to
  being an argument of the function
  ``network.lopf(keep_files=False)``.


## [**v0.3.1**](https://github.com/PyPSA/PyPSA/releases/tag/v0.3.1) <small>7th February 2016</small> { id="v0.3.1" }

In this release some minor API changes were made:


* Optimised capacities of generators/storage units and branches are
  now written to p_nom_opt and s_nom_opt respectively, instead of
  over-writing p_nom and s_nom
* The p_max/min limits of controllable branches are now p_max/min_pu
  per unit of s_nom, for consistency with generation and to allow
  unidirectional HVDCs / transport links for the capacity
  optimisation.
* network.remove() and io.import_series_from_dataframe() both take as
  argument class_name instead of list_name or the object - this is now
  fully consistent with network.add("Line","my line x").
* The booleans network.topology_determined and
  network.dependent_values_calculated have been totally removed - this
  was causing unexpected behaviour. Instead, to avoid repeated
  unnecessary calculations, the expert user can call functions with
  skip_pre=True.



## [**v0.3.0**](https://github.com/PyPSA/PyPSA/releases/tag/v0.3.0) <small>27th January 2016</small> { id="v0.3.0" }

In this release the pandas.Panel interface for time-dependent
variables was introduced. This replaced the manual attachment of
pandas.DataFrames per time-dependent variable as attributes of the
main component pandas.DataFrame.

## Release process

- Update ``docs/release-notes.md``
    - Check if all major changes are documented
    - Link PR's with badge (e.g. <!-- md:pr 1 -->)
- You don't need to update the version number anywhere, this is done automatically.
- Commit: ``git commit -m 'prepare release `vx.x.x`'``
- Add tag: ``git tag vx.x.x``
- Direct push on master: ``git push upstream master``
- Push tag: ``git push upstream vx.x.x``
- The upload to [PyPI](https://pypi.org/) is automated in the Github Action
  ``deploy.yml``, which is triggered by pushing a tag.
  To upload manually, run ``python setup.py sdist``,
  then ``twine check dist/pypsa-0.x.0.tar.gz`` and
  ``twine upload dist/pypsa-0.x.0.tar.gz``
- The [GitHub release](https://github.com/PyPSA/PyPSA/releases) is also automated in
  the Github Action. Making a GitHub release will also trigger
  [zenodo](https://zenodo.org/) to archive the release with its own DOI.
- To update to conda-forge, check the pull request generated at the
  [feedstock repository](https://github.com/conda-forge/pypsa-feedstock). A PR will be
  generated automatically after a couple of hours by the
  [conda-forge bot](https://github.com/conda-forge/conda-forge.github.io),
  and needs to be merged by a maintainer.
