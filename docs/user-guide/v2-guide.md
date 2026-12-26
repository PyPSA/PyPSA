<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Upgrading to PyPSA v2.0

PyPSA 2.0 removes the features that gave a deprecation warning before. If your code
runs without PyPSA warnings on the latest 1.x release, most of this page does not
concern you. To find the places to change, turn the warnings into errors on 1.x:

``` py
import warnings

for category in (DeprecationWarning, FutureWarning):
    warnings.filterwarnings("error", category=category, module="pypsa")
```

Code that reads or extends `n.model` needs other changes, see
[Migrating Model Code](optimization/migration.md).

## Changed results

* **Objective.** `n.objective` now includes the capital cost of the whole capacity of
  extendable assets. Before, PyPSA subtracted the capital cost of the capacity they
  already have, and stored it in `n.objective_constant`, which is now zero. As before,
  the capital cost of non-extendable assets is not part of the objective. Code that adds up
  `n.objective + n.objective_constant` gets the same result as before. The optimal
  capacities and dispatch do not change. To get the old value, pass
  `n.optimize(include_objective_constant=True)` or set
  `pypsa.options.future.exclude_objective_constant = False`.
* **Ramp limits and minimum times in hours.** `ramp_limit_up`, `ramp_limit_down`,
  `min_up_time`, `min_down_time`, `up_time_before` and `down_time_before` count in hours,
  see [below](#ramp-limits-and-minimum-times). Networks with hourly snapshots keep their
  results.
* **Delays in hours.** The `delay` attributes count hours and keep the energy where
  snapshots differ in length, see [below](#delays).
* **Order of `inds`.** `n.get_switchable_as_dense(..., inds=...)` returns the columns
  in the order of `inds`, keeps duplicates and raises a `KeyError` for an unknown name.
* **Strings.** Imported networks keep the pandas `str` dtype for string columns.
  Before, PyPSA converted them to `object`. Test with `pd.api.types.is_string_dtype`,
  not with `dtype == object`.

## Ramp limits and minimum times

Before, these attributes counted snapshots, whatever their length. Now they count hours,
which PyPSA reads from the `stores` column of `n.snapshot_weightings`. If your snapshots
last `h` hours each, convert the values to keep the old behaviour:

| Attribute | Before | Now |
|---|---|---|
| `ramp_limit_up`, `ramp_limit_down` | per unit and snapshot | per unit and hour: divide by `h` |
| `min_up_time`, `min_down_time` | snapshots | hours: multiply by `h` |
| `up_time_before`, `down_time_before` | snapshots | hours: multiply by `h` |
| `ramp_limit_start_up`, `ramp_limit_shut_down` | per unit | no change |

``` py
h = 3  # hours per snapshot
for c in n.components[["Generator", "Link", "Process"]]:
    c.static[["ramp_limit_up", "ramp_limit_down"]] /= h
    c.static[["min_up_time", "min_down_time", "up_time_before", "down_time_before"]] *= h
```

Divide time-dependent ramp limits, as `n.generators_t.ramp_limit_up`, as well. If the
values were meant per hour from the start, as in most data sources, keep them.

* **Default of `up_time_before`.** It stays 1, which is now one hour. On snapshots longer
  than an hour, a unit with a minimum up time can have to stay on for longer at the start.
* **Scaled weightings.** If you scaled all weightings, as with
  `n.snapshot_weightings *= 8760 / 168`, each snapshot counts as 52 hours and the limits
  hardly bind. Set `n.snapshot_weightings.stores` back to the hours of a snapshot.
  [`n.consistency_check()`][pypsa.Network.consistency_check] warns about it.
* **Investment periods.** With `multi_investment_periods=True`, a minimum up or down time
  ends with its period.

## Delays

The attributes `delay`, `delay0`, `delay1`, ... of links and processes now count hours of
the `stores` column of `n.snapshot_weightings`, instead of the `generators` column.
Networks with equal snapshots and a delay of whole snapshots keep their results.

* **Other delays.** Before, a delay was rounded up to whole snapshots. This created or lost
  energy where snapshots differ in length. Now the energy is split over the snapshots it
  arrives in. To keep the old delay on snapshots of `h` hours, round it up yourself, as
  `np.ceil(n.links.delay / h) * h`.
* **Fractions.** A delay can have decimals, as `delay=0.5`.
* **Efficiency.** With a time-dependent efficiency, `n.links_t.p1` now uses the
  efficiency at arrival, as the energy balance always did.

## Maintenance

`maintenance_duration` counts the hours of the `stores` column of `n.snapshot_weightings`,
instead of the `generators` column. With `multi_investment_periods=True`, a maintenance event ends with its period. If
`n.optimize(snapshots=...)` leaves out snapshots, the hours between count.

## Removed names

### Networks and components

| Removed | Use instead |
|---|---|
| `n.component(name)` | `n.components[name]` |
| `n.iterate_components(names)` | `for c in n.components[list(names)]`, and skip a component with `c.empty` |
| `n.iterate_components()` | `for c in n.components`, and skip a component with `c.empty` |
| `n.df(name)`, `n.static(name)`, `c.df` | `n.components[name].static`, `c.static` |
| `n.pnl(name)`, `n.dynamic(name)`, `c.pnl` | `n.components[name].dynamic`, `c.dynamic` |
| `n.component_attrs`, `c.attrs` | `n.components[name].defaults`, `c.defaults` |
| `n.get_extendable_i(name)`, `n.get_non_extendable_i(name)`, `n.get_committable_i(name)` | `c.extendables`, `c.fixed`, `c.committables` |
| `n.get_active_assets(name)` | `c.get_active_assets()` |
| `c.n_save`, `c.attached` | `c.n` |
| `sub_network.component(name)`, `.df(name)`, `.static(name)`, `.pnl(name)`, `.dynamic(name)` | `sub_network.components[name]` and its `.static`, `.dynamic` |
| `sub_network.generators()`, `sub_network.generators_i()`, the same for other components | `sub_network.components.generators.static` and its `.index` |

### Functions

| Removed | Use instead |
|---|---|
| `pypsa.common.annuity` | [`pypsa.costs.annuity`][] |
| `pypsa.consistency.check_link_delays` | `pypsa.consistency.check_dispatch_delays` |
| `c.get_delay_source_indexer(snapshots, weightings, delay, is_cyclic)` | `c.get_delay_shares(snapshots, delay, is_cyclic)`, which returns a DataFrame with the columns `target`, `source` and `share` |
| `pypsa.descriptors.get_switchable_as_dense`, `get_switchable_as_iter` | the methods of the same name on `n` |
| `pypsa.descriptors.get_extendable_i`, `get_non_extendable_i`, `get_committable_i` | `c.extendables`, `c.fixed`, `c.committables` |
| `pypsa.descriptors.get_active_assets`, `get_activity_mask` | the methods of the same name on `c` |
| `pypsa.descriptors.get_bounds_pu(n, name, sns, index, attr)` | `c.get_bounds_pu(attr)`, which returns two `xarray.DataArray` instead of two DataFrames; select with `.sel(snapshot=sns, name=index)` |
| `pypsa.optimization.common.reindex` | `ds.sel({dim: index}).rename({dim: index.name})` |
| `pypsa.optimization.common.get_strongly_meshed_buses` | `get_bus_counts(n)` and a filter |
| `pypsa.network.power_flow.aggregate_multi_graph` | no replacement |

### Clustering

| Removed | Use instead |
|---|---|
| `n.cluster.busmap_by_*`, `n.cluster.cluster_by_busmap`, `n.cluster.get_clustering_from_busmap` | the same name on `n.cluster.spatial` |
| `n.cluster.cluster_spatially_by_*` | `n.cluster.spatial.cluster_by_*` |
| `n.cluster.temporal.get_resample_result`, `get_downsample_result`, `get_segment_result` | `get_resample_map`, `get_downsample_map`, `get_segment_map`, then `from_snapshot_map` |
| `n.cluster.temporal.get_from_snapshot_map_result` | `from_snapshot_map` |
| argument `solver` of `n.cluster.temporal.segment` | no replacement |

### Statistics and plots

| Removed | Use instead |
|---|---|
| calling `n.statistics.<metric>(comps=..., aggregate_groups=..., aggregate_time=...)` | `components`, `groupby_method`, `groupby_time` |
| `aggregate_across_components=True` | group and sum the result, as `.groupby("carrier").sum()`; for the ratios `market_value` and `capacity_factor`, see below |
| positional arguments after `groupby_method` | pass them by keyword, as `groupby="bus"` |
| `at_port=True`, `at_port=False` | `at_port="all"`, `at_port=0` |
| `kind=...` and `direction=None` of `energy_balance` and `revenue` | `direction="supply"`, `"withdrawal"` or `"both"` |
| `n.statistics.system_cost(groupby_time=False)` | `n.statistics.opex(groupby_time=False)` |
| `n.plot.iplot()` | [`n.plot.explore()`][pypsa.plot.accessor.PlotAccessor.explore] |
| plural map arguments, as `bus_sizes`, `line_colors`, `link_widths`, `geomap_colors` | the singular, as `bus_size`, `line_color`, `link_width`, `geomap_color` |

The interactive statistics plots, as `n.statistics.energy_balance.iplot()`, stay.

A ratio does not add up across components. Sum its two parts first:

``` py
selection = {"components": ["Generator", "Store"], "groupby": "bus_carrier"}
revenue = n.statistics.revenue(**selection)
supply = n.statistics.supply(**selection)
market_value = revenue.groupby("bus_carrier").sum() / supply.groupby("bus_carrier").sum()
```

### Optimization

| Removed | Use instead |
|---|---|
| `n.optimize(transmission_losses=3)` | `transmission_losses={"mode": "tangents", "segments": 3}`, or `True` for the secant method |
| `n.optimize(meshed_thresholds=...)`, `meshed_threshold=...` | drop it, it had no effect; if you keep it, it reaches the solver as an unknown option |
| bus columns `nom_min_<carrier>`, `nom_max_<carrier>` | a [global constraint](optimization/global-constraints.md) of type `tech_capacity_expansion_limit` with `bus` and `carrier_attribute` |
| bus columns `nom_min_<carrier>_<period>`, `nom_max_<carrier>_<period>` | the same, with `investment_period` |
| `pypsa.optimization.optimize.lookup`, `pypsa.optimization.constraints.lookup` | [`n.optimize.spec()`][pypsa.optimization.OptimizationAccessor.spec] |

A bus capacity column becomes a global constraint. The constraint also counts
links, processes, lines and transformers of the carrier that have the bus as `bus0`:

``` py
# before
n.buses.loc["DE", "nom_max_onwind"] = 200e3

# after
n.add(
    "GlobalConstraint",
    "DE onwind limit",
    type="tech_capacity_expansion_limit",
    bus="DE",
    carrier_attribute="onwind",
    sense="<=",
    constant=200e3,
)
```

### Options

| Removed | Use instead |
|---|---|
| `future.string_dtype`, `api.legacy_string_dtype` | drop it, the 2.0 behaviour is the only one |
| `future.inds_order` | drop it, the 2.0 behaviour is the only one |
| `optimization.model_snapshot_index` | drop it, it had no effect |
