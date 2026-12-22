<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Custom Constraints

Custom constraints allow users to tailor optimization problems to specific
requirements or scenarios. Users can model more complex limits and interactions
that are not captured by the default optimization formulations provided by
[`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__]. To build custom constraints, users can access, modify and
amend the [Linopy](https://linopy.readthedocs.io) model instance associated with
a network object, `n.model`.

Some key functions used in the code for working with custom constraints include:

* [`n.optimize.create_model()`][pypsa.optimization.OptimizationAccessor.create_model]: Creates Linopy model instance for the network, `n.model`.
* [`n.model.variables`](https://linopy.readthedocs.io/en/latest/generated/linopy.model.Model.html): Accesses the decision variables.
* [`n.model.add_variables()`](https://linopy.readthedocs.io/en/latest/creating-variables.html): Adds decision variables.
* [`n.model.add_constraints()`](https://linopy.readthedocs.io/en/latest/creating-constraints.html): Adds custom constraints.
* [`n.model.add_objective(overwrite=True)`](https://linopy.readthedocs.io/en/latest/generated/linopy.model.Model.add_objective.html): Overwrites the objective function.
* [`n.optimize.solve_model()`][pypsa.optimization.OptimizationAccessor.solve_model]: Solves the current model instance and writes the solution into `n`.

!!! note "Understanding the `linopy` library"

    Before using custom constraints, ensure that you have a good understanding of the [Linopy](https://linopy.readthedocs.io/en/latest/index.html) library and its functionalities, as it is the underlying optimization framework used by PyPSA for creating and solving optimization problems. Checkout its [documentation](https://linopy.readthedocs.io/en/latest/index.html).

A typical workflow starts with creating a Linopy model instance for a network
using
[`n.optimize.create_model()`][pypsa.optimization.OptimizationAccessor.create_model].
This model instance contains all variables, constraints, and the objective
function of the optimization problem.

``` py
>>> m = n.optimize.create_model()
```

This will create a Linopy model instance `m` for the network `n` and is also
accessible using the [`n.model`][pypsa.Network.model] attribute. By accessing
the model instance, users can directly access, add, remove, or modify variables,
constraints, and the objective as needed.

To get a first overview of the variables and constraints in the model, call

``` py
>>> m  # doctest: +ELLIPSIS
Linopy LP model
===============
<BLANKLINE>
Variables:
----------
 * generators_p (name, scenario, snapshot)
 * ...
<BLANKLINE>
Constraints:
------------
 * buses_nodal_balance (name, scenario, snapshot)
 * ...
<BLANKLINE>
Status:
-------
initialized
```

Specific variables can be accessed using `m.variables`, which provides a
dictionary-like structure containing the variables associated with each
component. For example, the following call retrieves generator active power variables:

``` py
>>> gen_p = m.variables["generators_p"]
```

This will return a `linopy.Variable`, and array of variables with generators and
snapshots as dimensions. The `linopy.Variable` type is closely related to
`xarray.DataArray` and `pandas.DataFrame`, and can be used in similar ways.

To create custom constraints, sets of variables are first combined into
`linopy.LinearExpression` objects with coefficients and operations (e.g.
addition, subtraction, multiplication, division) that represent the relationship
between variables involved in the constraint.

Operands with different labels along a shared dimension (here `name`: generators
and links) need explicit alignment. Under linopy's legacy semantics, the default
before linopy 1.0, a plain `expr1 + expr2` still works and silently combines the
two label sets with an outer join. Under the v1 semantics, the only ones from
linopy 1.0, the same `+` raises a `ValueError`, so the intended
alignment is stated with the `join` argument on `.add()`/`.sub()` or
`linopy.merge`:

``` py
>>> (2 * m.variables["generators_p"]).add(0.5 * m.variables["links_p"], join="outer")  # doctest: +ELLIPSIS
LinearExpression (sparse) [name: 10, scenario: 1, snapshot: 10]:
----------------------------------------------------------------
[Bremen Converter, base, 2015-01-01 00:00:00]: +0.5 links_p[Bremen Converter, base, 2015-01-01 00:00:00]
...
```

The constraint can then be created using standard Python operators like `==`,
`>=`, and `<=` and right-hand side constants. For example, a constraint that
forces the total generation at a bus to be at least 80% of the total demand,
would be written as follows:

``` py
>>> bus = n.generators.bus.to_xarray()
>>> total_generation = gen_p.groupby(bus).sum().sum("snapshot")
>>> total_demand = n.loads_t.p_set.sum().sum()
>>> constraint_expression = total_generation >= 0.8 * total_demand
```

After defining the constraint expression, it is added to the Linopy model instance using the
`m.add_constraints()` function, providing a name for the constraint to
facilitate further modifications or inspection:

``` py
>>> m.add_constraints(constraint_expression, name="buses_minimum_generation_share")  # doctest: +ELLIPSIS
Constraint `buses_minimum_generation_share` [bus: 3, scenario: 1]:
------------------------------------------------------------------
[Frankfurt, base]: +1 generators_p[Frankfurt Wind, base, 2015-01-01 00:00:00] + ... ≥ 26038.102467283523
```

Once the custom constraints is registered, calling
[`n.optimize.solve_model()`][pypsa.optimization.OptimizationAccessor.solve_model]
solves the model including any modifications after
[`n.optimize.create_model()`][pypsa.optimization.OptimizationAccessor.create_model]
and writes the solution.

``` py
>>> n.optimize.solve_model()
('warning', 'infeasible')
```

Generally, optimised values for custom variables are not written back to the network object `n`. They must be retrieved seperately from the Linopy model instance `n.model`. For example, if you created a custom variable `custom_var`, you can access its optimised values as follows:

``` py
>>> custom_var_values = n.model.variables["custom_var"].solution  # doctest: +SKIP
```

<!-- However, if you follow the naming convention `{Component}_{variable}`, where `component` is the name of the component (e.g., "Generator") and `variable` is the name of the variable (e.g., "custom_var"),
the optimised values will be stored for the network component (e.g. `n.generators_t.custom_var`). -->

## Overriding the formulation

[`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] builds its
model from the specification shown in
[Formulation (generated)](formulation/index.md). The argument `overrides` lays
changes over it before the model is built, without writing linopy code. Each
override is a YAML file, YAML text or a dictionary, written as a
[mathspec](https://github.com/energy-models/mathspec) patch:

* an entry it states in full is added;
* a field it states on an existing entry replaces that field;
* an entry set to `null` is removed.

A `Path`, or a string that names an existing file, is read as a file; any other
string is read as YAML text.

Overrides apply in turn, so a later one wins. They name entries by their keys
in the specification, as `generators_p_upper`. The key is also the name in
`n.model`; see [How keys are named](#how-keys-are-named). Added entries read
their data from the network:

* a parameter `<list_name>_<attr>` or `<list_name>_<attr>_given` reads the
  column `<attr>` of the component's static data. Where the column is absent, it takes the value
  its `missing:` declares;
* a mapping `<column>` of a unit dimension, read as `<dim>[<column>]`, maps
  each unit to the label in the column `<column>`. The column must be the same
  in every scenario. Where a cell is blank, the unit maps to none; declare such
  a mapping `missing: absent`;
* a dimension takes the labels its mappings map units to.

A [group](#constraints-over-groups) of `n.groups` needs no such declarations:
PyPSA generates the dimension, parameters and mappings of a group that an
override uses.

For example, a combined heat and power plant that must cover a heat demand, or
a plant bound by a fuel supply contract, has to run a minimum number of
full-load hours. This file adds the parameter `generators_full_load_hours_min`
and a constraint on the energy each extendable generator produces:

``` yaml title="full_load_hours.yaml"
parameters:
  generators_full_load_hours_min:
    description: least full-load hours over the horizon
    dims: [generator]
constraints:
  generators_full_load_hours:
    description: an extendable generator runs at least its full-load hours
    dims: [scenario, generator]
    where: generators_full_load_hours_min > 0 AND generators_p_nom_extendable
    expression: >-
      sum(generators_p * snapshot_weighting_generators, over=snapshot)
      >= generators_full_load_hours_min * generators_p_nom
```

The parameter reads the column `full_load_hours_min`; a generator with `0` gets
no row:

``` py
gas = n.c.generators.static.carrier == "gas"
n.c.generators.static["full_load_hours_min"] = 0.0
n.c.generators.static.loc[gas, "full_load_hours_min"] = 4000
n.optimize(overrides=["full_load_hours.yaml"])
```

A mapping groups units across rows. In a battery, the charger and the
discharger often share one inverter, so they must have the same rating. This
file adds the dimension `battery`, two mappings that map links to it and the
constraint between them:

``` yaml title="battery_inverter.yaml"
dimensions:
  battery:
    description: batteries, each with a charger and a discharger
mappings:
  link:
    battery_charger: {dim: battery, missing: absent}
    battery_discharger: {dim: battery, missing: absent}
constraints:
  links_battery_inverter:
    description: the charger and the discharger of a battery have the same rating
    dims: [scenario, battery]
    expression: >-
      sum(links_p_nom_effective, over=link, by=link[battery_charger])
      == sum(links_p_nom_effective, over=link, by=link[battery_discharger])
```

The mappings read the columns `battery_charger` and `battery_discharger`:

``` py
n.add("Link", "north charger", bus0="north", bus1="north battery",
      p_nom_extendable=True, battery_charger="north")
n.add("Link", "north discharger", bus0="north battery", bus1="north",
      p_nom_extendable=True, battery_discharger="north")
n.optimize(overrides=["battery_inverter.yaml"])
```

`links_p_nom_effective` is the chosen rating of an extendable link and the given
rating of a fixed link, so the constraint also holds when one side is fixed.
A side whose link is not built, as an inactive one, sums to zero and so holds
the other side at zero.

Removing an entry takes one line each. A quick screening run may ignore the
ramp limits of generators:

``` py
n.optimize(overrides=[{
    "constraints": {
        "generators_ramp_limit_up": None,
        "generators_ramp_limit_down": None,
    }
}])
```

Committable extendable generators state their ramp limits in the entries
`generators_ramp_limit_up_running`, `generators_ramp_limit_start_up`,
`generators_ramp_limit_down_running` and `generators_ramp_limit_shut_down`
instead.

PyPSA checks the specification with its overrides once per process, so a
repeated build with the same overrides skips the check.

### Constraints over groups

Many limits are defined on axes that the standard components do not have, such
as limits per country, per bidding zone, or per country and carrier. An
override without groups must declare three things for such a limit: the labels to sum
over, the numbers to compare against, and which component belongs to which
label. [Groups][pypsa.components.groups.GroupsStore] already hold all three, so
an override can use them directly.

The idea: write the constraint over a group, and PyPSA reads the rest from
`n.groups`. The name of the group, e.g. `ccl`, is the dimension. A column of
the group, e.g. `max`, is the parameter `ccl_max`. The mapping `generators_ccl`
tells which row of `ccl` each generator belongs to. The override holds only
the math.

For example, limit the new generator capacity per country and carrier. Two
constraints do this, one for the minimum and one for the maximum:

``` yaml title="ccl.yaml"
constraints:
  ccl_min:
    description: the new generator capacity of a country and carrier is at least its minimum
    dims: [scenario, ccl]
    expression: sum(generators_p_nom, over=generator, by=generator[ccl]) >= ccl_min
  ccl_max:
    description: the new generator capacity of a country and carrier is at most its maximum
    dims: [scenario, ccl]
    expression: sum(generators_p_nom, over=generator, by=generator[ccl]) <= ccl_max
```

The buses name their country in the column `country`. The group `ccl` has one
row per country and carrier. A generator belongs to the row of the country of
its bus and of its own carrier. A row without a `min` or a `max` gets no
constraint:

``` py
n.groups.add("country", ["DE", "FR"])
n.groups.add(
    "ccl",
    keys=["country", "carrier"],
    country=["DE", "DE", "FR"],
    carrier=["solar", "onwind", "solar"],
    min=[np.nan, 400.0, 0.0],
    max=[100.0, np.nan, 50.0],
)
n.optimize(overrides=["ccl.yaml"])
```

The shadow price of each constraint returns to the group, as the column
`mu_<name>` without the prefix `ccl_`:

``` py
n.groups.ccl.static[["mu_min", "mu_max"]]
```

See [Groups](../../api/components/groups.md) for how components find their
group.

??? note "Details"

    **Names.** PyPSA adds these entries for a group, but only where an
    override uses them. A group that no override uses does not change the
    model.

    | Entry | Key | Data |
    |---|---|---|
    | dimension | `<group>` | the rows of the group |
    | parameter | `<group>_<column>` over `[scenario, <group>]`, with `snapshot` for a time series | a column of the group. A blank number is no value, a blank boolean is false. |
    | mapping | `<dim>[<group>]`, as `generator[country]` | the row of the group that each row of a component, of `Bus`, `Carrier` or `GlobalConstraint`, or of another group belongs to |
    | mapping | `<group>[<column>]` | a column of the group that points to buses or carriers |

    **Membership.** A column named after the group wins over a chain of
    columns, as generator to bus to country. A branch has one bus per port,
    so it belongs to a group only through a column of its own. The build
    fails if an override uses a mapping and a row reaches the group through
    no path, through two paths of equal length, or names a label that is no
    row of the group.

    **Name clashes.** A group `demand` would add `loads_demand`, which the
    specification holds already. PyPSA then refuses the override. Rename the
    group or its column.

    **Declared entries.** An override may still declare an entry that a group
    adds, as files written before the group existed do. The declaration must
    then equal the added entry, apart from its description, the order of its
    dims and fields left at their defaults.

    **Shadow prices.** A constraint whose only dimension besides `scenario`
    and `snapshot` is a group writes `mu_<key>` to the group, the key without
    the prefix `<group>_`. With
    `snapshot`, it goes to `n.groups.<group>.dynamic`. A new solve replaces
    these columns, and they are no parameters. Spatial clustering drops them
    where rows of a group merge. A constraint over a group and `period` has no
    place for its shadow price: PyPSA warns and drops it. The same rule holds
    for a constraint over the units of a component, or over `bus`, `carrier`
    or `global_constraint`: `generators_full_load_hours` gives
    `n.generators["mu_full_load_hours"]`. A component takes it only with
    `assign_all_duals=True` or where it has the column already.

    **Removal.** `n.groups.remove` refuses to remove a group that a stored
    override uses.

### How keys are named

An override names each entry by its key. A key that the specification lacks
fails the build, and the error proposes the closest key. A key is unique within
its kind: `generators_p_set` is a parameter and also a constraint.

1. **Prefix.** The key of a component's entry starts with the list name of the
   component and `_`, as `generators_p`, `storage_units_state_of_charge` or
   `buses_nodal_balance`. A system-wide entry has no component prefix, as
   `snapshot_weighting_objective`, `total_cost` or `cycles_voltage_law`.
   Some groups of system-wide entries share a prefix that is no component:
   `cvar_`, `flow_based_`, `cycles_` and `outages_`. Every key is in snake case.
2. **Parameters.** A parameter `<list_name>_<attr>` reads the attribute `<attr>`
   of the component, static or varying, as `generators_p_max_pu` or
   `links_marginal_cost`. Where a variable has the name of the attribute, the
   parameter adds `_given`, as `stores_e_nom_given`. PyPSA prepares some of these values
   first. `generators_capital_cost` is the cost per period, also from
   `overnight_cost`. `generators_p_nom_max` is the tightest bound of the
   scenarios. The derived `generators_activity_mask` also applies the build year
   and the lifetime to `active`, per snapshot. Other parameters
   have no attribute, and PyPSA derives them, as `generators_big_m` or
   `lines_BODF`. The parameters `snapshot_weighting_objective`,
   `snapshot_weighting_stores` and `snapshot_weighting_generators` read the
   columns of `n.snapshot_weightings`.
3. **Variables and constraints.** The key is the name in `n.model`:
   `generators_p`, `generators_p_upper` or `lines_s_nom_lower`. The capacity
   variables carry the name of the attribute, as `generators_p_nom` or
   `stores_e_nom`; the parameter of the input is `generators_p_nom_given`.
   There are two exceptions:
    * A piecewise curve, as `generators_marginal_cost_incremental`, builds
      auxiliary variables and constraints that have no key. Their names start
      with the key of the curve, as
      `generators_marginal_cost_incremental_delta`.
    * The variable `objective_constant` is not part of the specification.

    An entry that an override adds also keeps its key as its name in `n.model`.
4. **Dimensions.** The dimension of a component's units is its class name in
   snake case, as `generator` or `storage_unit`: a prefix names the table, a
   dimension one row of it. The other dimensions are named as
   `snapshot`, `period`, `scenario`, `bus`, `carrier` or `port`. An override
   uses these names, also where `n.model` names a dimension otherwise. In
   `n.model`, one rule renames them: the prefix of an entry names its table,
   the dimension of that table becomes `name`, and every other dimension keeps
   its name. So `generators_p` is over `name`, `buses_injection` and
   `carriers_growth_limit` too, but `generators_injection` keeps `bus`. A
   user group and a composite type are tables as well: `country_cap` over
   `country` and `battery_duration` over `battery` are over `name`.
   `breakpoint` becomes `_breakpoint`.

!!! warning "Which keys are stable"

    Overrides are new. Until the first release with overrides, a key can
    still change. From that release until PyPSA 2.0, a stable key keeps its
    name and its meaning. If a stable key must change before 2.0, the old key
    stays valid and gives a deprecation warning. A test locks every key, so
    no key changes by accident.

    The stable keys are:

    * the keys of variables, constraints and dimensions, and the objective,
    * the keys of parameters that carry the name of an attribute (rule 2),
    * the keys of the three snapshot weightings, as
      `snapshot_weighting_generators`,
    * the keys of the expressions `total_cost` and `<list_name>_<nom>_effective`,
      as `links_p_nom_effective` or `stores_e_nom_effective`.

    All other keys are internal helpers: they can change in any release
    without notice.

    A stable key does not mean stable math. A release can change the math of
    an entry, for example to correct an error. A
    [stored override](#storing-overrides-on-the-network) of such an entry then
    fails the build with a clear error, and you must store it again.

| Kind | Example key | Stable |
| --- | --- | --- |
| variable | `generators_p` | yes |
| constraint | `generators_p_upper` | yes |
| dimension | `snapshot` | yes |
| objective | `objective` | yes |
| parameter with the name of an attribute | `generators_p_max_pu` | yes |
| snapshot weighting | `snapshot_weighting_generators` | yes |
| parameter that PyPSA derives | `generators_big_m` | no |
| expression | `total_cost`, `links_p_nom_effective` | yes |
| other expression | `generators_opex` | no |
| condition | `generators_ext` | no |
| mapping | `generator[bus]` | no |
| piecewise | `generators_marginal_cost_lp` | no |
| macro | `generators_operating_cost` | no |
| assumption | `generators_maintenance_duration_positive` | no |

The objective has no inner key: an override names the section itself, as
`{"objective": {"expression": "my_cost"}}`.

To find a key:

* Look it up in [Formulation (generated)](formulation/index.md). It has a
  page for the system and one per component, with each entry under its key
  as heading. The tab
  "YAML" shows the source of the entry. The table "Symbols" lists
  the parameters and mappings that the page reads.
* Read the YAML files in `pypsa/optimization/spec/`. The trait files write
  keys with placeholders, as `COMPONENT_NOM_upper`; each trait page
  lists the names that each component gives them. The entries for
  `linearized_unit_commitment` are in `linearized_uc/` and on no page.
* Take a name from `n.model`: it is the key (rule 3).
* List the keys of one kind that your network builds, as
  `list(n.optimize.spec().constraints)`; see
  [Inspecting the effective specification](#inspecting-the-effective-specification).

### Storing overrides on the network

The argument `overrides` applies to one call. To make an override part of the
network, store it with
[`n.optimize.overrides`][pypsa.optimization.overrides.Overrides]. Every later
build applies it, and copies, slices, merges, spatial clustering and saved
files keep it, so a loaded network builds the model its author built:

``` py
n.optimize.overrides.register("full_load_hours.yaml")  # stored as "full_load_hours"
n.optimize.overrides.register(
    {"constraints": {"generators_ramp_limit_up": None}}, name="no_ramp"
)
n.optimize.overrides             # Overrides ['full_load_hours', 'no_ramp']
n.optimize.overrides["no_ramp"]  # the stored patch
n.optimize.overrides.unregister("no_ramp")
n.optimize.overrides.clear()     # unregisters all
n.optimize()
```

`n.optimize.overrides` reads as a mapping of each name to its patch. A file is
stored under its stem; text and a dictionary take a `name`, an identifier.
`register` refuses a name that is stored; with `overwrite=True` it replaces
the override in its place. The network keeps the patch by its content, and a saved network
holds it as JSON, so the patch holds JSON values only: no
NumPy numbers, dates, tuples or keys that are not text. The network keeps stored overrides and composite types apart from `n.meta`. `n.merge` keeps those of both networks, and `n.equals` compares them in order. A build lays the layers over the specification in this order, and a later
layer wins:

1. the specification, patched for `linearized_unit_commitment`;
2. the `piecewise_options`;
3. the [groups](#constraints-over-groups) of `n.groups`;
4. the [composite types](../optimization/composites.md);
5. the stored overrides, in the order they were registered;
6. the `overrides` of the call.

A stored override may edit, remove and add entries, as a per-call one may.
`register` checks it laid over the default specification, the groups, the
composite types and the stored overrides, without linearised unit commitment and piecewise
options. An override that holds only with these options stays per-call.
`unregister` refuses an override that later ones build on, and names them.
`unregister` and `clear` also drop overrides that no longer build, as after a
PyPSA upgrade. A
composite type cannot declare an entry that a stored override adds.

A loaded network reproduces the stored math, but not the options of the call:
pass `linearized_unit_commitment` and `piecewise_options` again (see
[#2146](https://github.com/PyPSA/PyPSA/issues/2146)). Each stored override
records which entries it edits, that is changes or removes, and which it adds.
For each entry it changes, it also records a fingerprint of the content. The
build fails instead of changing the problem silently if a later PyPSA release
removes an entry the override edits, changes an entry it changes, or adds an
entry it adds. The same holds where the options of a build remove or add such
entries. A removal still holds when PyPSA changes the removed entry. After a
release, check the override and register it again with `overwrite=True`; for
the options of a build, pass it per call. The check does not cover entries an override
only reads, such as a variable its own constraint uses. It also does not cover
the content of an entry that a composite type declares: if you change the type
with `overwrite=True`, check the overrides that edit its entries.

To add a group of components with the math that ties them as often as needed,
define a [composite](../optimization/composites.md).

### Inspecting the effective specification

[`n.optimize.spec()`][pypsa.optimization.OptimizationAccessor.spec] returns
the specification that `n.optimize()` builds the model from: the default
specification with all layers above laid over it. It takes the arguments of
`n.optimize()` that change the specification: `overrides`,
`linearized_unit_commitment` and `piecewise_options`. Use it to check an
override before you solve:

``` py
s = n.optimize.spec(overrides=["full_load_hours.yaml"])
list(s.constraints)                         # the keys of one kind
s.constraints["generators_full_load_hours"]  # one entry, as the build reads it
print(s.to_yaml())                          # the whole specification
```

Each kind, as `variables`, `parameters`, `constraints` or `expressions`, maps
keys to entries. `pypsa.optimization.spec.spec()` returns the default
specification, without the composite types and stored overrides of a network.

## Reading expressions

The specification also holds `expressions`: named terms that its constraints
and objective read, as `total_cost` or `generators_p_nom_effective`.
[Formulation (generated)](formulation/index.md) lists them. Only the keys
`total_cost` and `<list_name>_<nom>_effective` are stable; the other keys can
change in any release (see [How keys are named](#how-keys-are-named)). With
`include_expressions=True`, `n.optimize()` adds each one to
`n.model.expressions`, and `.solution` gives its value after the solve:

``` py
n.optimize(include_expressions=True)
n.model.expressions["total_cost"].solution
n.model.expressions["generators_p_nom_effective"].solution
```

An expression has the same snapshots as the variables and names its
dimensions by the same rule (see [How keys are named](#how-keys-are-named)):
`generators_p_nom_effective` is over `name`, `generators_injection` over `bus`.
An expression added by
`overrides` is built too. An expression that reads only data, or reads a dual
as `dual(buses_nodal_balance)`, is not built. The option is off by default,
since the expressions add to the time and memory of the build.

## Handling snapshots in multi-investment optimizations

In multi-period networks, `n.snapshots` is a `pandas.MultiIndex`. linopy's v1
semantics do not allow a `MultiIndex` on a model dimension, so PyPSA
builds `snapshot` as a flat dimension labelled by the `(period, timestep)`
tuples, with `period` and `timestep` as auxiliary coordinates. Auxiliary
coordinates are extra labels on a dimension that do not index it but still work
for selecting and grouping, e.g. `expr.groupby("period")`. `n.snapshots` stays
a `MultiIndex` and results are unchanged.

Migrating existing `extra_functionality` to the flat representation:

* `n.c.<component>.da.<attr>` instead of `n.get_switchable_as_dense(...).loc[sns]`. The arrays are already on the model's labels; select the snapshots you need with `.sel(snapshot=sns)`.
* `expr.groupby("period").sum()` instead of slicing `sns` by `sns.unique("period")` — the auxiliary coordinate takes the role of the `MultiIndex` level.
* For data that has to stay in pandas, the flat labels *are* the `(period, timestep)` tuples of `n.snapshots`. The `sns` argument of `extra_functionality` carries the model's labels, so `net_sns = pd.MultiIndex.from_tuples(sns, names=n.snapshots.names)` recovers the network's labelling and `df.loc[net_sns].set_axis(sns)` relabels a snapshot-indexed frame onto the model's.

!!! note "Alternative approach using `n.optimize(extra_functionality=...)`"

    The workflow described above is the recommended way to add custom constraints to a PyPSA network. It allows for direct access to the Linopy model instance and provides flexibility in defining and modifying constraints.  However, if you prefer a more integrated approach, you can use the `extra_functionality` argument in the [`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] function. This allows you to pass a function that will be executed after the model is created and before it is solved, enabling you to add custom constraints or modify the model as needed:

    ``` py
    >>> def custom_constraints(n: pypsa.Network, sns: pd.Index) -> None:
    ...     m = n.model
    ...     # Define and add custom constraints here
    ...     ...
    >>> n.optimize(extra_functionality=custom_constraints)
    ```

!!! warning "Persistence of Linopy model instances"

    The Linopy model instance, `n.model`, is not retained when exporting the network to files. It is only available in memory during the current session. If you need to retain the model instance beyond
    the current session, use Linopy functionality to save it separately with [`n.model.to_netcdf()`](https://linopy.readthedocs.io/en/latest/generated/linopy.model.Model.to_netcdf.html#linopy.model.Model.to_netcdf). That means, any custom constraints added to the model will not be saved when exporting the network to files.
