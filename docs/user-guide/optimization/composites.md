<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Composites

A composite is a group of components that model one technology, together with
the math that ties them. A battery, for example, is a bus, a charger, a
discharger and a store, where the charger and the discharger share one
inverter. A composite type is defined once and added as often as needed. Each
instance is nothing but its member components, so statistics, plots, copies and
saved files work as before.

## Defining a type

A definition is a YAML file, YAML text or a dictionary. It has a `name` and
four sections:

* `parameters`: what `n.add` takes, each with its default. `null` makes a
  parameter required. Each parameter is read by a template or by the math,
  not by both.
* `components`: the members per component class, each a template of
  attributes. A value `$<parameter>` takes the parameter, a value `@<member>`
  the name of another member of the same instance. Quote it in YAML, as
  `"@dc"`.
* `math`: the `variables`, `expressions` and `constraints` of the type, in the
  language of the [specification](formulation/index.md).
* `description`: what an instance is.

``` yaml title="battery.yaml"
name: battery
description: a battery whose charger and discharger share one inverter
parameters:
  bus: null
  efficiency: 0.95
  max_hours: 8
  capital_cost_power: 0
  capital_cost_energy: 0
components:
  Bus:
    dc: {carrier: battery}
  Link:
    charger: {bus0: $bus, bus1: "@dc", efficiency: $efficiency, p_nom_extendable: true, capital_cost: $capital_cost_power}
    discharger: {bus0: "@dc", bus1: $bus, efficiency: $efficiency, p_nom_extendable: true}
  Store:
    store: {bus: "@dc", e_nom_extendable: true, e_cyclic: true, capital_cost: $capital_cost_energy}
math:
  expressions:
    battery_power:
      description: the net discharge of each instance
      dims: [scenario, snapshot, battery]
      expression: >-
        at(Link_p, by=battery_members[discharger])
        - at(Link_p, by=battery_members[charger])
  constraints:
    battery_inverter:
      description: the charger and the discharger share one rating
      dims: [scenario, battery]
      expression: >-
        at(Link_p_nom_effective, by=battery_members[charger])
        == at(Link_p_nom_effective, by=battery_members[discharger])
    battery_duration:
      description: the store holds at most `max_hours` of discharge
      dims: [scenario, battery]
      expression: >-
        at(Store_e_nom_effective, by=battery_members[store])
        <= battery_max_hours * at(Link_p_nom_effective, by=battery_members[discharger])
```

The math may use every entry of the formulation, by its
[key](custom-constraints.md#how-keys-are-named). PyPSA declares three more
for each type:

* the dimension `battery`, over the instances;
* the relation `battery_members`, which maps each instance to its members, one
  column per member. `at(Link_p_nom_effective, by=battery_members[charger])`
  reads the rating of each instance's charger;
* a parameter `battery_<parameter>` for each parameter the math reads, as
  `battery_max_hours`. Its default sets its dtype: `true` or `false` makes it
  a bool, a text a str, a number a float. So it cannot be required. Its
  column on the first member cannot be one PyPSA uses, as `v_nom` for a type
  `v` on a bus.

Where the math needs an attribute a template sets, it reads it from the
member, as `at(Link_efficiency, by=battery_members[charger])`.

`Link_p_nom_effective` is the chosen rating of an extendable link and the given
rating of a fixed one, so the math holds when a member is fixed.

## Adding instances

``` py
n.composites.register("battery.yaml")
n.add("battery", ["north", "south"], bus=["north", "south"], max_hours=[4, 8])
n.optimize()
```

`n.add("battery", ...)` takes the parameters of the type and a `suffix`, as for
a component. A parameter is a scalar for all instances, a list or a
Series over the instances, or, for a time-varying attribute of a member, a
DataFrame with the instances as columns or a Series over the snapshots for all
of them. If `n.add` fails, it adds nothing. A member is named `<instance> <member>`, as `north charger`,
or [like its instance](#naming-a-member-like-its-instance), and
carries three columns: `composite` with its instance, `composite_type` and
`composite_member`. The parameters of the math take one value per instance.
They are stored in the columns `<type>_<parameter>` of the first member listed,
here the bus `dc`, as `n.c.buses.static["battery_max_hours"]`. In a stochastic
network, that column may differ by scenario.

`n.remove("battery", "north")` removes every member of an instance.

Instance names are unique per type: a `battery` and a `storage` may both be
named `north`, as a load and its bus often share a name. Their members still
need free names: if both types name a member like its instance, the second
add fails unless exactly one of the two members is a bus. Where names repeat
across types, group by `["composite_type", "composite"]` to keep them apart.

## Naming a member like its instance

Models often name the central part of a system like the system itself: the
store of a battery `DE0 0 battery` sits on a bus `DE0 0 battery`. A template
with `name: $name` gives its member the name of the instance, `name` plus
`suffix` as `n.add` builds it. A reference `@<member>` to that member reads
this name too. Buses have names of their own, while stores, links, generators
and the other components share one set of names. So a bus and a store may both
take the instance name, but two buses, or a store and a generator, may not.

One generic type then holds the bus, the store, the charger and the
discharger:

``` yaml title="storage.yaml"
name: storage
parameters:
  bus: null
  carrier: storage
  charger_ratio: 1.0
  energy_to_power_ratio: 0.0
components:
  Bus:
    bus: {name: $name, carrier: $carrier}
  Store:
    store: {name: $name, bus: "@bus", e_nom_extendable: true, e_cyclic: true}
  Link:
    charger: {bus0: $bus, bus1: "@bus", p_nom_extendable: true}
    discharger: {bus0: "@bus", bus1: $bus, p_nom_extendable: true}
math:
  constraints:
    storage_charger_rating:
      description: the charger is rated `charger_ratio` times the discharger
      dims: [scenario, storage]
      expression: >-
        at(Link_p_nom_effective, by=storage_members[charger])
        == storage_charger_ratio * at(Link_p_nom_effective, by=storage_members[discharger])
    storage_energy_rating:
      description: where `energy_to_power_ratio` is positive, the store holds that many hours of discharge
      dims: [scenario, storage]
      where: storage_energy_to_power_ratio > 0
      expression: >-
        at(Store_e_nom_effective, by=storage_members[store])
        == storage_energy_to_power_ratio * at(Link_p_nom_effective, by=storage_members[discharger])
```

``` py
n.add("storage", "DE0 0 battery", bus="DE0 0", carrier="battery", energy_to_power_ratio=4)
```

This adds the bus and the store `DE0 0 battery` and the links
`DE0 0 battery charger` and `DE0 0 battery discharger`. The bus is the first
member, so it holds the columns `storage_charger_ratio` and
`storage_energy_to_power_ratio`.

## Reading instances

``` py
n.composites                       # Composites ['battery']
n.composites["battery"].members    # the members of each instance
n.composites["battery"].static     # the parameters of each instance, read from its members
n.composites["battery"].definition # the definition, as `register` takes it
n.statistics.energy_balance(groupby="composite")
```

With `include_expressions=True`, the build adds each expression of the math to
`n.model.expressions`, over the instances:

``` py
n.optimize(include_expressions=True)
n.model.expressions["battery_power"].solution
```

See [Reading expressions](custom-constraints.md#reading-expressions).

## Rules

* The network keeps the definition, so a copy, a slice `n[buses]`, a merge,
  clustering and a saved network keep its composites. `n.merge` refuses
  two different types of one name.
* `register` checks the math against the default formulation, the other types and the
  [stored overrides](custom-constraints.md#storing-overrides-on-the-network),
  so a wrong name fails there, not at the build. A type cannot declare an
  entry that a stored override adds.
* `n.composites` reads as a mapping of each type name to its
  [`Composite`][pypsa.composites.Composite]. Change it with `register`,
  `unregister` and `clear`, as
  [`n.optimize.overrides`](custom-constraints.md#storing-overrides-on-the-network).
* `register` refuses a name that is registered. With `overwrite=True` it
  replaces the type in its place. Instances may stay where the new type keeps
  the members and the parameters.
* `n.composites.unregister("battery")` unregisters a type once no instance or
  stored override uses it, also where its math no longer builds.
  `n.composites.clear()` does so for all types.
* `n.add` takes no `overwrite` for a composite, and refuses an instance whose
  member names exist.
* Every key of the math starts with `<type>_`. The math adds to the
  formulation; it does not change or remove an entry, nor declare a name
  another registered type declares. Use
  [overrides](custom-constraints.md#overriding-the-formulation) for that.
* An instance is built in full or not at all: deactivate or remove all of its
  members, not some.
* A slice `n[buses]` can cut an instance in half. The next build refuses the
  copy because the instance lacks members. Slice by buses that hold whole
  instances, or remove the cut instances.
