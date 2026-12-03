<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

A group is a table of non-physical things, such as countries, bidding zones or
system operators. Each row is one label, e.g. `"DE"`, and the columns hold its
data, e.g. a name or a target. Components point to these rows. So you keep the
data of a country in one place, and statistics, plots and the optimisation can
read it.

PyPSA has three built-in groups: buses, carriers and global constraints. Add
your own groups with [`n.groups.add()`][pypsa.components.groups.GroupsStore.add].

## How a component finds its group

A column named after a group points to the rows of that group. It works like a
lookup, or a left join in SQL. PyPSA follows these columns from table to table
until it finds the group.

In the example network, each bus has a column `country`. We add two groups:
bidding zones, and countries that point to a bidding zone.

``` py
>>> n.groups.add("bidding_zone", ["north", "south"], tso=["TSO A", "TSO B"])
'bidding_zone' Group
--------------------
Attached to PyPSA Network 'AC-DC-Meshed'
Rows: 2
>>> n.groups.add(
...     "country",
...     ["UK", "NO", "DE"],
...     nice_name=["United Kingdom", "Norway", "Germany"],
...     color=["#1f77b4", "#ff7f0e", "#2ca02c"],
...     bidding_zone=["north", "north", "south"],
... )
'country' Group
---------------
Attached to PyPSA Network 'AC-DC-Meshed'
Rows: 3
>>> n.groups.country.static
           nice_name    color bidding_zone
name
UK    United Kingdom  #1f77b4        north
NO            Norway  #ff7f0e        north
DE           Germany  #2ca02c        south

```

A generator has no column `bidding_zone`. PyPSA finds its bidding zone in
three steps: generator → bus → country → bidding zone. The grouper below shows
this lookup. It is what `groupby="bidding_zone"` uses internally.

``` py
>>> pypsa.statistics.groupers["bidding_zone"](n, "Generator").to_frame()
                bidding_zone
name
Manchester Wind        north
Manchester Gas         north
Norway Wind            north
Norway Gas             north
Frankfurt Wind         south
Frankfurt Gas          south

```

If a component has a column `bidding_zone` of its own, PyPSA takes that column
and does not follow the chain. A blank cell means that the row belongs to no
row of the group.

A group can also have keys: columns that together name a row. The group `ccl`
below has one row per country and carrier. A generator then belongs to the row
of the country of its bus and of its own carrier.

``` py
>>> n.groups.add(
...     "ccl",
...     keys=["country", "carrier"],
...     country=["UK", "DE"],
...     carrier=["wind", "wind"],
...     max=[1000.0, 2000.0],
... ).static
     country carrier     max
name
0         UK    wind  1000.0
1         DE    wind  2000.0

```

## Groups in the statistics

Pass the name of a group to `groupby`. The statistic is summed per row of the
group:

``` py
>>> n.statistics.installed_capacity(components="Generator", groupby="bidding_zone")
bidding_zone
north    70180.0
south    80110.0
dtype: float64

```

A dot reads a column of the group. Here the statistic is summed per system
operator:

``` py
>>> n.statistics.installed_capacity(components="Generator", groupby="bidding_zone.tso")
bidding_zone.tso
TSO A    70180.0
TSO B    80110.0
dtype: float64

```

The columns `nice_name` and `color` give the labels and colors, as they do for
carriers:

``` py
>>> n.statistics.installed_capacity(components="Generator", groupby="country")
country
Germany           80110.0
Norway            20100.0
United Kingdom    50080.0
dtype: float64

```

## Where groups show up

* **Statistics**: `groupby="<group>"` and `groupby="<group>.<column>"`, as
  shown above. See [Statistics](../../user-guide/statistics.md).
* **Maps**: a shape can belong to a group. The map then fills the shape of
  each row with its value. Install `pypsa[cartopy]` to get coastlines and
  borders behind the shapes:

    ``` py
    from shapely.geometry import box

    n.add(
        "Shape",
        ["UK", "NO", "DE"],
        component="country",
        idx=["UK", "NO", "DE"],
        geometry=[box(-6, 50, 2, 59), box(4, 58, 12, 63), box(6, 47, 15, 55)],
    )
    n.statistics.installed_capacity.plot.map(groupby="country")
    ```

* **Files**: all file formats save and load the groups.
* **Network operations**: copy, slicing, merge, scenarios and clustering keep
  the groups.
* **Consistency check**: [`n.consistency_check()`][pypsa.Network.consistency_check]
  reports labels that are no row of their group, broken keys and loops
  between groups.
* **Optimisation**: a custom constraint can run over the rows of a group and
  read its columns as numbers. The shadow prices return to the group. See
  [Constraints over groups](../../user-guide/optimization/custom-constraints.md#constraints-over-groups).

::: pypsa.components.groups.GroupsStore
    options:
        heading_level: 2
        members_order: source

::: pypsa.components.groups.Group
    options:
        heading_level: 2
        members_order: source
