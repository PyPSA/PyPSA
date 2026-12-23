<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Datarecord Storage

A [datarecord](https://github.com/energy-models/datarecord) store is a folder of Parquet files that keeps a network and its later versions. It differs from a netCDF file in two ways:

- PyPSA reads each table only when you first use it, so a large network opens fast.
- A change is stored as a new revision that holds only what changed. Every earlier revision stays readable.

The format needs Python 3.12 or later and an optional dependency:

``` bash
pip install 'pypsa[datarecord]'
```

## Write and open a store

[`n.export_to_datarecord()`][pypsa.network.io.NetworkIOMixin.export_to_datarecord] writes the network to a new folder. It raises an error if the folder exists.

``` py
import pandas as pd
import pypsa

n = pypsa.Network(snapshots=pd.date_range("2030-01-01", periods=3, freq="h"))
n.add("Bus", ["north", "south"])
n.add("Generator", "wind", bus="north", p_nom=100)

n.export_to_datarecord("my-store")
```

Open the store with its path:

``` py
n = pypsa.Network("my-store")
```

## Store a change

[`n.commit()`][pypsa.network.io.NetworkIOMixin.commit] writes the changes to an opened network as a new revision and returns its id. Use `meta` to describe the revision.

``` py
n.generators.loc["wind", "p_nom"] = 200
revision = n.commit(meta={"note": "more wind"})
```

The path alone opens the latest revision. Pass `revision` to open another one, by its id or the first characters of it:

``` py
n = pypsa.Network.from_datarecord("my-store", revision=revision)
```

If you commit twice from the same revision, the store has two latest revisions. PyPSA then asks you to pick one, and lists them with their `meta`.

## Snapshots

A record keeps snapshots as dates and times with microsecond precision. PyPSA refuses any other snapshots when you export or commit, before it writes anything:

| Snapshots | Stored? |
| --- | --- |
| Datetime, such as `pd.date_range(...)` | Yes, in the order of the network |
| Investment periods with datetime timesteps | Yes |
| The default `["now"]` of a network without snapshots | No |
| Integers, such as `range(24)` | No |
| Strings, also those that look like dates | No |
| `pd.period_range(...)` | No |
| Investment periods with integer or string timesteps | No |
| Datetime finer than a microsecond | No |
| Datetime with repeated labels | No |

To store such a network, set datetime snapshots before you add time series:

``` py
n.set_snapshots(pd.date_range("2030-01-01", periods=24, freq="h"))
```

If the network already holds time series, `n.set_snapshots` replaces them with default values, because the old series have no values at the new labels. Give the series the new labels yourself:

``` py
labels = pd.date_range("2030-01-01", periods=len(n.snapshots), freq="h")
weightings = n.snapshot_weightings.set_axis(labels)
series = [
    (c, attr, df.set_axis(labels))
    for c in n.components
    for attr, df in c.dynamic.items()
    if len(df.columns)
]

n.set_snapshots(labels)
n.snapshot_weightings = weightings
for c, attr, df in series:
    c.dynamic[attr] = df
```

## Custom columns and time series

A record keeps your own static columns, and your own time series of numbers or booleans:

``` py
n.buses_t["p_shed"] = pd.DataFrame(0.0, index=n.snapshots, columns=n.buses.index)
n.commit()

pypsa.Network("my-store").buses_t["p_shed"]
```

PyPSA raises an error that names the data if a record cannot hold it. This is the case for a time series that

- holds text, or integers beyond 2<sup>53</sup>,
- has other snapshots than the network,
- has a column that names no component of its type,
- belongs to an attribute that PyPSA keeps static, such as `p_nom`,
- has a name the format does not accept. A name has only ASCII letters, digits and `_`, starts with a letter, and is no reserved word such as `sum`,
- has the name of a PyPSA result or of an attribute with another meaning, such as `efficiency` on buses,
- has a name that is also used on components of another kind. Buses, carriers, sub-networks and global constraints are each a kind of their own, and all other components are one kind together. For example, `p_shed` can be on generators and loads, but not on generators and buses,
- belongs to a component that also has a static value of the same name,
- belongs to a line type or transformer type.

To drop a custom time series from a store, assign a frame without columns and commit. PyPSA refuses a deleted one, because the earlier revision would bring it back.

``` py
n.buses_t["p_shed"] = n.buses_t["p_shed"].iloc[:, :0]
```

The store still reserves the name for that kind of component. Use a new name if you need the data on another kind.

## What reads back differently

- A column of a time series that is `NaN` at every snapshot is not stored.
- Custom time series of integers and of `float32` are read back as `float64`. The same holds for booleans if a value is missing, or if the name holds other numbers elsewhere.
- A static column that is `NaN` for every component is not read back if a custom time series has the same name.
- Carriers that components name but `n.carriers` lacks are added to `n.carriers`.
- PyPSA calculates some columns again instead of storing them, such as `control` of buses and `x_pu` of lines.

## See also

- [Import and Export](import-export.md) for the other formats
- [The datarecord documentation](https://energy-models.github.io/datarecord/) for the format itself
