<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Flat entity prototype

**Recommendation: go with changes.** A flat spec over one `entity` dimension
builds from the datarecord record alone, with no rename layer, and reproduces
`n.optimize()` exactly on a test network. Four changes are needed before it can
replace the per-component build. They are listed at the end.

Labels: **measured** means a test or script shows it. **Inferred** means it
follows from code reading or from a measurement. **Guessed** means it is an
estimate without evidence.

The prototype lives in `pypsa/optimization/flat/`, the tests in
`test/test_flat_entity.py`.

| file | what it does |
|---|---|
| `flat.yaml` | the spec: reads 22 record parameters under `given:` and 2 the route derives, declares 8 dimensions and 4 relations it shares with the record |
| `record.py` | `contract`: merges the spec with the record's fragment; `sources`: the record's tables, one `base` scenario staged where the record has none |
| `build.py` | `build_model(network_or_working_record)`: one call to `Model.from_spec` |

## Revision: a contract and a record-fed route

The build now reads only a datarecord `WorkingRecord`. Two functions of
`datarecord.tools.mathspec` replace the hand-written projection:
`fragment(schema)` declares what the record holds, and `tables(record,
program)` settles its rows with `datarecord.settle` and hands Arrow tables to
linopy. The tables hold stored rows only. linopy fills each default from the
fragment's `missing:`, a `default_by` as `{by: entity_ctype[ctype], fill,
otherwise}` (mathspec#1008). `connection` passes through as a
dimension with members (`over: [entity, port]`, mathspec#1025).

- **The contract refuses drift (measured).** `mathspec.merge` refuses a spec
  that reads `p_nom_set` without `scenario`, a parameter at another dtype, or
  `snapshot` as `str`. A name the record lacks stays under `given:`, and
  `Model.from_spec` refuses it.
- **The record forces `scenario` (measured).** The record declares every
  attribute over `scenario` but those of `RE_INVARIANT_ATTRS`, so the spec reads them over it,
  and dispatch is chosen per scenario. A record without scenarios gets the
  staged scenario `base` with weight 1.
- **Ownership is in the spec (measured).** The record's `missing:` is the
  schema default, so `p_nom` reads 0 for a Load. The spec says which types a
  bound applies to (`power_rated` by `entity_ctype`). This replaces the
  registry lookup of F4.
- **Same result as `n.optimize()` (measured)** on the 3-bus network and on
  `model_energy` without its StorageUnit.

## Revision: commitment and results

- **Commitment through a relation (measured).** The record route adds the
  dimension `committable`, the units with `committable` true, and the
  relation `committable_entity`. `status[scenario, snapshot, committable]` is
  binary. `at(power, by=committable_entity[entity])` bounds a committed unit
  by `p_min_pu` and `p_max_pu` times `p_nom` times `status`. On the 3-bus
  network with one committable Generator, the MILP objective matches
  `n.optimize()` to 1e-6, and so do `power` and `status`.
- **Extendable and committable uses PyPSA's big-M rows (measured).** The
  route derives `committable_big_m` as `n.optimize()` does (`p_nom_max`
  times the largest `p_max_pu`, else ten times the largest of peak load,
  `p_nom` and `p_nom_max`), and `p_min_pu_nonneg`. The M equals PyPSA's for
  finite and infinite `p_nom_max`, with and without `committable_big_m`.
  Objective, `power`, `status` and `power_capacity` match `n.optimize()` on
  a unit whose `p_min_pu` above `p_max_pu` forces it off in three of six
  snapshots, where the big-M row holds its power at zero.
- **Set capacities are read once (measured).** `p_nom_set` and `e_nom_set`
  are scenario-invariant in the record, as PyPSA checks them, so the spec
  reads them over `entity` alone and fixes the chosen capacity.
- **The member form also builds (measured)** (`committable: {over:
  [entity]}`, `at(power, by=committable[entity])`), with the same objective.
  The relation form is kept: a record cannot hold a property that refers to a
  member dimension, so the member form has no relation from entity back to
  committable.
- **Results are attributes of the record (measured).** `open_network` writes a
  record whose schema also declares each variable and constraint of the spec
  as a float attribute over its dims (`datarecord.tools.mathspec.widened`).
  `set_results` sets solutions and duals there. Read back, fresh and after a
  write, they equal the linopy solution exactly. A MILP has no duals, so none
  are set.

## What worked

- **One data route (measured).** `n.to_datarecord()` → `RecordSources` →
  `Model.from_spec`. The spec reads nothing else from the network.
- **No rename layer (measured).** The model's variables and constraints carry
  the spec keys: `power`, `power_capacity_extendable`, `nodal_balance`, …
- **Same result as `n.optimize()` (measured).** The test network has 3 buses,
  6 snapshots of weight 2, 3 Generators (fixed, extendable, must-run), 1 Load,
  2 Links (fixed, extendable), 2 Stores (extendable with `max_hours`, fixed
  without). Every unit runs. The objective is 10814.17234262126 against
  10814.172342621263. The largest difference in `power` is 0.0.
- **Merged bounds (measured).** One `power_upper` and one `power_lower` cover
  fixed and extendable units of all types:
  `power <= p_max_pu * power_capacity`.
- **Capacity as an expression (measured).** `power_capacity` is
  `power_capacity_extendable` where extendable, `energy_capacity / max_hours`
  for a Store with finite `max_hours`, and `p_nom` otherwise.
- **The projection is thin (measured).** Per key, one SQL statement drops
  `attribute` and `breakpoint`, renames `value`, and broadcasts NULL axis
  values by `JOIN axis ON t.dim IS NULL OR t.dim = axis.dim`. A
  `QUALIFY row_number()` keeps the most specific row: a given row before a
  default, a given snapshot before NULL. The result goes to linopy as an Arrow
  table.

## What blocked, and the workarounds

**[F1] Case exclusivity cannot see through a relation (measured).** A `when:`
that reads `at(<param>, by=<relation>[...])` is refused:

```
Named expression 'connection_coefficient': cases 'input' and 'one_port' cannot
be told apart before the data arrives: it reads a condition through
'connection_entity', which only the data decides. Test this row, or precompute
the read as a boolean parameter and test that.
```

Adding `AND NOT at(sign, by=connection_entity[entity])` to the other case does
not help. The workaround keeps `when:` decidable (`connection_port == 0`) and
moves the relation read into `expression:`. A comparison of a relation with a
label works in a condition: `entity_ctype == 'Store'`.

**[F2] Overlapping cases must be narrowed by hand (measured).** For example:

```
Named expression 'power_capacity': cases 'extendable' and 'storage' both claim
the value where p_nom_extendable is true, entity_ctype[ctype] is 'Store',
max_hours is -inf.
```

The fix is `p_nom_extendable AND NOT storage`. In a flat spec, every case over
`entity` meets every type, so these checks fire more often than in the
per-component spec (inferred).

**[F3] An empty attribute arrives as text (measured).** The record types the
`value` column of an attribute without rows as `VARCHAR`, so linopy refuses
it:

```
SpecDataError: parameter 'e_initial' is declared 'float' and its values arrived
as 'str'.
```

The projection casts `value` to the dtype the record schema declares.

**[F4] The schema cannot say "not applicable" (measured).** `default_for` gives
a value for every type, also for types that lack the attribute:

| call | returns | correct |
|---|---|---|
| `default_for("max_hours", ctype="Generator")` | 1.0 (StorageUnit's) | no value |
| `default_for("entity.sign", ctype="Link")` | 1.0 | no value |
| `default_for("p_max_pu", ctype="Load")` | 1.0 | no value |

So the projection also reads which type owns which attribute from PyPSA's
component registry (`pypsa.components.types.get(ctype).defaults`). This is a
second data route, but static metadata only.

**[F5] The snapshot axis is a datetime (measured).** The spec must declare
`snapshot: {dtype: datetime}`. The per-component spec declares `str`.

## Task 2: defaults (D14)

- **The record leaves defaults out of entity attributes (measured).** The
  extendable `wind` has no `p_nom` row, and a Generator at `p_max_pu = 1` has
  no `p_max_pu` row.
- **Port attributes keep their defaults (measured, cause inferred).**
  `efficiency` has rows at 1.0 for Generators. `_per_port_long_rels` exports
  with `drop_defaults=False`.
- **Entity properties are dense (measured).** `sign` has a row for every
  entity, NaN for a Link.
- **Four numeric attributes differ by type (measured, from `default_by`):**

  | attribute | default | per type |
  |---|---|---|
  | `p_min_pu` | 0 | Store −1, StorageUnit −1 |
  | `max_hours` | 1 | Store ∞ |
  | `p_set` | none | Load 0 |
  | `entity.sign` | 1 | Load −1, ShuntImpedance −1 |

- **The fill is in the record layer (measured).** Default rows are a lower
  layer: NULL axes, priority 1. They broadcast by the same rule as given rows.
  Only types that own the attribute get one (F4). The spec's `missing:` now
  says only "not applicable": `absent`, or a neutral `0` / `false` where a sum
  or a condition reads it.

## Task 3: port labels (D15)

- **Labels (measured).** A `connection` is `"<entity>:<port>"`, for example
  `ac:1`. The label is unique, as a port is an integer and holds no `:`
  (inferred).
- **Relations (measured).** `connection_entity`, `connection_port` and
  `connection_bus` come from the `connection` struct and property.
- **Bus injection (measured).**

  ```yaml
  connection_coefficient:  # [snapshot, connection]
    cases:
      port0: {when: connection_port == 0,
              expression: "at(port0_sign, by=connection_entity[entity])"}
    otherwise: efficiency
  injection:               # [snapshot, bus]
    expression: >-
      sum(at(power, by=connection_entity[entity]) * connection_coefficient,
      over=connection, by=connection_bus[bus])
  ```

  `port0_sign` is `sign` for a one-port entity and −1 for a Link. A Link has no
  `sign` in the record, so the spec needs the `entity_ctype == 'Link'` case.
  The `efficiency` of a Generator sits at port 0 and is not read.

## Task 5: sparse variables over a subset dimension (I2)

The test adds a dimension `committable`, the relations `committable_entity`
(key `committable`) and `entity_committable` (key `entity`, `missing: absent`),
and a binary `status[snapshot, committable]`. The plain `power_upper` gets
`where: power_rated AND NOT entity_committable`.

| form | result |
|---|---|
| A. over `[snapshot, committable]`: `at(power, by=committable_entity[entity]) <= at(p_max_pu * p_nom, by=committable_entity[entity]) * status` | works (measured) |
| C. over `[snapshot, entity]`, `where: entity_committable`: `power <= p_max_pu * power_capacity * at(status, by=entity_committable[committable])` | works; `status` holds 1 × 6 cells, the constraint 6 rows; the objective is unchanged (measured) |
| D. as C with `sum(status, over=committable, by=committable_entity[entity])` and no `where:` | builds 30 rows: a unit that is not committable gets `power <= 0`. Silently wrong without a `where:` (measured) |
| E. as C with a bare `status` | refused (measured) |
| F. C for an extendable unit | refused, as the product holds two variables (measured) |

E fails with:

```
DimensionError: Constraint 'power_upper_committable': the expression carries
dims ['committable'] that are not in its dims: ['entity', 'snapshot']. Add them
to dims:, or sum them out.
```

F fails with:

```
NotImplementedError: constraint 'power_upper_committable': 5 row(s) multiply
two variables with a nonzero coefficient once the data is attached, the first
at entity='wind', snapshot=Timestamp('2020-01-01 00:00:00'); ... and linopy
carries a quadratic term in the objective only. Move the product into the
objective, or write the constraint so that at most one side of each product
holds a variable.
```

**Answer:** the language can mix `status[committable, snapshot]` with
`power[entity, snapshot]`. It needs both relation directions: `at(...,
by=entity_committable[committable])` to read a subset variable on `entity`, and
`at(..., by=committable_entity[entity])` the other way. A bare name never
crosses dimensions. F is the same limit as today: committable and extendable
needs a big-M form (inferred).

## Task 6: memory of one sparse variable

One variable with bounds 0 and 1, over `[snapshot, entity]` with a 1% `where:`
mask ("dense"), against the same variable over `[snapshot, committable]` with
the 1% subset ("subset"). "Held" is the `nbytes` of labels, lower and upper.
"Peak" is the `tracemalloc` peak during `Model.from_spec`. **All rows are
measured; nothing is extrapolated.**

| entities | snapshots | dense held (MiB) | dense peak (MiB) | subset held (MiB) | subset peak (MiB) |
|---:|---:|---:|---:|---:|---:|
| 1 000 | 876 | 16.7 | 27.0 | 0.17 | 0.25 |
| 1 000 | 2 190 | 41.8 | 49.6 | 0.42 | 0.41 |
| 1 000 | 8 760 | 167 | 162 | 1.67 | 1.23 |
| 5 000 | 8 760 | 835 | 764 | 8.35 | 5.88 |
| 10 000 | 876 | 167 | 163 | 1.67 | 1.92 |
| 10 000 | 2 190 | 418 | 389 | 4.18 | 3.55 |
| 10 000 | 8 760 | 1 671 | 1 517 | 16.7 | 11.7 |

- A cell costs 20 bytes: an `int32` label and two `float64` bounds (measured).
  Memory grows linearly in entities × snapshots, so the subset saves 99% (measured).
- Each constraint over such a variable adds at least the same again per term
  (inferred). A full commitment block (status, start-up, shut-down, about ten
  constraints) over 10 000 entities × 8 760 snapshots would hold over 20 GiB
  dense (guessed).

Method: `Model.from_spec` on a three-dimension toy spec in one process per
size, Python 3.13, linopy 0.10.0.post1.dev122.

## What the prototype leaves out

- `scenario`: the projection broadcasts it (tested on a stochastic record),
  but the spec has no `scenario` dimension, so a stochastic network does not
  build.
- Lines, Transformers, KVL, commitment, ramping, maintenance, piecewise
  curves (refused with `NotImplementedError`), `p_nom` = ∞, `p_nom_min/max`,
  `active`, build years, standing loss and Store efficiencies.
- A Load has a `power` variable fixed by `power_set`. This adds 6 variables
  and 6 constraints that the current build does not have.

## Changes needed for a go

1. **Ownership in the record schema.** It must say which types own an
   attribute (F4), for example an `applies_to` list. Then the record is the
   only route, also for metadata.
2. **Exclusivity through relations in mathspec**, or a documented pattern:
   decide `when:` on the key's own data, read relations only in `expression:`
   (F1).
3. **Subset dimensions from the record layer.** Each sparse feature
   (committable, ramp-limited, maintainable) needs a dimension and two
   relations. The record layer can make these from the flag attributes, so
   the network stays flat (inferred).
4. **The empty-relation dtype in datarecord** (F3), and a `scenario`
   dimension in the spec.
