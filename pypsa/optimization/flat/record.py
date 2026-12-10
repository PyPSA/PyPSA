# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Read the flat spec's data off a datarecord `WorkingRecord`, and set its results back.

The record's fragment (`datarecord.tools.mathspec.fragment`) is merged with
the flat spec, so a name the spec reads over other dimensions or another
dtype than the record holds is refused before any data moves. The data then
comes as Arrow tables (`datarecord.tools.mathspec.tables`). The record is
written under a schema that also declares the spec's subset dimensions and
results (`datarecord.tools.mathspec.widened`).
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import mathspec
import pyarrow as pa
from datarecord import WorkingRecord, Workspace
from datarecord.protocols import Flags
from datarecord.settle import settle
from datarecord.tools.mathspec import fragment, tables, widened
from duckdb import ColumnExpression as col
from duckdb import ConstantExpression as lit
from mathspec.program import MissingBy

from pypsa.optimization.piecewise import PiecewiseOptions

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import xarray as xr
    from datarecord.protocols import RecordLike
    from datarecord.schema import Schema
    from linopy import Model
    from mathspec.program import ParameterMissing, ParameterReading, Program
    from mathspec.spec import Spec

SPEC = Path(__file__).with_name("flat.yaml")
#: The patch that relaxes the unit commitment of the flat spec.
LINEARIZED_UC = Path(__file__).with_name("linearized_uc.yaml")
#: The sign of each curve's ordinate link: a cost is at least its curve, a delivery is on it.
CURVE_SIGNS = {
    "marginal_cost": ">=",
    "capital_cost": ">=",
    "efficiency": "==",
    "rate": "==",
}
#: The scenario a network without scenarios is run as, as `n.optimize()` runs it.
BASE_SCENARIO = "base"
#: The subset dimensions of `entity` selected by a flag attribute of the same name.
SUBSETS = ("committable", "maintainable")
#: The subset dimensions of `entity` selected by component type, with the types each holds.
TYPED_SUBSETS = {"storage": ("Store", "StorageUnit")}


def flat(
    linearized_unit_commitment: bool = False,
    piecewise_options: Sequence[PiecewiseOptions | Mapping[str, Any]] = (),
    overrides: Sequence[Path | str | Mapping[str, Any]] = (),
) -> Spec:
    """Return the flat spec, unmerged, patched as `n.optimize()` takes the three keywords.

    *linearized_unit_commitment* lays `LINEARIZED_UC` over it,
    *piecewise_options* the patch of `curve_methods`, and *overrides* each
    of its `mathspec.override` patches in turn: a YAML path, YAML text or a
    mapping. A patch names what it reads off the record under `given:`, and
    declares the relation `entity_<group>` of a user group with keys, which
    `as_members` stages.
    """
    options = (
        o if isinstance(o, PiecewiseOptions) else PiecewiseOptions(**o)
        for o in piecewise_options
    )
    base = _flat(linearized_unit_commitment, tuple(options))
    return mathspec.override(base, [*overrides]) if overrides else base


@cache
def _flat(
    linearized_unit_commitment: bool, options: tuple[PiecewiseOptions, ...]
) -> Spec:
    patches: list[Path | dict[str, Any]] = (
        [LINEARIZED_UC] if linearized_unit_commitment else []
    )
    if options:
        patches.append(curve_methods(mathspec.to_spec(SPEC), options))
    return mathspec.override(SPEC, patches) if patches else mathspec.to_spec(SPEC)


def curve_methods(spec: Spec, options: Sequence[PiecewiseOptions]) -> dict[str, Any]:
    """Return the patch of *spec* that states each cost curve by the method its option names.

    *spec* picks the method of a cost curve per entity, by the condition
    `<attribute>_as_lines`. An option moves the entities of its component:
    `lp` into the condition, `incremental` out of it. `auto` leaves the
    pick to the data, and so does an option for `efficiency` or `rate`,
    whose curves have one method.

    Raises
    ------
    NotImplementedError
        Where an option names units, sets `cumulative_attr`, names another
        method, or a sign other than the curve's: one entry states the curve
        of every component type, and its sign is the spec's text.
    ValueError
        Where an option names an attribute without a curve.

    """
    conditions: dict[str, str] = {}
    for option in options:
        label = f"{option.component}-{option.attribute}"
        if option.attribute not in CURVE_SIGNS:
            msg = f"No piecewise curve {label} to apply the option to."
            raise ValueError(msg)
        costly = f"{option.attribute}_as_lines" in spec.conditions
        methods = ("auto", "lp", "incremental") if costly else ("auto", "incremental")
        sign = CURVE_SIGNS[option.attribute]
        if (
            option.name
            or option.cumulative_attr is not None
            or option.sign != sign
            or option.method not in methods
        ):
            msg = (
                f"The piecewise option for {label} is not supported: give one for all units of the "
                f"component, with sign {sign!r} and a method of {methods}, without cumulative_attr."
            )
            raise NotImplementedError(msg)
        if not costly or option.method == "auto":
            continue
        name = f"{option.attribute}_as_lines"
        stated = conditions.get(name, spec.conditions[name].condition)
        of_type = f"entity_ctype == '{option.component}'"
        joined = f"OR {of_type}" if option.method == "lp" else f"AND NOT {of_type}"
        conditions[name] = f"({stated}) {joined}"
    return {"conditions": {n: {"condition": c} for n, c in conditions.items()}}


def contract(schema: Schema, spec: Spec | Path | Mapping[str, Any] = SPEC) -> Spec:
    """Return *spec* merged with the fragment of a record of *schema*, restricted to the names *spec* reads.

    Raises
    ------
    ValueError
        Where the record stores overrides of `n.optimize()`, which name the
        entries of another spec.

    """
    stored = sorted(schema.meta.get("registries", {}).get("overrides", {}))
    if stored:
        msg = (
            f"the record stores the overrides {stored}, which patch the spec of `n.optimize()`, "
            "not this one: unregister them and pass their flat form to `flat(overrides=...)`"
        )
        raise ValueError(msg)
    loaded = mathspec.to_spec(spec)
    reads = {*loaded.given.parameters, *loaded.relations}
    return mathspec.merge([fragment(schema, reads), loaded])


def working_record(source: RecordLike, program: Program, uri: str) -> WorkingRecord:
    """Write *source* at *uri* under a schema that also declares what *program* adds, and stage edits over it."""
    return WorkingRecord(Workspace.process().write(widened(source, program), uri))


def as_one_scenario(record: WorkingRecord) -> None:
    """Stage the one scenario `BASE_SCENARIO`, weighted 1, on a *record* that has none."""
    if record.dimensions["scenario"].limit(1).fetchall():
        return
    record.add("scenario", [BASE_SCENARIO])
    record.set("scenario_weight", 1.0, scenario=BASE_SCENARIO)


def as_subsets(record: WorkingRecord) -> None:
    """Stage each subset dimension the record declares: the entities whose flag of its name is true, or of its types."""
    for dim in (*SUBSETS, *TYPED_SUBSETS):
        if dim not in record.schema.dimensions:
            continue
        typed = TYPED_SUBSETS.get(dim)
        labels = _typed(record, typed) if typed else _flagged(record, dim)
        if not labels:
            continue
        if record.schema.over(dim):
            record.add(dim, [{"entity": e} for e in labels])
            continue
        record.add(dim, labels, entity=labels)
        if dim in record.schema.properties.get("entity", {}):
            record.set(f"entity.{dim}", dict(zip(labels, labels, strict=True)))


def as_members(record: WorkingRecord) -> None:
    """Stage the property `entity.<group>` of each user group with keys that the record declares it for.

    An entity is in the row of the group whose key cells equal the entity's
    own. Its own cell of a key is its property of that name, or else that
    property of its bus, where it has one port: an entity with several
    ports reaches no row through a bus, as in `n.optimize()`. The keys of a
    group are in the record's `meta`, where `n.to_datarecord()` writes them.

    Raises
    ------
    ValueError
        Where neither an entity nor a bus has a property named as a key.

    """
    properties = record.schema.properties
    groups = record.schema.meta.get("registries", {}).get("groups", {})
    for group, entry in groups.items():
        keys = entry.get("keys", ())
        if not keys or group not in properties.get("entity", {}):
            continue
        holders = {k: _holder(properties, group, k) for k in keys}
        at_one_bus = (
            record.properties["connection"]
            .aggregate(
                "connection.entity AS entity, any_value(bus) AS bus, count(*) AS ports"
            )
            .filter(col("ports") == lit(1))
            .set_alias("p")
        )
        own = ", ".join(f"{holders[k]}.{k} AS {k}" for k in keys)
        reached = (
            record.properties["entity"]
            .set_alias("e")
            .join(at_one_bus, "e.entity = p.entity", how="left")
            .join(record.properties["bus"].set_alias("b"), "b.bus = p.bus", how="left")
            .project(f"e.entity AS entity, {own}")
            .set_alias("o")
        )
        row = record.properties[group].set_alias("g")
        match = " AND ".join(f"o.{k} = g.{k}" for k in keys)
        rows = reached.join(row, match).project(f"o.entity, g.{group}").order("entity")
        members = dict(rows.fetchall())
        if members:
            record.set(f"entity.{group}", members)


def _holder(properties: Mapping[str, Mapping[str, Any]], group: str, key: str) -> str:
    """Return the alias of the table an entity's own cell of *key* is read off: `e`, the entity, or `b`, its bus."""
    for alias, subject in (("e", "entity"), ("b", "bus")):
        if key in properties.get(subject, {}):
            return alias
    msg = f"the group {group!r} has the key {key!r}, which is a property of no entity and of no bus"
    raise ValueError(msg)


def _typed(record: WorkingRecord, ctypes: tuple[str, ...]) -> list[str]:
    """Return the entities whose component type is one of *ctypes*, in label order."""
    rows = record.properties["entity"].filter(col("ctype").isin(*map(lit, ctypes)))
    return [e for (e,) in rows.project(col("entity")).order("entity").fetchall()]


def _flagged(record: WorkingRecord, flag: str) -> list[str]:
    """Return the entities whose bool attribute *flag* settles to true in any scenario, in label order."""
    rows = _settled(record, flag).filter(col("value")).project(col("entity"))
    return [e for (e,) in rows.distinct().order("entity").fetchall()]


def _settled(record: WorkingRecord, name: str) -> duckdb.DuckDBPyRelation:
    """Return the stored rows of attribute *name* over its dimensions, as columns of their names and `value`."""
    labels = {d: record.dimensions[d] for d in record.schema.dimensions_of(name)}
    held = record.flags().get(name, Flags(frozenset(), frozenset()))
    return settle(record.attributes[name], labels, held)


def sources(
    record: WorkingRecord,
    spec: Spec,
    committable_big_m: float | None = None,
    risk_preference: Mapping[str, float] | None = None,
) -> dict[str, pa.Table | float]:
    """Return the Arrow tables *spec*, merged by `contract`, reads off *record*, and a number per parameter without dims.

    *committable_big_m* is `n.optimize()`'s keyword of that name,
    *risk_preference* the network's `risk_preference`, which the record
    does not hold.
    """
    as_one_scenario(record)
    as_subsets(record)
    as_members(record)
    read: dict[str, pa.Table] = tables(record, spec.program)
    if "committable_big_m" in spec.program.parameters:
        read |= committed(read, spec.program, committable_big_m)
    if "cycle_branch" in spec.program.dimensions:
        read |= cycles(read, spec.program)
        as_cycles(record, read["cycle_branch"])
    if "delay_source" in spec.program.relations:
        read |= delays(read, spec.program)
    if "snapshot_position" in spec.program.parameters:
        read |= positions(read["snapshot"])
    if "up_time_window" in spec.program.parameters:
        read |= windows(read, spec.program)
    if "maintenance_cover" in spec.program.relations:
        read |= maintenance_windows(read, spec.program)
    if "global_constraint_weight" in spec.program.parameters:
        read |= limits(record, read)
    if "connection_committable" in spec.program.relations:
        read |= switched(read)
    return read | curve_values(read, spec.program) | risk(risk_preference)


def risk(preference: Mapping[str, float] | None) -> dict[str, float]:
    """Return `cvar_alpha` and `cvar_omega` of *preference*, a network's `risk_preference`; zeros without one.

    A parameter without dims takes one number, not a table.
    """
    held = preference or {}
    return {f"cvar_{key}": float(held.get(key, 0)) for key in ("alpha", "omega")}


def switched(read: Mapping[str, pa.Table]) -> dict[str, pa.Table]:
    """Return `connection_committable`: the committable each connection's entity is, where it is one.

    The gate of a piecewise curve walks one relation, and a connection
    reaches its status through two: its entity, then `entity_committable`.
    """
    if "entity_committable" not in read:
        return {}
    con = duckdb.connect()
    con.register("connection", read["connection"])
    con.register("entity_committable", read["entity_committable"])
    rows = con.sql(
        "SELECT entity, port, committable FROM connection JOIN entity_committable USING (entity) ORDER BY ALL"
    )
    return {"connection_committable": rows.to_arrow_table()}


#: The value a derived curve parameter `<attribute>_<kind>` holds at a breakpoint, by its kind, as SQL
#: over the abscissa `x` and the ordinate `y` of the attribute's curve.
CURVE_VALUES = {
    "cumulative": "coalesce(sum((x - lag_x) * y) OVER (PARTITION BY {keys} ORDER BY breakpoint), 0)",
    "delivery": "x * y",
    "primary": "CASE WHEN x = 0 OR y = 0 THEN 0 ELSE x / y END",
}


def curve_values(read: Mapping[str, pa.Table], program: Program) -> dict[str, pa.Table]:
    """Return each `<attribute>_<kind>` *program* declares, a kind of `CURVE_VALUES`, off the attribute's curve.

    A piecewise link reads its values from a parameter, not from an
    expression, so the spec cannot state them. `cumulative` is a cost: zero
    at the first breakpoint, then summed over the segments, each its width
    times the curve's value at its upper end.
    """
    con = duckdb.connect()
    out = {}
    for name in program.parameters:
        attribute, _, kind = name.rpartition("_")
        x, y = f"{attribute}_breakpoint", f"{attribute}_curve"
        if kind not in CURVE_VALUES or y not in read:
            continue
        con.register(x, read[x])
        con.register(y, read[y])
        keys = ", ".join(c for c in read[x].column_names if c not in (x, "breakpoint"))
        rows = con.sql(
            f"""
            WITH corner AS (
                SELECT {keys}, breakpoint, {x} AS x, {y} AS y,
                    lag({x}) OVER (PARTITION BY {keys} ORDER BY breakpoint) AS lag_x
                FROM {x} JOIN {y} USING ({keys}, breakpoint)
            )
            SELECT {keys}, breakpoint, {CURVE_VALUES[kind].format(keys=keys)} AS {name}
            FROM corner
            ORDER BY ALL
            """  # noqa: S608
        )
        out[name] = rows.to_arrow_table()
    return out


def limits(record: WorkingRecord, read: Mapping[str, pa.Table]) -> dict[str, pa.Table]:
    """Return `global_constraint_weight`: what each global constraint counts each entity with.

    A row's `carrier_attribute`, the schema's default where it stores none,
    names a carrier attribute in a `primary_energy` row, and each entity of
    a carrier counts with that attribute's value where it is not zero. In
    another row it names a carrier, or carriers in a list as
    `[AC, DC]` in a transmission row, and each of their entities counts
    with one. A `tech_capacity_expansion_limit` row with a bus counts only
    the entities whose port 0 is at it. A Line, a Link or a Store that
    names no carrier has the carrier of the bus at its port 0, as
    `n.calculate_dependent_values()` gives it.

    Raises
    ------
    ValueError
        Where a `primary_energy` row names what is no attribute over
        `carrier`, or over `carrier` and `scenario`.

    """
    con = duckdb.connect()
    for name in (
        "scenario",
        "global_constraint",
        "global_constraint_type",
        "global_constraint_bus",
        "carrier_attribute",
        "entity_ctype",
        "entity_carrier",
        "connection_bus",
        "bus_carrier",
    ):
        con.register(name, read[name])
    con.execute(
        """
        CREATE TABLE member AS
        SELECT entity, p.bus,
            coalesce(e.carrier, CASE WHEN ctype IN ('Line', 'Link', 'Store') THEN b.carrier END) AS carrier
        FROM entity_ctype
        LEFT JOIN entity_carrier e USING (entity)
        LEFT JOIN (SELECT entity, bus FROM connection_bus WHERE port = 0) p USING (entity)
        LEFT JOIN bus_carrier b USING (bus)
        """
    )
    con.execute(
        """
        CREATE TABLE constraint_row AS
        SELECT s.scenario, global_constraint, t.global_constraint_type AS kind, b.bus,
            coalesce(a.carrier_attribute, $named) AS named
        FROM scenario s CROSS JOIN global_constraint
        JOIN global_constraint_type t USING (global_constraint)
        LEFT JOIN global_constraint_bus b USING (global_constraint)
        LEFT JOIN carrier_attribute a
            ON a.scenario = s.scenario AND a.global_constraint = t.global_constraint
        """,
        {"named": record.schema.attributes["carrier_attribute"].default},
    )
    con.execute(
        "CREATE TABLE carrier_value (attribute VARCHAR, scenario VARCHAR, carrier VARCHAR, value DOUBLE)"
    )
    named = con.sql(
        "SELECT DISTINCT named FROM constraint_row WHERE kind = 'primary_energy' ORDER BY named"
    )
    for (attribute,) in named.fetchall():
        dims = _carrier_dims(record, attribute)
        con.register("held", _settled(record, attribute).to_arrow_table())
        scenario = (
            "JOIN scenario USING (scenario)"
            if "scenario" in dims
            else "CROSS JOIN scenario"
        )
        con.execute(
            f"INSERT INTO carrier_value SELECT $attribute, scenario, carrier, value FROM held {scenario}",  # noqa: S608
            {"attribute": attribute},
        )
        con.unregister("held")
    weight = con.sql(
        """
        WITH counted AS (
            SELECT r.scenario, r.global_constraint, v.carrier, v.value AS weight
            FROM constraint_row r
            JOIN carrier_value v ON v.attribute = r.named AND v.scenario = r.scenario
            WHERE r.kind = 'primary_energy' AND v.value <> 0
            UNION ALL
            SELECT scenario, global_constraint, trim(unnest(string_split(
                regexp_replace(named, '[\\[\\]()]', '', 'g'), ','))), 1
            FROM constraint_row WHERE kind LIKE 'transmission_%'
            UNION ALL
            SELECT scenario, global_constraint, named, 1
            FROM constraint_row WHERE kind IN ('operational_limit', 'tech_capacity_expansion_limit')
        )
        SELECT k.scenario, k.global_constraint, e.entity, k.weight::DOUBLE AS global_constraint_weight
        FROM counted k JOIN constraint_row r USING (scenario, global_constraint)
        JOIN member e USING (carrier)
        WHERE r.kind <> 'tech_capacity_expansion_limit' OR r.bus IS NULL OR r.bus = e.bus
        ORDER BY ALL
        """
    )
    return {"global_constraint_weight": weight.to_arrow_table()}


def _carrier_dims(record: WorkingRecord, attribute: str) -> tuple[str, ...]:
    """Return the dimensions of *attribute*, which a `primary_energy` row names.

    Raises
    ------
    ValueError
        Where the record declares no such attribute, or one over other
        dimensions than `carrier` and `scenario`.

    """
    if attribute in record.schema.attributes:
        dims = record.schema.dimensions_of(attribute)
        if "carrier" in dims and {*dims} <= {"carrier", "scenario"}:
            return dims
    msg = f"a `primary_energy` global constraint names {attribute!r}, which is no attribute of the carriers"
    raise ValueError(msg)


def positions(snapshots: pa.Table) -> dict[str, pa.Table]:
    """Return `snapshot_position`: the place of each of *snapshots* in the horizon, zero at the first."""
    position = pa.array(range(snapshots.num_rows), pa.int64())
    return {"snapshot_position": snapshots.append_column("snapshot_position", position)}


def delays(read: Mapping[str, pa.Table], program: Program) -> dict[str, pa.Table]:
    """Return `delay_source`: the snapshot whose power each delayed connection delivers at each snapshot.

    As `Components.get_delay_source_indexer` picks it: a snapshot starts
    where the `snapshot_weighting_generators` before it end. The source of
    a snapshot is the latest one that starts no later than `delay` before
    it, counted around the horizon where `cyclic_delay` holds. Otherwise a
    snapshot that starts earlier than `delay` has no source.

    Raises
    ------
    ValueError
        Where a cyclic delay meets a horizon of no length.

    """
    con = duckdb.connect()
    snapshots = read["snapshot"]
    position = pa.array(range(snapshots.num_rows), pa.int64())
    con.register("snapshot", snapshots.append_column("position", position))
    for name in ("connection", "snapshot_weighting_generators"):
        con.register(name, read[name])
    for name in ("delay", "cyclic_delay"):
        if name in read:
            con.register(name, read[name])
        else:
            con.execute(
                f"CREATE TABLE {name} AS SELECT *, NULL::BIGINT AS {name} FROM connection WHERE false"  # noqa: S608
            )
    con.execute(
        """
        CREATE TABLE clock AS
        SELECT snapshot, position, sum(w.snapshot_weighting_generators) OVER () AS horizon,
            coalesce(sum(w.snapshot_weighting_generators) OVER (
                ORDER BY position ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ), 0) AS start
        FROM snapshot JOIN snapshot_weighting_generators w USING (snapshot)
        """
    )
    con.execute(
        """
        CREATE TABLE due AS
        SELECT d.entity, d.port, t.snapshot, t.horizon, coalesce(c.cyclic_delay, $cyclic) AS cyclic,
            t.start - d.delay AS sent
        FROM delay d LEFT JOIN cyclic_delay c USING (entity, port) CROSS JOIN clock t
        WHERE d.delay > 0
        """,
        {"cyclic": program.parameters["cyclic_delay"].missing},
    )
    if con.sql("SELECT 1 FROM due WHERE cyclic AND horizon <= 0 LIMIT 1").fetchall():
        msg = "a cyclic delay needs a positive total of `snapshot_weighting_generators`"
        raise ValueError(msg)
    source = con.sql(
        """
        WITH wrapped AS (
            SELECT entity, port, snapshot,
                CASE WHEN cyclic THEN sent - floor(sent / horizon) * horizon ELSE sent END AS sent
            FROM due
        )
        SELECT u.entity, u.port, u.snapshot, arg_max(s.snapshot, s.position) AS source
        FROM wrapped u JOIN clock s ON s.start <= u.sent
        GROUP BY u.entity, u.port, u.snapshot
        ORDER BY u.entity, u.port, u.snapshot
        """
    )
    return {"delay_source": source.to_arrow_table()}


def windows(read: Mapping[str, pa.Table], program: Program) -> dict[str, pa.Table]:
    """Return `up_time_window` and `down_time_window` of the committable entities.

    Each is the entity's `min_up_time` or `min_down_time`, at most the number
    of snapshots: a longer window reads nothing more, and linopy refuses one.
    """
    con = duckdb.connect()
    for name, table in read.items():
        con.register(name, table)
    key = _units(con, read)
    out = {}
    for kind in ("up", "down"):
        name, window = f"min_{kind}_time", f"{kind}_time_window"
        rows = con.sql(
            f"""
            SELECT s.scenario, u.key AS {key}, least(
                coalesce(t.{name}, {_number(program.parameters[name].missing)}),
                (SELECT count(*) FROM snapshot)
            )::BIGINT AS {window}
            FROM unit u CROSS JOIN scenario s
            LEFT JOIN {name} t ON t.scenario = s.scenario AND t.entity = u.entity
            ORDER BY ALL
            """  # noqa: S608
        )
        out[window] = rows.to_arrow_table()
    return out


def maintenance_windows(
    read: Mapping[str, pa.Table], program: Program
) -> dict[str, pa.Table]:
    """Return `maintenance_cover` and `maintenance_start_blocked` of the maintainable entities.

    As `n.optimize()` finds them: an event that starts in a snapshot covers
    it and the snapshots after, until their `snapshot_weighting_generators`
    reach `maintenance_duration`, at most to the end of the horizon. No
    event may start where the horizon ends before it reaches the duration.
    """
    con = duckdb.connect()
    for name, table in read.items():
        con.register(name, table)
    key = _units(con, read, "maintainable")
    duration = _number(program.parameters["maintenance_duration"].missing)
    if "maintenance_duration" not in read:
        con.execute(
            "CREATE TABLE maintenance_duration AS "
            "SELECT scenario, key AS entity, NULL::DOUBLE AS maintenance_duration "
            "FROM scenario CROSS JOIN unit WHERE false"
        )
    con.execute(
        """
        CREATE TABLE clock AS
        SELECT n.snapshot, row_number() OVER (ORDER BY n.snapshot) - 1 AS position,
            sum(w.snapshot_weighting_generators) OVER (ORDER BY n.snapshot) AS reached,
            coalesce(sum(w.snapshot_weighting_generators) OVER (
                ORDER BY n.snapshot ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ), 0) AS begun
        FROM snapshot n JOIN snapshot_weighting_generators w USING (snapshot)
        """
    )
    con.execute(
        f"""
        CREATE TABLE event AS
        SELECT s.scenario, u.key, t.snapshot AS start, t.position, (
            SELECT min(e.position) FROM clock e
            WHERE e.reached >= t.begun + coalesce(d.maintenance_duration, {duration}) * (1 - 1e-6)
        ) AS ends
        FROM unit u CROSS JOIN scenario s CROSS JOIN clock t
        LEFT JOIN maintenance_duration d ON d.scenario = s.scenario AND d.entity = u.entity
        """  # noqa: S608
    )
    cover = con.sql(
        f"""
        SELECT v.scenario, v.key AS {key}, v.start, c.snapshot AS covered
        FROM event v JOIN clock c
            ON c.position BETWEEN v.position AND coalesce(v.ends, (SELECT max(position) FROM clock))
        ORDER BY ALL
        """  # noqa: S608
    )
    blocked = con.sql(
        f"""
        SELECT scenario, start AS snapshot, key AS {key}, ends IS NULL AS maintenance_start_blocked
        FROM event ORDER BY ALL
        """  # noqa: S608
    )
    return {
        "maintenance_cover": cover.to_arrow_table(),
        "maintenance_start_blocked": blocked.to_arrow_table(),
    }


def _units(
    con: duckdb.DuckDBPyConnection,
    read: Mapping[str, pa.Table],
    subset: str = "committable",
) -> str:
    """Create the table `unit`, each *subset* label's `key` and `entity`, and return the name of the key's column."""
    key = read[subset].column_names[0]
    con.execute(
        f"CREATE TABLE unit AS SELECT entity AS key, entity FROM {subset}"  # noqa: S608
        if key == "entity"
        else f"CREATE TABLE unit AS SELECT {subset} AS key, entity FROM {subset}_entity"  # noqa: S608
    )
    return key


def as_cycles(record: WorkingRecord, basis: pa.Table) -> None:
    """Stage the cycles of *basis* and the branches of each, so a result over `cycle` can be set."""
    if not basis.num_rows:
        return
    record.add("cycle", basis["cycle"].unique().to_pylist())
    record.add("cycle_branch", basis.to_pylist())


def cycles(read: Mapping[str, pa.Table], program: Program) -> dict[str, pa.Table]:
    """Return a cycle basis of the passive branches, with each branch's sign and signed impedance in its cycles.

    The Lines and Transformers span a breadth-first tree over the buses of
    each sub-network, rooted at its first bus by name. Each branch off the
    tree closes one cycle with the tree paths of its two buses, and runs
    along it from its `bus0` to its `bus1`. A branch weighs its per-unit
    series impedance as `n.calculate_dependent_values()` derives it, in the
    first scenario: `x / v_nom**2` of a Line and `x / s_nom * tap_ratio` of
    a Transformer where the root bus's carrier is AC, the same of `r`
    otherwise.

    Raises
    ------
    ValueError
        Where a Line or Transformer has a type: its impedance follows from
        the type's rows, which are not read.

    """
    con = duckdb.connect()
    for name, table in read.items():
        con.register(name, table)
    for name in ("x", "r", "tap_ratio", "s_nom", "v_nom", "entity_type"):
        _first(con, name, program, held=name in read)
    con.execute(
        """
        CREATE TABLE branch AS
        SELECT entity, c0.bus AS bus0, c1.bus AS bus1, kind.v AS kind, x.v AS x, r.v AS r,
            CASE ctype WHEN 'Line' THEN 1 / v.v ** 2 ELSE tap.v / s.v END AS per_unit
        FROM entity_ctype
        JOIN (SELECT entity, bus FROM connection_bus WHERE port = 0) c0 USING (entity)
        JOIN (SELECT entity, bus FROM connection_bus WHERE port = 1) c1 USING (entity)
        JOIN first_x x USING (entity) JOIN first_r r USING (entity)
        JOIN first_tap_ratio tap USING (entity) JOIN first_s_nom s USING (entity)
        JOIN first_entity_type kind USING (entity)
        JOIN first_v_nom v ON v.bus = c0.bus
        WHERE ctype IN ('Line', 'Transformer')
        """
    )
    typed = [
        e for (e,) in con.sql("SELECT entity FROM branch WHERE kind <> ''").fetchall()
    ]
    if typed:
        msg = f"the impedance of {len(typed)} passive branch(es) with a type is not derived: {typed[:3]}"
        raise ValueError(msg)
    con.execute(
        """
        CREATE TABLE edge AS
        SELECT entity, bus0 AS parent, bus1 AS bus, 1 AS dir FROM branch
        UNION ALL SELECT entity, bus1, bus0, -1 FROM branch
        """
    )
    con.execute(
        """
        CREATE TABLE tree AS
        WITH RECURSIVE tree(bus, reach) USING KEY (bus) AS (
            SELECT DISTINCT bus, {'root': bus, 'depth': 0, 'entity': NULL::VARCHAR, 'parent': NULL::VARCHAR, 'dir': 0}
            FROM edge
            UNION
            SELECT e.bus, min({'root': w.reach.root, 'depth': w.reach.depth + 1,
                'entity': e.entity, 'parent': e.parent, 'dir': e.dir})
            FROM tree w JOIN edge e ON e.parent = w.bus JOIN recurring.tree held ON held.bus = e.bus
            WHERE (w.reach.root, w.reach.depth + 1) < (held.reach.root, held.reach.depth)
            GROUP BY e.bus
        )
        SELECT bus, unnest(reach) FROM tree
        """
    )
    con.execute(
        """
        CREATE TABLE weight AS
        WITH RECURSIVE chord AS (
            SELECT row_number() OVER (ORDER BY entity) - 1 AS cycle, entity, bus0, bus1
            FROM branch WHERE entity NOT IN (SELECT entity FROM tree WHERE entity IS NOT NULL)
        ), walk(cycle, bus, side) AS (
            SELECT cycle, bus1, 1 FROM chord
            UNION ALL SELECT cycle, bus0, -1 FROM chord
            UNION ALL
            SELECT w.cycle, t.parent, w.side FROM walk w JOIN tree t USING (bus)
            WHERE t.parent IS NOT NULL
        ), sign AS (
            SELECT cycle, entity, 1 AS sign FROM chord
            UNION ALL
            SELECT w.cycle, t.entity, -sum(w.side * t.dir)
            FROM walk w JOIN tree t USING (bus) WHERE t.entity IS NOT NULL
            GROUP BY ALL HAVING sum(w.side * t.dir) <> 0
        )
        SELECT s.cycle, s.entity, s.sign AS cycle_sign, s.sign * b.per_unit
            * CASE c.carrier WHEN 'AC' THEN b.x ELSE b.r END AS cycle_weight
        FROM sign s JOIN branch b USING (entity)
        JOIN tree t ON t.bus = b.bus0 JOIN bus_carrier c ON c.bus = t.root
        ORDER BY s.cycle, s.entity
        """
    )
    weight = con.table("weight")
    members = ("cycle", "entity")
    return {
        "cycle": weight.project("cycle").distinct().order("cycle").to_arrow_table(),
        "cycle_branch": weight.project(*members).to_arrow_table(),
        "cycle_sign": weight.project(*members, "cycle_sign").to_arrow_table(),
        "cycle_weight": weight.project(*members, "cycle_weight").to_arrow_table(),
    }


def committed(
    read: Mapping[str, pa.Table], program: Program, big_m: float | None = None
) -> dict[str, pa.Table]:
    """Return `committable_big_m` and `p_min_pu_nonneg` of the committable entities, as `n.optimize()` derives them.

    The big M of an entity is `p_nom_max` times its largest `p_max_pu` where
    `p_nom_max` is finite and positive, else *big_m* times that `p_max_pu`.
    Without *big_m*, it is ten times the largest of the peak total `p_set`
    of the Loads and the finite positive `p_nom` and `p_nom_max` of the
    entities of the same type, or 1e6 where that is not positive.

    Raises
    ------
    ValueError
        Where *big_m* is not finite and positive.

    """
    if big_m is not None and not 0 < big_m < math.inf:
        msg = f"committable_big_m must be finite and positive, got {big_m}"
        raise ValueError(msg)
    con = duckdb.connect()
    for name, table in read.items():
        con.register(name, table)
    key = _units(con, read)
    hi, lo, nom_max = (
        _reading(program.parameters[n].missing)
        for n in ("p_max_pu", "p_min_pu", "p_nom_max")
    )
    con.execute(
        f"""
        CREATE TABLE pu AS
        SELECT s.scenario, u.key, u.entity, t.ctype,
            coalesce(max(coalesce(hi.p_max_pu, {hi})), 1) AS hi,
            bool_and(coalesce(lo.p_min_pu, {lo}) >= 0) AS nonneg,
            any_value(coalesce(m.p_nom_max, {nom_max})) AS nom_max
        FROM unit u JOIN entity_ctype t USING (entity)
        CROSS JOIN scenario s CROSS JOIN snapshot n
        LEFT JOIN p_max_pu hi
            ON hi.scenario = s.scenario AND hi.snapshot = n.snapshot AND hi.entity = u.entity
        LEFT JOIN p_min_pu lo
            ON lo.scenario = s.scenario AND lo.snapshot = n.snapshot AND lo.entity = u.entity
        LEFT JOIN p_nom_max m ON m.scenario = s.scenario AND m.entity = u.entity
        GROUP BY ALL
        """  # noqa: S608
    )
    con.execute(
        """
        CREATE TABLE scale AS
        WITH load AS (
            SELECT n.snapshot, coalesce(sum(p.p_set), 0) AS total
            FROM snapshot n LEFT JOIN (
                SELECT p_set.* FROM p_set JOIN entity_ctype USING (entity) WHERE ctype = 'Load'
            ) p USING (snapshot)
            GROUP BY n.snapshot
        ), rated AS (
            SELECT t.ctype,
                max(n.p_nom) FILTER (isfinite(n.p_nom) AND n.p_nom > 0) AS nom,
                max(m.p_nom_max) FILTER (isfinite(m.p_nom_max) AND m.p_nom_max > 0) AS nom_max
            FROM entity_ctype t
            LEFT JOIN p_nom n USING (entity) LEFT JOIN p_nom_max m USING (entity)
            GROUP BY t.ctype
        ), fallback AS (
            SELECT r.ctype, 10 * greatest(
                (SELECT coalesce(max(abs(total)), 0) FROM load),
                coalesce(r.nom, 0), coalesce(r.nom_max, 0)
            ) AS f
            FROM rated r
        )
        SELECT ctype, coalesce($big_m, CASE WHEN isfinite(f) AND f > 0 THEN f ELSE 1e6 END) AS v
        FROM fallback
        """,
        {"big_m": big_m},
    )
    big = con.sql(
        """
        SELECT pu.scenario, pu.key, pu.hi * CASE
            WHEN isfinite(pu.nom_max) AND pu.nom_max > 0 THEN pu.nom_max ELSE c.v
        END AS committable_big_m
        FROM pu JOIN scale c USING (ctype)
        """
    ).to_arrow_table()
    nonneg = con.sql(
        "SELECT key, bool_and(nonneg) AS p_min_pu_nonneg FROM pu GROUP BY key"
    ).to_arrow_table()
    return {
        "committable_big_m": big.rename_columns(["scenario", key, "committable_big_m"]),
        "p_min_pu_nonneg": nonneg.rename_columns([key, "p_min_pu_nonneg"]),
    }


def _first(
    con: duckdb.DuckDBPyConnection, name: str, program: Program, held: bool
) -> None:
    """Create the table `first_<name>`: parameter *name* over its dims but `scenario`, of the first scenario, as column `v`, a missing row filled.

    *held* says whether the table *name* is registered; a parameter the
    record holds no rows of has none.
    """
    parameter = program.parameters[name]
    dims = [d for d in parameter.dims if d != "scenario"]
    keys, grid = ", ".join(dims), " CROSS JOIN ".join(dims)
    fill = "''" if parameter.dtype == "str" else _number(parameter.missing)
    rows = f"SELECT *, NULL AS {name} FROM {grid} WHERE false"  # noqa: S608
    if held:
        rows = f"SELECT * FROM {name}"  # noqa: S608
    if held and "scenario" in parameter.dims:
        rows += " WHERE scenario = (SELECT first(scenario) FROM scenario)"
    con.execute(
        f"CREATE TABLE first_{name} AS SELECT {keys}, coalesce({name}, {fill}) AS v "  # noqa: S608
        f"FROM {grid} LEFT JOIN ({rows}) USING ({keys})"
    )


def _reading(missing: ParameterMissing) -> str:
    """Return the SQL value a missing row reads as, by `t.ctype` where *missing* reads per component type.

    Raises
    ------
    ValueError
        Where *missing* reads per label of another relation than `entity_ctype`.

    """
    if not isinstance(missing, MissingBy):
        return _number(missing)
    if missing.by != "entity_ctype":
        msg = f"a missing row read by {missing.by!r} is not supported, only by 'entity_ctype'"
        raise ValueError(msg)
    arms = " ".join(
        f"WHEN '{label}' THEN {_number(value)}" for label, value in missing.fill.items()
    )
    return f"CASE t.ctype {arms} ELSE {_number(missing.otherwise)} END"


def _number(reading: ParameterReading) -> str:
    """Return *reading* as a SQL double, NULL where it is no number."""
    if isinstance(reading, str):
        return "NULL"
    return f"CAST('{float(reading)}' AS DOUBLE)"


def set_results(record: WorkingRecord, model: Model) -> None:
    """Set each variable's solution and each constraint's dual into *record*, under its name and over its dims."""
    for name in (
        model.variables.labels.data_vars.keys() & record.schema.attributes.keys()
    ):
        _set(record, name, model.variables[name].solution)
    duals = model.constraints.dual
    for name in duals.data_vars.keys() & record.schema.attributes.keys():
        if duals[name].notnull().any():
            _set(record, name, duals[name])


def _set(record: WorkingRecord, name: str, values: xr.DataArray) -> None:
    if not values.dims:
        if values.notnull():
            record.set(name, float(values))
        return
    frame = values.rename("value").to_dataframe().reset_index().dropna()
    if frame.empty:
        return
    for dim in record.schema.dimensions_of(name):
        over = record.schema.over(dim)
        if over:
            frame[dim] = [dict(zip(over, t, strict=True)) for t in frame[dim]]
    record.set(name, frame[[*values.dims, "value"]])
