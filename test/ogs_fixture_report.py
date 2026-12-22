# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Load every Open Grid Schemas fixture through the OGS composite library and report what fails.

Run it from the repository root or from anywhere outside the repository's
parent (where the `pypsa` checkout would shadow the package)::

    python test/ogs_fixture_report.py [--markdown out.md] [--sienna PATH]

It is a report, not a test: it never fails, it prints one table per fixture
family. The fixture roots default to the sienna-platform checkout next to the
repository and can be set with `--sienna`.

Outcomes, in pipeline order (the first failing stage wins):

- `version check`: `check_schema_version` refused the document;
- `unknown type`: a type is neither translated nor in `ignore.yaml`;
- `validation`: `OGSchemas.validate` rejected a component;
- `missing reference`: a reference names an id the documents lack (expected
  for a component fixture fed alone; not a library failure);
- `translation`: the field maps, hooks or indexing raised;
- `n.add`: registering, adding or grouping on the network raised;
- `optimize`: the optimisation raised or did not end `ok`;
- `ok`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import logging
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

from pypsa.composite_lib import OGSchemas  # noqa: E402
from pypsa.composite_lib.ogs import refs, versioning  # noqa: E402
from pypsa.composite_lib.ogs.reader import (  # noqa: E402
    PortfolioFile,
    SystemFile,
    open_file,
)

DEFAULT_SIENNA = Path(__file__).resolve().parents[2] / "sienna-platform"

#: Component fixture stem -> (OGS type, slot, expected acceptance), after
#: siennaschemas `scripts/validate_fixtures.py::COMPONENT`. Slot is where the
#: object lives in a document: `components`, `supplemental_attributes`, or
#: `ofl` (an `OperationalFlowLimit`, embedded in a Line).
COMPONENTS: dict[str, tuple[str, str, bool]] = {
    "ofl_valid": ("Line", "ofl", True),
    "ofl_negative": ("Line", "ofl", False),
    "ofl_half": ("Line", "ofl", False),
    "line_with_ofl": ("Line", "components", True),
    "line_without_ofl": ("Line", "components", True),
    "area_with_interchange": ("Area", "components", True),
    "area_null_interchange": ("Area", "components", True),
    "series_compensator_fixed": ("SeriesCompensator", "components", True),
    "series_compensator_bypassed": ("SeriesCompensator", "components", True),
    "data_source_offset": ("DataSource", "supplemental_attributes", True),
    "data_source_published_null": ("DataSource", "supplemental_attributes", True),
    "data_source_zoneless": ("DataSource", "supplemental_attributes", False),
    "data_source_published_zoneless": ("DataSource", "supplemental_attributes", False),
    "acbus_pq_with_setpoint": ("ACBus", "components", True),
    "acbus_null_setpoint": ("ACBus", "components", True),
    "synchronous_condenser_remote_regulated": (
        "SynchronousCondenser",
        "components",
        True,
    ),
    "synchronous_condenser_local_regulated": (
        "SynchronousCondenser",
        "components",
        True,
    ),
    "synchronous_condenser_regulated_bus_name": (
        "SynchronousCondenser",
        "components",
        False,
    ),
    "transformer_circuit_remote_regulated": ("TransformerCircuit", "components", True),
    "transformer_circuit_unknown_orientation": (
        "TransformerCircuit",
        "components",
        False,
    ),
    "transformer_circuit_orientation_without_bus": (
        "TransformerCircuit",
        "components",
        False,
    ),
    "hydro_power_plant_with_unit_group": (
        "HydroPowerPlant",
        "supplemental_attributes",
        True,
    ),
    "hydro_power_plant_bad_unit_group": (
        "HydroPowerPlant",
        "supplemental_attributes",
        False,
    ),
    "hydro_power_plant_bad_unit_group_key": (
        "HydroPowerPlant",
        "supplemental_attributes",
        False,
    ),
}

#: Time series association fixtures -> expected acceptance by the schema,
#: after `validate_fixtures.py::POSITIVE` and `NEGATIVE`.
TIME_SERIES: dict[str, bool] = {
    "single_time_series": True,
    "non_sequential_time_series": True,
    "deterministic": True,
    "deterministic_single_time_series": True,
    "probabilistic": True,
    "scenarios": True,
    "invalid_single_missing_resolution": False,
    "invalid_reserved_feature_name": False,
    "invalid_nonsequential_with_resolution": True,
    "timestamp_zoneless_local": True,
    "timestamp_utc_plus_zero": True,
    "timestamp_unspecified_local": True,
    "timestamp_unspecified_offset": True,
    "invalid_timestamp_zoneless_with_offset": False,
    "invalid_timestamp_utc_nonzero_offset": False,
    "invalid_timestamp_utc_unknown_offset": False,
    "invalid_timestamp_zone_without_offset": False,
    "invalid_timestamp_trailing_newline": False,
    "invalid_timestamp_microseconds": False,
    "invalid_timestamp_lowercase_separator": False,
    "invalid_timestamp_space_separator": False,
}

EMPTY_TABLES = (
    "supplemental_attributes",
    "supplemental_attribute_associations",
    "plant_associations",
    "combined_cycle_associations",
    "service_associations",
    "time_series_associations",
)


# -- classifying errors ---------------------------------------------------------


def first_line(e: BaseException) -> str:
    """Return the exception type and the first line of its message."""
    s = [x.strip() for x in str(e).strip().splitlines()]
    head = s[0] if s else ""
    if head.endswith(":") and len(s) > 1:  # a list of errors: show the first
        head = f"{head} {s[1]}"
    return f"{type(e).__name__}: {head}"[:260]


def classify(e: BaseException, stage: str) -> str:
    """Return the outcome an exception stands for, from its type, text and traceback."""
    msg = str(e)
    if isinstance(e, versioning.SchemaVersionError):
        return "version check"
    if "neither translates nor ignores" in msg:
        return "unknown type"
    if isinstance(e, OSError):
        return "missing file"
    frames = [(Path(f.filename), f.name) for f in traceback.extract_tb(e.__traceback__)]
    if any(name == "validate" and p.name == "library.py" for p, name in frames):
        return "validation"
    if "which no component of the documents has" in msg or "has no PyPSA name" in msg:
        return "missing reference"
    if stage == "optimize":
        return (
            "no objective"
            if "Objective function could not be created" in msg
            else "optimize"
        )
    ogs = [p for p, _ in frames if "composite_lib" in p.parts]
    inner = frames[-1][0] if frames else Path()
    if stage == "build":
        if "composite_lib" in inner.parts and inner.name in (
            "translate.py",
            "data.py",
            "hooks.py",
            "units.py",
            "refs.py",
            "_build.py",
        ):
            return "translation"
        return "n.add"
    if ogs:
        return "translation"
    return stage


@dataclass
class Run:
    """The outcome of one fixture fed through the library."""

    family: str
    fixture: str
    variant: str = ""
    stages: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    outcome: str = "ok"
    error: str = ""
    expected: bool | None = None
    note: str = ""

    def fail(self, stage: str, e: BaseException) -> str:
        kind = classify(e, stage)
        self.stages[stage] = kind
        self.errors[stage] = first_line(e)
        if kind == "no objective":  # nothing with a cost to dispatch: not a failure
            self.outcome = "ok (no objective)" if self.outcome == "ok" else self.outcome
            return kind
        if self.outcome == "ok":
            self.outcome, self.error = kind, first_line(e)
        return kind


# -- running one document --------------------------------------------------------


def reader_for(lib: OGSchemas, source: Path | dict, name: str) -> Any:
    """Return a fresh reader of a file or of a parsed document (named by its path)."""
    if isinstance(source, Path):
        return open_file(source, lib.version)
    doc = copy.deepcopy(source)
    if "base_system_file" in doc or "aggregation" in doc:
        return PortfolioFile(Path(name), lib.version, doc=doc)
    return SystemFile(Path(name), lib.version, doc=doc)


def run_document(
    lib: OGSchemas,
    run: Run,
    source: Path | dict,
    optimize: bool = True,
    path: Path | None = None,
) -> Run:
    """Open with and without validation, translate, build and optimise one document.

    A parsed document is read as if it lay at `path` (for its sidecar files).
    """
    name = str(path or run.fixture)
    for validate in (True, False):
        key = f"open v={validate}"
        try:
            lib.open(reader_for(lib, source, name), validate=validate)
            run.stages[key] = "ok"
        except Exception as e:  # noqa: BLE001
            if run.fail(key, e) in ("version check", "unknown type"):
                return run
    if run.stages.get("open v=False") != "ok":
        return run
    data = lib.open(reader_for(lib, source, name), validate=False)
    try:
        for t in data.component_types + data.composite_types:
            data.get(t)
        data.report()
        run.stages["translate"] = "ok"
    except Exception as e:  # noqa: BLE001
        run.fail("translate", e)
        return run
    try:
        n = lib.build(data)
        run.stages["build"] = "ok"
        run.note = (
            ", ".join(
                f"{len(c.static)} {c.name}"
                for c in n.components
                if len(c.static)
                and c.name not in ("Carrier", "LineType", "TransformerType")
            )
            or "empty network"
        )
    except Exception as e:  # noqa: BLE001
        run.fail("build", e)
        return run
    if not optimize:
        return run
    try:
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            status, condition = n.optimize(
                solver_name="highs", solver_options={"output_flag": False}
            )
        run.stages["optimize"] = f"{status}/{condition}"
        if status != "ok" and run.outcome == "ok":
            run.outcome, run.error = (
                "optimize",
                f"status {status}, condition {condition}",
            )
    except Exception as e:  # noqa: BLE001
        run.fail("optimize", e)
    return run


# -- documents -------------------------------------------------------------------


def document_fixtures(sienna: Path) -> list[Path]:
    """Return every JSON fixture that is a SystemDocument or a PortfolioDocument."""
    roots = [
        sienna / "siennaschemas" / "tests" / "fixtures",
        sienna / "power-openapi-models" / "fixtures",
    ]
    out = []
    for root in roots:
        for p in sorted(root.rglob("*.json")):
            try:
                doc = json.loads(p.read_text())
            except ValueError:
                continue
            if isinstance(doc, dict) and "components" in doc:
                out.append(p)
    return out


def strip_unknown(lib: OGSchemas, path: Path) -> tuple[dict, list[str]]:
    """Return a document without the types the library neither translates nor ignores."""
    doc = json.loads(path.read_text())
    unknown = [
        t for t in doc["components"] if t not in lib.entries and t not in lib.ignored
    ]
    gone = {r["id"] for t in unknown for r in doc["components"].pop(t)}
    if doc.get("ext"):
        doc["ext"] = {
            k: v
            for k, v in doc["ext"].items()
            if not (k.lstrip("-").isdigit() and int(k) in gone)
        }
    return doc, unknown


def run_documents(lib: OGSchemas, sienna: Path) -> list[Run]:
    """Run each document fixture; where a type is unknown, also run it without those types."""
    runs = []
    for p in document_fixtures(sienna):
        name = str(p.relative_to(sienna))
        r = run_document(lib, Run("document", name), p)
        runs.append(r)
        if r.outcome == "version check":
            # Probe: the same document stamped with the reader's version.
            doc = json.loads(p.read_text())
            doc["schema_version"] = lib.version
            probe = run_document(
                lib,
                Run("document", name, f"probe: restamped {lib.version}"),
                doc,
                path=p,
            )
            runs.append(probe)
        if r.outcome == "unknown type":
            doc, unknown = strip_unknown(lib, p)
            probe = run_document(
                lib,
                Run("document", name, f"probe: without {len(unknown)} unknown types"),
                doc,
                path=p,
            )
            probe.note = (
                (probe.note + "; " if probe.note else "")
                + "dropped "
                + ", ".join(unknown)
            )
            runs.append(probe)
            # Probe further: drop the `ext` of ignored components (data.py names them
            # stray) and declare every remaining `ext` key ignored.
            ignored = {
                r["id"]
                for t in doc["components"]
                if t in lib.ignored
                for r in doc["components"][t]
            }
            doc["ext"] = {
                k: v for k, v in (doc.get("ext") or {}).items() if int(k) not in ignored
            }
            keys = tuple({k for v in doc["ext"].values() for k in v})
            lib2 = OGSchemas(ext_ignore=keys)
            probe = run_document(
                lib2,
                Run(
                    "document",
                    name,
                    "probe: ... and ext of ignored types dropped, all ext keys ignored",
                ),
                doc,
                path=p,
            )
            runs.append(probe)
    return runs


# -- component fixtures ----------------------------------------------------------


def wrap(
    components: dict[str, list] | None = None, attributes: list | None = None
) -> dict:
    """Return a minimal SystemDocument around some components and attributes."""
    doc: dict[str, Any] = {"schema_version": "0.5.0", "components": components or {}}
    for k in EMPTY_TABLES:
        doc[k] = []
    doc["supplemental_attributes"] = attributes or []
    doc["time_series_storage_file"] = None
    return doc


class Stubs:
    """Minimal components for the ids a fixture refers to, so a lone component can resolve."""

    def __init__(self, taken: set[int]) -> None:
        self.next = max([*taken, 0]) + 1000
        self.doc: dict[str, list[dict]] = {}
        self.made: dict[int, str] = {}

    def fresh(self) -> int:
        self.next += 1
        return self.next

    def add(self, t: str, rid: int) -> None:
        if rid in self.made:
            return
        self.made[rid] = t
        if t in refs.BUSES:
            row = {
                "id": rid,
                "name": f"stub_bus_{rid}",
                "available": True,
                "number": rid,
                "bustype": "PQ",
                "base_voltage": 230.0,
            }
            t = "ACBus"
        elif t == "Arc":
            a, b = self.fresh(), self.fresh()
            self.add("ACBus", a)
            self.add("ACBus", b)
            row = {"id": rid, "from_id": a, "to_id": b}
        elif t == "Area":
            row = {
                "id": rid,
                "name": f"stub_area_{rid}",
                "base_power": 100.0,
                "power_units": "NATURAL_UNITS",
            }
        elif t == "LoadZone":
            row = {
                "id": rid,
                "name": f"stub_zone_{rid}",
                "peak_active_power": 0.0,
                "peak_reactive_power": 0.0,
                "base_power": 100.0,
                "power_units": "NATURAL_UNITS",
            }
        elif t in ("PowerLoad", "StandardLoad", "InterruptiblePowerLoad"):
            bus = self.fresh()
            self.add("ACBus", bus)
            row = {
                "id": rid,
                "name": f"stub_load_{rid}",
                "available": True,
                "bus": bus,
                "active_power": 10.0,
                "reactive_power": 0.0,
                "base_power": 100.0,
                "power_units": "NATURAL_UNITS",
                "max_active_power": 10.0,
                "max_reactive_power": 0.0,
            }
            t = "PowerLoad"
        else:
            return
        self.doc.setdefault(t, []).append(row)

    def cover(self, t: str, obj: dict) -> None:
        for f, v in obj.items():
            targets = refs.target_types(t, f)
            if not targets:
                continue
            for rid in v if isinstance(v, list) else [v]:
                if (
                    isinstance(rid, int)
                    and not isinstance(rid, bool)
                    and rid != obj.get("id")
                ):
                    self.add(targets[0], rid)


def component_doc(
    t: str, slot: str, obj: dict, sienna_components: Path, stub: bool
) -> dict:
    """Return the document a component fixture is fed in.

    A lone fixture may reuse its own id as a reference (`line_*`: id 1, arc 1);
    ids are unique across a document, so the component gets a fresh id. With
    `stub`, minimal targets are added for every id it refers to; a supplemental
    attribute is then associated with a stub ACBus.
    """
    if slot == "ofl":
        line = json.loads((sienna_components / "line_without_ofl.json").read_text())
        line["operational_flow_limit"] = obj
        obj, slot = line, "components"
    if slot == "supplemental_attributes":
        doc = wrap(attributes=[obj])
        if stub:
            bus = obj["id"] + 1000
            doc["components"]["ACBus"] = [
                {
                    "id": bus,
                    "name": "stub_bus",
                    "available": True,
                    "number": 1,
                    "bustype": "PQ",
                    "base_voltage": 230.0,
                }
            ]
            doc["supplemental_attribute_associations"] = [
                {
                    "component_id": bus,
                    "component_type": "ACBus",
                    "attribute_id": obj["id"],
                    "attribute_type": t,
                }
            ]
        return doc
    obj = dict(obj)
    targets = {
        v for f, v in obj.items() if refs.target_types(t, f) and isinstance(v, int)
    }
    if obj["id"] in targets:
        obj["id"] = max(targets) + 500
    comps = {t: [obj]}
    if stub:
        s = Stubs({obj["id"]})
        s.cover(t, obj)
        comps = {**s.doc, **comps}
    return wrap(comps)


def run_components(lib: OGSchemas, sienna: Path) -> list[Run]:
    """Run each component fixture: alone, with stub targets, and (attributes) as written into `components`."""
    root = sienna / "siennaschemas" / "tests" / "fixtures" / "components"
    runs = []
    seen = set()
    for p in sorted(root.glob("*.json")):
        stem = p.stem
        seen.add(stem)
        if stem not in COMPONENTS:
            runs.append(
                Run(
                    "component",
                    stem,
                    outcome="unmapped",
                    error="no type known for this fixture",
                )
            )
            continue
        t, slot, expected = COMPONENTS[stem]
        obj = json.loads(p.read_text())
        labels = (
            ("unassociated", "associated with a stub ACBus")
            if slot == "supplemental_attributes"
            else ("alone", "with stub targets")
        )
        for label, stub in zip(labels, (False, True)):
            doc = component_doc(t, slot, obj, root, stub)
            runs.append(
                run_document(
                    lib, Run("component", stem, f"{t} {label}", expected=expected), doc
                )
            )
        if slot == "supplemental_attributes":
            # Also the literal wrapping `{"components": {Type: [obj]}}`.
            r = run_document(
                lib,
                Run("component", stem, f"{t} as a component", expected=expected),
                wrap({t: [obj]}),
            )
            runs.append(r)
    runs.extend(
        Run("component", stem, outcome="missing", error="fixture file absent")
        for stem in sorted(set(COMPONENTS) - seen)
    )
    return runs


def validation_verdict(r: Run) -> str:
    """Compare what `validate=True` said with the schema's expected acceptance."""
    if r.expected is None:
        return ""
    v = r.stages.get("open v=True")
    if v is None or v in ("version check", "unknown type"):
        return "n/a"
    accepted = v == "ok"
    if accepted == r.expected:
        return "agrees"
    return "GAP: accepts invalid" if accepted else "GAP: rejects valid"


# -- time series association fixtures ----------------------------------------------


def run_time_series(lib: OGSchemas, sienna: Path) -> list[Run]:
    """Feed each association row alone; check the library's reading of its grid."""
    root = sienna / "siennaschemas" / "tests" / "fixtures"
    runs = []
    for stem, expected in TIME_SERIES.items():
        p = root / f"{stem}.json"
        r = Run("time series", stem, expected=expected)
        if not p.exists():
            r.outcome, r.error = "missing", "fixture file absent"
            runs.append(r)
            continue
        a = json.loads(p.read_text())
        doc = wrap()
        doc["time_series_associations"] = [a]
        try:
            data = lib.open(SystemFile(Path(stem), lib.version, doc=doc), validate=True)
            snaps = data.snapshots
            r.stages["read"] = "ok"
            r.note = f"{len(snaps)} snapshots from {snaps[0]} ({a.get('initial_timestamp')!r}, time_reference {a.get('time_reference')!r})"
        except Exception as e:  # noqa: BLE001
            r.stages["read"] = "error"
            r.outcome, r.error = "rejected", first_line(e)
        accepted = r.stages["read"] == "ok"
        r.variant = (
            "agrees"
            if accepted == expected
            else ("GAP: accepts invalid" if accepted else "rejects valid")
        )
        runs.append(r)
    return runs


# -- versioning ------------------------------------------------------------------


def run_versioning(sienna: Path) -> list[Run]:
    """Run the reader-rule vectors through `classify` and `check_schema_version`."""
    runs = []
    for path in sorted(sienna.rglob("versioning/cases.json")):
        cases = json.loads(path.read_text())["cases"]
        for i, c in enumerate(cases):
            r = Run(
                "versioning",
                f"{path.relative_to(sienna).parts[0]}#{i}",
                f"reader {c['reader']} doc {json.dumps(c['document'].get('schema_version', '<absent>'))}",
            )
            want = c["outcome"]
            problems = []
            try:
                got = versioning.classify(c["reader"], c["document"])
            except Exception as e:  # noqa: BLE001
                got = f"raised {first_line(e)}"
            if got != want:
                problems.append(f"classify -> {got}, expected {want}")
            try:
                ret = versioning.check_schema_version(c["document"], c["reader"])
                if want not in ("current", "upgradable"):
                    problems.append(f"check returned {ret}, expected to raise")
                elif ret != want:
                    problems.append(f"check returned {ret}, expected {want}")
            except versioning.SchemaVersionError as e:
                if want in ("current", "upgradable"):
                    problems.append(f"check raised {first_line(e)}")
                elif "expected_message" in c and str(e) != c["expected_message"]:
                    problems.append(
                        f"message differs: {str(e)!r} != {c['expected_message']!r}"
                    )
            except Exception as e:  # noqa: BLE001
                problems.append(f"check raised {first_line(e)}")
            if problems:
                r.outcome, r.error = "mismatch", "; ".join(problems)
            runs.append(r)
    return runs


# -- output ------------------------------------------------------------------------


def table(rows: list[list[str]], header: list[str], markdown: bool = False) -> str:
    """Return rows as a plain or markdown table."""
    rows = [
        [str(c).replace("|", "\\|") if markdown else str(c) for c in r] for r in rows
    ]
    if markdown:
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join(lines)
    widths = [
        min(max(len(h), *(len(r[i]) for r in rows)) if rows else len(h), 60)
        for i, h in enumerate(header)
    ]

    def fmt(r: list[str]) -> str:
        return "  ".join(
            c[:w].ljust(w) if i < len(r) - 1 else c
            for i, (c, w) in enumerate(zip(r, widths))
        )

    return "\n".join(
        [fmt(header), fmt(["-" * w for w in widths]), *(fmt(r) for r in rows)]
    )


STAGES = ["open v=True", "open v=False", "translate", "build", "optimize"]


def render(runs: list[Run], markdown: bool = False) -> str:
    """Return the report: one table per family and the counts per outcome."""
    out = []
    docs = [r for r in runs if r.family in ("document", "component")]
    for family in ("document", "component"):
        rs = [r for r in docs if r.family == family]
        header = ["fixture", "variant", "outcome", *STAGES]
        if family == "component":
            header.append("validation vs schema")
        header += ["first error / note"]
        rows = []
        for r in rs:
            row = [
                r.fixture,
                r.variant,
                r.outcome,
                *(r.stages.get(s, "-") for s in STAGES),
            ]
            if family == "component":
                row.append(validation_verdict(r))
            later = [
                f"{st}: {m}"
                for st, m in r.errors.items()
                if m != r.error and r.stages.get(st) != "no objective"
            ]
            row.append(" || ".join([r.error or r.note, *later]))
            rows.append(row)
        out += [f"\n## {family} fixtures\n", table(rows, header, markdown)]
    ts = [r for r in runs if r.family == "time series"]
    out += [
        "\n## time series association fixtures (read alone: association indexing and snapshot grid)\n",
        table(
            [
                [
                    r.fixture,
                    "valid" if r.expected else "invalid",
                    r.outcome,
                    r.variant,
                    r.error or r.note,
                ]
                for r in ts
            ],
            ["fixture", "schema", "library", "verdict", "error / snapshots"],
            markdown,
        ),
    ]
    vs = [r for r in runs if r.family == "versioning"]
    bad = [r for r in vs if r.outcome != "ok"]
    out += [f"\n## versioning cases.json: {len(vs) - len(bad)}/{len(vs)} agree\n"]
    if bad:
        out.append(
            table(
                [[r.fixture, r.variant, r.error] for r in bad],
                ["case", "input", "mismatch"],
                markdown,
            )
        )
    counts: dict[str, dict[str, int]] = {}
    for r in runs:
        counts.setdefault(r.family, {}).setdefault(r.outcome, 0)
        counts[r.family][r.outcome] += 1
    out += [
        "\n## counts per outcome\n",
        table(
            [
                [f, ", ".join(f"{k}: {v}" for k, v in sorted(c.items()))]
                for f, c in counts.items()
            ],
            ["family", "outcomes"],
            markdown,
        ),
    ]
    return "\n".join(out)


def main() -> None:
    """Run every fixture family and print the report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--sienna",
        type=Path,
        default=DEFAULT_SIENNA,
        help="the sienna-platform checkout",
    )
    ap.add_argument(
        "--markdown", type=Path, help="also write the tables as markdown here"
    )
    args = ap.parse_args()
    lib = OGSchemas()
    runs = run_documents(lib, args.sienna) + run_components(lib, args.sienna)
    runs += run_time_series(lib, args.sienna) + run_versioning(args.sienna)
    print(f"{lib}\n" + render(runs))
    if args.markdown:
        args.markdown.write_text(
            f"# OGS fixture report\n\n{lib}\n" + render(runs, markdown=True) + "\n"
        )


if __name__ == "__main__":
    main()
