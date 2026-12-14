# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build the annotation table of one OGS release from a SiennaSchemas checkout.

The strict bundles that power-openapi-models ships drop the `x-unit` family,
so the library keeps its own compact table: per type, each field's unit or
unit discriminator, quantity, default and nested shape, and the unit
vocabulary of `Core/units.json`.

    python -m pypsa.composite_lib.ogs._build /path/to/SiennaSchemas
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

KEEP = ("x-unit", "x-units", "x-unit-discriminator", "x-quantity", "x-unit-base")
CATEGORIES = ("Core", "Operations", "Investments", "Dynamics")


def _resolve(root: Path, here: Path, ref: str) -> dict:
    file, _, pointer = ref.partition("#")
    path = (here.parent / file).resolve() if file else here
    doc = json.loads(path.read_text())
    for part in [p for p in pointer.split("/") if p]:
        doc = doc[part]
    return doc


def _field(root: Path, here: Path, spec: dict) -> dict:
    out = {k.removeprefix("x-"): spec[k] for k in KEEP if k in spec}
    if "default" in spec:
        out["default"] = spec["default"]
    if "$ref" in spec:
        target = _resolve(root, here, spec["$ref"])
        out["shape"] = target.get("title") or spec["$ref"].rsplit("/", 1)[-1]
        if "enum" in target:
            out["enum"] = target["enum"]
    elif "type" in spec:
        out["type"] = spec["type"]
    return out


def build(root: Path) -> dict:
    types = {}
    for category in CATEGORIES:
        for path in sorted((root / category).rglob("*.json")):
            doc = json.loads(path.read_text())
            if "properties" not in doc or path.name in ("common.json", "units.json"):
                continue
            if doc.get("title") in ("SystemDocument", "PortfolioDocument"):
                continue
            types[doc["title"]] = {
                "category": str(path.parent.relative_to(root)),
                "required": doc.get("required", []),
                "fields": {
                    k: _field(root, path, v) for k, v in doc["properties"].items()
                },
            }
    units = json.loads((root / "Core/units.json").read_text())
    version = json.loads((root / "openapi-core.json").read_text())["info"]["version"]
    # a maintainer script, run on a local checkout
    commit = subprocess.run(  # noqa: S603
        ["git", "-C", str(root), "rev-parse", "HEAD"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "version": version.removeprefix("v"),
        "source_commit": commit,
        "types": types,
        "units": [
            [u["quantity_kind"], u["unit"], u["to_default"]]
            for u in units["allowed_units"]
        ],
        "default_units": {
            q["name"]: q["default_unit"] for q in units["quantity_kinds"]
        },
    }


if __name__ == "__main__":
    table = build(Path(sys.argv[1]))
    out = Path(__file__).parent / "schemas" / f"{table['version']}.json"
    out.write_text(json.dumps(table, indent=0, sort_keys=True) + "\n")
    print(f"wrote {out}: {len(table['types'])} types")  # noqa: T201
    # The schema sources, for validation: {relative path: schema}, Dynamics left out.
    root = Path(sys.argv[1])
    sources = {
        str(path.relative_to(root)): json.loads(path.read_text())
        for category in ("Core", "Operations", "Investments", "TimeSeries")
        for path in sorted((root / category).rglob("*.json"))
    }
    src = out.with_suffix(".sources.json.gz")
    src.write_bytes(
        gzip.compress(json.dumps(sources, separators=(",", ":")).encode(), mtime=0)
    )
    print(f"wrote {src}: {len(sources)} schema files")  # noqa: T201
