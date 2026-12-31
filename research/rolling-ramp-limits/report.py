# SPDX-License-Identifier: MIT
"""Render a self-contained explorer for the checked dispatch experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import audit
import longer

HERE = Path(__file__).resolve().parent


def payload(folder):
    """Use the first stack's records. Both stacks face the same analytical checks."""
    collections = {}
    for group in ["family", "overlap"]:
        rows = audit.read(folder, group, "1")
        audit.table(folder, group, "1")
        if group == "overlap":
            for r in rows:
                demand, _, rate, weights = longer.inputs(r["case"])
                r.update(demand=demand, rate=rate, weights=weights)
        collections[group] = rows
    return collections


def render(collections):
    template = (HERE / "report.tpl").read_text(encoding="utf-8")
    marker = "@@MEASUREMENTS@@"
    if template.count(marker) != 1:
        raise ValueError("Expected one data marker")
    data = json.dumps(collections, allow_nan=False, separators=(",", ":"))
    return template.replace(marker, data.replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE / "report.html")
    args = parser.parse_args()
    audit.audit(args.folder)
    args.out.write_bytes(render(payload(args.folder)).encode("utf-8"))
    print("Wrote", args.out.name)
