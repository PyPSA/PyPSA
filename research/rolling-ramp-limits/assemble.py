# SPDX-License-Identifier: MIT
"""Assemble verified raw data and a compact record of each network."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import audit


def assemble(inputs, out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    summary = audit.calculate(inputs)
    out.mkdir()
    for group in ["family", "overlap"]:
        for tag in audit.STACKS:
            name = f"{group}-{tag}.jsonl"
            shutil.copyfile(inputs / name, out / name)
    (out / "cases.csv").write_bytes(audit.case_table(out))
    with (out / "summary.json").open("x", encoding="utf-8") as dest:
        json.dump({"summary": summary, "sha256": audit.digests(out)}, dest, indent=2)
        dest.write("\n")
    audit.audit(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assemble(args.inputs, args.out)
