# SPDX-License-Identifier: MIT
"""Assemble checked measurement records in a new directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import audit


def assemble(records: Path, out: Path) -> None:
    """Copy verified measurements and their reconstructed summary into a new archive."""
    if not __debug__:
        msg = "Run without -O"
        raise RuntimeError(msg)
    summary = audit.calculate(records)
    out.mkdir()
    files = {}
    for name in sorted(audit.expected_files()):
        dest = out / name
        shutil.copyfile(records / name, dest)
        files[name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    for name, data in (("digests", files), ("summary", summary)):
        with (out / f"{name}.json").open("x", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False, indent=2)
            f.write("\n")
    audit.audit(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assemble(args.records, args.out)
