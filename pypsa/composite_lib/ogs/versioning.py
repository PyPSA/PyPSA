# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The schema-version reader rule of OGS `docs/VERSIONING.md`.

`check_schema_version` runs once per document, on the raw parsed JSON before
anything else reads it. The texts are the canonical messages of the rule.
"""

from __future__ import annotations

import json
import re
from typing import Any

PATTERN = re.compile(
    r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z.-]+)?$"
)


class SchemaVersionError(ValueError):
    """A document whose schema version the reader cannot read."""


def parse(v: Any) -> tuple[int, int, int, str | None]:
    """Return (major, minor, patch, prerelease) of a version string."""
    m = PATTERN.fullmatch(v) if isinstance(v, str) else None
    if m is None:
        msg = f"malformed schema version: {v!r}"
        raise ValueError(msg)
    return int(m[1]), int(m[2]), int(m[3]), m[4][1:] if m[4] else None


def line(v: str) -> tuple[int, ...]:
    """Return the compatibility line: MAJOR from 1.0, (0, MINOR) before."""
    major, minor = parse(v)[:2]
    return (0, minor) if major == 0 else (major,)


def _line_name(v: str) -> str:
    return ".".join(map(str, line(v)))


def classify(reader: str, document: dict) -> str:
    """Return the outcome of the reader rule for a raw document."""
    if "schema_version" not in document:
        return "missing"
    d = document["schema_version"]
    try:
        dv = parse(d)
    except ValueError:
        return "malformed"
    rv = parse(reader)
    if (dv[3] is not None or rv[3] is not None) and dv != rv:
        return "incompatible"
    if line(d) != line(reader):
        return "incompatible"
    if dv[:3] > rv[:3]:
        return "newer"
    if dv[:3] < rv[:3]:
        return "upgradable"
    return "current"


def message(outcome: str, reader: str, d: Any) -> str:
    """Return the canonical text of an error outcome."""
    if outcome == "missing":
        return (
            "document has no schema_version: it predates versioning; re-export it with a "
            "current producer (psy5 bundles: PowerSystemsUpdater)"
        )
    if outcome == "malformed":
        encoded = json.dumps(d, separators=(",", ":"), ensure_ascii=False)
        return f"document schema_version {encoded} is not a valid version"
    if outcome == "incompatible":
        if parse(d)[3] is not None or parse(reader)[3] is not None:
            return (
                f"document written by schema {d} cannot be read by schema {reader}: "
                "dev builds read only their own output"
            )
        return (
            f"document written by schema {d} (line {_line_name(d)}) cannot be read by schema "
            f"{reader} (line {_line_name(reader)}): documents do not cross compatibility lines; "
            "migrating between lines is a separate upgrade tool's job "
            "(psy5 bundles: PowerSystemsUpdater)"
        )
    return (
        f"document written by schema {d}; this reader understands up to {reader}; "
        f"update the model package to one built from >= {d}"
    )


def check_schema_version(raw: Any, reader: str) -> str:
    """Return `current` or `upgradable`, or raise `SchemaVersionError` with the canonical text."""
    if not isinstance(raw, dict):
        msg = "an OGS document must be a JSON object"
        raise TypeError(msg)
    outcome = classify(reader, raw)
    if outcome in ("current", "upgradable"):
        return outcome
    raise SchemaVersionError(message(outcome, reader, raw.get("schema_version")))
