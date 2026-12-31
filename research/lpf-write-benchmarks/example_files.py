# SPDX-License-Identifier: MIT
"""Check the two public example inputs used by the correctness matrix."""

from __future__ import annotations

import hashlib
from importlib import import_module
from typing import TYPE_CHECKING

from bench import progress

if TYPE_CHECKING:
    from pathlib import Path

EXPECTED = {
    "ac_dc_meshed": "62e4e53555e2219a2ae48b7f91e576e2ea383cadd2f61db9919f3592503c932f",
    "scigrid_de": "284850c8e922414f9da69ffda0623431148e0c28a3380ba370e4135ac5236500",
}


def verify(folder: Path) -> None:
    """Check each example's contents against its archived SHA-256 digest."""
    for name, digest in EXPECTED.items():
        file = folder / f"{name}.nc"
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            msg = (
                f"The input {file} differs from the archived example. "
                "Check for revisions before comparing the measurements."
            )
            raise ValueError(msg)


def ensure_examples() -> None:
    """Let PyPSA populate missing examples under its normal network policy."""
    # Offline archive checks import verify() without installing PyPSA.
    examples = import_module("pypsa.examples")
    version = import_module("pypsa.version").__version_base__
    if version != "1.4.1":
        msg = "Use the development checkout for the examples"
        raise ValueError(msg)
    folder = examples._cache_root() / f"v{version}"
    for name in EXPECTED:
        if not (folder / f"{name}.nc").is_file():
            getattr(examples, name)()
    verify(folder)


if __name__ == "__main__":
    ensure_examples()
    progress("Matched both PyPSA example files.")
