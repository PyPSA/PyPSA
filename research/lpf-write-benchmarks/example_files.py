# SPDX-License-Identifier: MIT
"""Check the two public example inputs used by the correctness matrix."""

from __future__ import annotations

import hashlib
from pathlib import Path

EXPECTED = {
    "ac_dc_meshed": "62e4e53555e2219a2ae48b7f91e576e2ea383cadd2f61db9919f3592503c932f",
    "scigrid_de": "284850c8e922414f9da69ffda0623431148e0c28a3380ba370e4135ac5236500",
}


def verify(folder: Path) -> None:
    for name, digest in EXPECTED.items():
        file = folder / f"{name}.nc"
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"The input {file} differs from the archived example. "
                "Check for revisions before comparing the measurements."
            )


def ensure_examples() -> None:
    """Let PyPSA populate missing examples under its normal network policy."""
    from pypsa import examples
    from pypsa.version import __version_base__

    if __version_base__ != "1.4.1":
        raise ValueError("Use the development checkout for the examples")
    folder = examples._cache_root() / f"v{__version_base__}"
    for name in EXPECTED:
        if not (folder / f"{name}.nc").is_file():
            getattr(examples, name)()
    verify(folder)


if __name__ == "__main__":
    ensure_examples()
    print("Matched both PyPSA example files.")
