# SPDX-License-Identifier: MIT
"""Create isolated LPF source trees from a local checkout and a 1.4.0 wheel."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from audit import SOURCES
from bench import progress

HERE = Path(__file__).resolve().parent
FLOW = Path("pypsa/network/power_flow.py")


def check(directory: Path, version: str) -> None:
    """Verify the source digest of a specific power flow implementation."""
    digest = hashlib.sha256((directory / FLOW).read_bytes()).hexdigest()
    if digest != SOURCES[version]:
        msg = f"Unexpected source for {version} in {directory}"
        raise ValueError(msg)


def apply_patch(original: Path, patch: str, result: str) -> bytes:
    """Apply one local diff to a checked source file in a temporary directory."""
    git = shutil.which("git")
    if git is None:
        msg = "Git is required to apply the benchmark patches"
        raise FileNotFoundError(msg)
    executable = Path(git).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / FLOW
        path.parent.mkdir(parents=True)
        shutil.copyfile(original / FLOW, path)
        # Use the resolved Git executable and fixed arguments without a shell.
        subprocess.run(  # noqa: S603
            [
                executable,
                "apply",
                "--whitespace=error-all",
                f"--include={FLOW.as_posix()}",
                "-",
            ],
            cwd=tmp,
            input=(HERE / patch).read_bytes(),
            check=True,
        )
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCES[result]:
        msg = f"Unexpected result from {patch}"
        raise ValueError(msg)
    return data


def create(master: Path, release: Path, dest: Path) -> None:
    """Prepare isolated source trees for all development and release variants."""
    check(master, "base")
    check(release, "release")
    pkg = release / "pypsa-1.4.0.dist-info"
    if not (pkg / "METADATA").is_file():
        msg = "For --release, use an unpacked pypsa 1.4.0 wheel"
        raise ValueError(msg)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if any(
        dest.resolve().is_relative_to((p / "pypsa").resolve())
        for p in (master, release)
    ):
        msg = "Choose an output directory outside the Python package"
        raise ValueError(msg)
    dest.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    stages = [
        ("base", master, None),
        ("alt", dest / "base", "assignment.patch"),
        ("alone", dest / "base", "periods-only.patch"),
        ("rows", dest / "alt", "periods.patch"),
        ("release", release, None),
        ("release-alt", dest / "release", "assignment.patch"),
    ]
    for name, src, patch in stages:
        dst = dest / name
        shutil.copytree(src / "pypsa", dst / "pypsa", ignore=ignore)
        if name.startswith("release"):
            shutil.copytree(pkg, dst / pkg.name, ignore=ignore)
        if patch:
            (dst / FLOW).write_bytes(apply_patch(src, patch, name))
        check(dst, name)
        progress(f"{name} {SOURCES[name]}")
    direct = apply_patch(dest / "base", "periods-with-assignment.patch", "rows")
    if (dest / "rows" / FLOW).read_bytes() != direct:
        msg = "Combined patch differs from the two incremental patches"
        raise ValueError(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    create(args.master, args.release, args.out)
