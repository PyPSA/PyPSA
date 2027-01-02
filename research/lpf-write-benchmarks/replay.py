# SPDX-License-Identifier: MIT
"""Reproduce one complete set of archived measurements, or just a smoke test."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import audit
import prepare
import review
from bench import SUITES, progress, require

if TYPE_CHECKING:
    from typing import TextIO

HERE = Path(__file__).resolve().parent
THREAD_LIMITS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def execute(
    program: str,
    *args: str | Path,
    root: Path | None = None,
    output: TextIO | None = None,
) -> None:
    """Run a local measurement script with deterministic hash and thread settings."""
    if program not in {
        "bench.py",
        "example_files.py",
        "correctness.py",
        "diagnose.py",
        "controls.py",
    }:
        msg = f"Unknown measurement script: {program}"
        raise ValueError(msg)
    env = os.environ.copy()
    env.update(dict.fromkeys(THREAD_LIMITS, "1"))
    env.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    if root:
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(root), env.get("PYTHONPATH")))
        )
    # Run only the local scripts above, using this interpreter without a shell.
    subprocess.run(  # noqa: S603
        [sys.executable, "-B", HERE / program, *args],
        env=env,
        cwd=HERE,
        check=True,
        stdout=output,
    )


def replay(sources: Path, out: Path, version: str, mode: str) -> None:
    """Generate and validate the requested measurements for one library stack."""
    if not __debug__:
        msg = "Run without -O"
        raise RuntimeError(msg)
    for name in audit.SOURCES:
        prepare.check(sources / name, name)
    out.mkdir(parents=True, exist_ok=True)
    if mode == "quick":
        for left, right in (
            ("base", "alone"),
            ("alt", "rows"),
            ("release", "release-alt"),
        ):
            dest = out / f"quick-{version}-{left}-{right}.jsonl"
            execute(
                "bench.py",
                sources / left,
                sources / right,
                dest,
                "--suite",
                "quick",
                "--passes",
                "2",
            )
            header, _ = review.load(dest)
            for key, name in [("base", left), ("candidate", right)]:
                audit.environment(header["environments"][key], name, version)
            require(
                len(review.benchmark(dest)) == len(SUITES["quick"]),
                f"Missing quick timing in {dest}",
            )
        return
    if mode in {"matrix", "all"}:
        execute("example_files.py", root=sources / "base")
        for option in ["current", "future"]:
            for name in audit.TRACE_NAMES:
                dest = out / f"master-{version}-{option}-128-{name}.jsonl"
                execute(
                    "correctness.py",
                    dest,
                    "--seeds",
                    "128",
                    "--examples",
                    *(["--future"] if option == "future" else []),
                    root=sources / name,
                )
                if name != "base":
                    progress(str(audit.matrix(out, name, version, option)))
        if version == "306":
            for key, label in audit.TRACE_NAMES.items():
                with (out / f"diag-{label}.jsonl").open("x") as log:
                    execute("diagnose.py", root=sources / key, output=log)
            progress(str(audit.profiles(out)))
    if mode in {"timings", "all"}:
        for name, spec in audit.SERIES.items():
            left, right, stack, suite, passes, profile = spec
            if stack != version:
                continue
            dest = out / f"{name}.jsonl"
            execute(
                "bench.py",
                sources / left,
                sources / right,
                dest,
                "--suite",
                suite,
                "--passes",
                str(passes),
                *(["--profile"] if profile else []),
            )
            audit.benchmark(out, name)
        if version == "306":
            execute(
                "controls.py",
                sources / "base",
                sources / "alone",
                out / "controls-306.jsonl",
            )
            audit.repeated(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Output of prepare.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--stack", choices=["305", "306"], required=True)
    parser.add_argument(
        "--mode", choices=["quick", "matrix", "timings", "all"], default="quick"
    )
    args = parser.parse_args()
    replay(args.sources.resolve(), args.out.resolve(), args.stack, args.mode)
