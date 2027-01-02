# SPDX-License-Identifier: MIT
"""Run matched pairs, alternating which variant is timed first on each pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any, TextIO

HERE = Path(__file__).resolve().parent
DIAGNOSTICS: list[list[int | str]] = [
    [2000, 24, "one", "warm", "hour"],
    [2000, 24, "middle", "warm", "hour"],
    [2000, 24, "all", "warm", "hour"],
    [2000, 24, "none", "warm", "hour"],
    [2000, 24, "one", "warm", "period"],
    [2000, 24, "one", "fragmented", "hour"],
    [2000, 24, "one", "reversed", "hour"],
    [2000, 24, "one", "full", "hour"],
    [2000, 24, "one", "sub", "hour"],
]
SUITES: dict[str, list[list[int | str]]] = {
    "quick": [[200, 12, "one", "warm", "hour"], [200, 12, "one", "warm", "period"]],
    "paths": DIAGNOSTICS,
    "report": [[n, 744, "one", "warm", "hour"] for n in (2000, 5000, 10000)],
    "wide": [[n, 24, "one", "warm", "hour"] for n in (5000, 10000, 25000, 50000)],
    "hours": [[5000, t, "one", "warm", "hour"] for t in (1, 4, 24, 96, 168, 744)],
    "selection": [
        [1000, 24, "one", mode, kind]
        for kind in ("hour", "period")
        for mode in ("warm", "partial", "reversed", "fragmented", "sub")
    ],
    "periods": [
        [250, 24, "one", "warm", "period"],
        [1000, 24, "one", "warm", "period"],
        [2000, 24, "one", "warm", "period"],
        [1000, 168, "one", "warm", "period"],
        [1000, 24, "one", "warm", "hour"],
        [1000, 24, "one", "reversed", "period"],
        [1000, 24, "one", "full", "period"],
        [1000, 24, "all", "warm", "period"],
    ],
}


def require(condition: bool, message: str) -> None:
    """Reject an invalid measurement even if Python assertions are disabled."""
    if not condition:
        raise AssertionError(message)


def progress(message: str) -> None:
    """Emit one progress line immediately, including when stdout is piped."""
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def receive(worker: subprocess.Popen[str]) -> dict[str, Any]:
    """Read a single JSON response from a benchmark worker."""
    if worker.stdout is None:
        msg = "Worker output is not piped"
        raise RuntimeError(msg)
    line = worker.stdout.readline()
    if not line:
        msg = f"Worker exited unexpectedly ({worker.poll()})"
        raise RuntimeError(msg)
    return json.loads(line)


def request(worker: subprocess.Popen[str], payload: dict[str, Any]) -> dict[str, Any]:
    """Send the next case and wait for its results."""
    if worker.stdin is None:
        msg = "Worker input is not piped"
        raise RuntimeError(msg)
    worker.stdin.write(json.dumps(payload) + "\n")
    worker.stdin.flush()
    return receive(worker)


@contextmanager
def start(directory: Path) -> Iterator[subprocess.Popen[str]]:
    """Run the local worker against the chosen PyPSA checkout on one thread."""
    env = dict(os.environ)
    location = str(directory.resolve())
    if env.get("PYTHONPATH"):
        location += os.pathsep + env["PYTHONPATH"]
    env.update(PYTHONPATH=location, PYTHONHASHSEED="0")
    for name in [
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OMP_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ]:
        env[name] = "1"
    # Run only the active interpreter and this directory's worker, without a shell.
    with subprocess.Popen(  # noqa: S603
        [sys.executable, "-B", str(HERE / "worker.py")],
        cwd=HERE,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    ) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.close()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.terminate()


def write(out: TextIO, obj: dict[str, Any]) -> None:
    """Append one complete, finite JSON record and flush it to disk."""
    out.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    out.flush()


def main() -> None:
    """Validate the workers and compare matching solves in alternating order."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--suite", choices=SUITES, default="quick")
    p.add_argument("--passes", type=int, default=2)
    p.add_argument(
        "--profile", action="store_true", help="Count pandas writes separately"
    )
    a = p.parse_args()
    if not __debug__ or a.passes < 2 or a.passes % 2:
        msg = "Use an even number of passes >= 2 and run without -O"
        raise ValueError(msg)
    with ExitStack() as stack:
        workers = {}
        versions = {}
        for key, root in (("base", a.base), ("candidate", a.candidate)):
            if not (root / "pypsa/network/power_flow.py").is_file():
                msg = f"Missing power_flow.py in {root}"
                raise ValueError(msg)
            w = stack.enter_context(start(root))
            workers[key] = w
            versions[key] = receive(w)

            src = (root / "pypsa/network/power_flow.py").read_bytes()
            require(
                versions[key]["power_flow_sha256"] == hashlib.sha256(src).hexdigest(),
                f"{key} worker did not load power_flow.py from {root}",
            )
        a_stack, b_stack = versions.values()
        require(
            a_stack["power_flow_sha256"] != b_stack["power_flow_sha256"],
            "Both workers loaded the same power_flow.py",
        )
        require(
            all(a_stack[k] == b_stack[k] for k in a_stack if k != "power_flow_sha256"),
            "Benchmark environments differ outside power_flow.py",
        )
        out = stack.enter_context(a.out.open("x"))
        write(
            out,
            {
                "environments": versions,
                "suite": a.suite,
                "passes": a.passes,
                "profile": a.profile,
            },
        )
        progress(str(versions))
        # Prime CPython imports and both solver paths prior to all timed pairs.
        warm = [request(w, {"case": SUITES["quick"][0]}) for w in workers.values()]
        require(warm[0]["frames"] == warm[1]["frames"], "Warm-up results differ")
        cases = SUITES[a.suite]
        for step in range(-int(a.profile), a.passes):
            for j, case in enumerate(cases):
                reverse = (max(step, 0) + j) % 2
                order = ["candidate", "base"] if reverse else ["base", "candidate"]
                pair = {}
                for key in order:
                    pair[key] = request(
                        workers[key], {"case": case, "profile": step < 0}
                    )
                base, alt = pair["base"], pair["candidate"]
                require(
                    base["case"] == alt["case"] == case, f"Unexpected case for {case}"
                )
                require(
                    base["frames"] == alt["frames"],
                    f"Frame mismatch for {case} at pass {step}",
                )
                require(
                    base["imbalance_MW"] == alt["imbalance_MW"],
                    f"Imbalance mismatch for {case} at pass {step}",
                )
                item = {
                    "case": case,
                    "pass": step,
                    "first": order[0],
                    "frames": base["frames"],
                    "imbalance_MW": base["imbalance_MW"],
                }
                if step < 0:
                    item["writes"] = {k: v["profile"] for k, v in pair.items()}
                    progress(f"profile {case} {item['writes']}")
                else:
                    item["ns"] = {k: v["ns"] for k, v in pair.items()}
                    progress(f"{step} {case} {round(base['ns'] / alt['ns'], 3)}")
                write(out, item)
        progress(f"Matched {len(cases) * a.passes} timed pairs")


if __name__ == "__main__":
    main()
