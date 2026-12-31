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

HERE = Path(__file__).resolve().parent
DIAGNOSTICS = [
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
SUITES = {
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


def receive(worker):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"Worker exited unexpectedly ({worker.poll()})")
    return json.loads(line)


def request(worker, payload):
    worker.stdin.write(json.dumps(payload) + "\n")
    worker.stdin.flush()
    return receive(worker)


@contextmanager
def start(directory):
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
    with subprocess.Popen(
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
            if proc.poll() is None:
                proc.stdin.close()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.terminate()


def write(out, obj):
    out.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    out.flush()


def main():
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
        raise ValueError("Use an even number of passes >= 2 and run without -O")
    with ExitStack() as stack:
        workers = {}
        versions = {}
        for key, root in (("base", a.base), ("candidate", a.candidate)):
            if not (root / "pypsa/network/power_flow.py").is_file():
                raise ValueError(f"Missing power_flow.py in {root}")
            w = stack.enter_context(start(root))
            workers[key] = w
            versions[key] = receive(w)

            src = (root / "pypsa/network/power_flow.py").read_bytes()
            assert versions[key]["power_flow_sha256"] == hashlib.sha256(src).hexdigest()
        a_stack, b_stack = versions.values()
        assert a_stack["power_flow_sha256"] != b_stack["power_flow_sha256"]
        assert all(
            a_stack[k] == b_stack[k] for k in a_stack if k != "power_flow_sha256"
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
        print(versions, flush=True)
        # Prime CPython imports and both solver paths prior to all timed pairs.
        warm = [request(w, {"case": SUITES["quick"][0]}) for w in workers.values()]
        assert warm[0]["frames"] == warm[1]["frames"]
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
                assert base["case"] == alt["case"] == case
                assert base["frames"] == alt["frames"], (case, step, "frame mismatch")
                assert base["imbalance_MW"] == alt["imbalance_MW"]
                item = {
                    "case": case,
                    "pass": step,
                    "first": order[0],
                    "frames": base["frames"],
                    "imbalance_MW": base["imbalance_MW"],
                }
                if step < 0:
                    item["writes"] = {k: v["profile"] for k, v in pair.items()}
                    print("profile", case, item["writes"], flush=True)
                else:
                    item["ns"] = {k: v["ns"] for k, v in pair.items()}
                    print(step, case, round(base["ns"] / alt["ns"], 3), flush=True)
                write(out, item)
        print("Matched", len(cases) * a.passes, "timed pairs", flush=True)


if __name__ == "__main__":
    main()
