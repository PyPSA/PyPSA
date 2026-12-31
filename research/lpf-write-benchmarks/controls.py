# SPDX-License-Identifier: MIT
"""Run fresh-network measurements against a second unmodified control process."""

from __future__ import annotations

import argparse
import hashlib
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from statistics import median, quantiles

import bench
import review

CASES = [
    [1000, 24, "one", "warm", "hour"],
    [250, 24, "one", "warm", "hour"],
    [1000, 24, "all", "warm", "hour"],
    [1000, 24, "none", "warm", "hour"],
    [250, 24, "one", "reversed", "period"],
    [250, 24, "one", "partial", "period"],
]
KEYS = ["base", "candidate", "control"]
ORDERS = list(permutations(KEYS))
TRIALS = 36


def schedule(passes):
    """Balance the six possible orders separately for each type of network."""
    if passes < 6 or passes % 6:
        raise ValueError("Use a positive multiple of six passes")
    for step in range(passes):
        for i, case in enumerate(CASES):
            yield step, case, list(ORDERS[(step + i) % len(ORDERS)])


def run(base, candidate, dest, passes):
    roots = {"base": base, "candidate": candidate, "control": base}
    with ExitStack() as stack:
        workers = {k: stack.enter_context(bench.start(p)) for k, p in roots.items()}
        versions = {k: bench.receive(w) for k, w in workers.items()}
        for key, directory in roots.items():
            raw = (directory / "pypsa/network/power_flow.py").read_bytes()
            assert versions[key]["power_flow_sha256"] == hashlib.sha256(raw).hexdigest()
        review.check_stacks(versions["base"], versions["candidate"])
        assert versions["base"] == versions["control"]
        warm = [
            bench.request(w, {"case": bench.SUITES["quick"][0]})
            for w in workers.values()
        ]
        assert all(sample["frames"] == warm[0]["frames"] for sample in warm)
        out = stack.enter_context(dest.open("x"))
        bench.write(out, {"environments": versions, "passes": passes})
        for step, case, order in schedule(passes):
            samples = {k: bench.request(workers[k], {"case": case}) for k in order}
            for result in samples.values():
                assert result["case"] == case
                assert result["frames"] == samples["base"]["frames"]
                assert result["imbalance_MW"] == samples["base"]["imbalance_MW"]
            bench.write(
                out,
                {
                    "case": case,
                    "pass": step,
                    "order": order,
                    "frames": samples["base"]["frames"],
                    "imbalance_MW": samples["base"]["imbalance_MW"],
                    "ns": {k: samples[k]["ns"] for k in KEYS},
                },
            )
            if case == CASES[-1]:
                print(f"Completed {step + 1}/{passes} passes", flush=True)


def summarize(path):
    """Compare each change with the timing difference between baseline processes."""
    meta, records = review.load(path)
    env = meta["environments"]
    assert env["base"] == env["control"]
    review.check_stacks(env["base"], env["candidate"])
    grouped = {tuple(c): [] for c in CASES}
    fingerprints = {}
    for row, expected in zip(records, schedule(meta["passes"]), strict=True):
        assert (row["pass"], row["case"], row["order"]) == expected
        review.inspect_frames(row)
        review.inspect_ring(row)
        key = tuple(row["case"])
        assert fingerprints.setdefault(key, row["frames"]) == row["frames"]
        assert set(row["ns"]) == set(KEYS)
        assert all(type(value) is int and value > 0 for value in row["ns"].values())
        grouped[key].append(row["ns"])
    summary = []
    for case, measures in grouped.items():
        medians = {k: median(x[k] for x in measures) / 1e6 for k in KEYS}
        candidate = [
            (x["base"] + x["control"]) / (2 * x["candidate"]) for x in measures
        ]
        noise = [x["base"] / x["control"] for x in measures]
        assert len(measures) == meta["passes"]
        summary.append(
            {
                "case": list(case),
                "trials": len(measures),
                "ms": medians,
                "speed_quartiles": quantiles(candidate, n=4, method="inclusive"),
                "control_quartiles": quantiles(noise, n=4, method="inclusive"),
                "faster": sum(x > 1 for x in candidate),
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--passes", type=int, default=TRIALS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    if args.passes < 6 or args.passes % 6:
        parser.error("Use a positive multiple of six passes")
    run(args.base, args.candidate, args.out, args.passes)
    for row in summarize(args.out):
        print(row)


if __name__ == "__main__":
    main()
