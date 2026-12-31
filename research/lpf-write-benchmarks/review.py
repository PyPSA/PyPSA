# SPDX-License-Identifier: MIT
"""Audit paired results without PyPSA, NumPy or pandas. Python 3.11 or newer."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

from bench import SUITES


def load(path):
    with Path(path).open(encoding="utf-8") as f:
        header = json.loads(next(f))
        records = [json.loads(line) for line in f]
    return header, records


def inspect_frames(record):
    frames = record["frames"]
    assert {"Bus.p", "Bus.v_mag_pu", "Bus.v_ang"} <= frames.keys()
    cells = 0
    for v in frames.values():
        rows, columns = v["shape"]
        assert rows > 0 and columns > 0 and re.fullmatch("[0-9a-f]{64}", v["digest"])
        cells += rows * columns
    assert 0 <= record["imbalance_MW"] < 1e-7
    return cells


def inspect_ring(row):
    """Require every expected output frame and its full storage shape."""
    buses, steps, density, _, _ = row["case"]
    lines = buses + (buses + 49) // 50
    widths = {
        "Bus.p": buses,
        "Bus.v_ang": buses,
        "Bus.v_mag_pu": buses,
        "Line.p0": lines,
        "Line.p1": lines,
        "Load.p": buses,
    }
    if density != "none":
        widths["Generator.p"] = buses if density == "all" else 1
    assert {k: v["shape"] for k, v in row["frames"].items()} == {
        k: [steps, v] for k, v in widths.items()
    }


def check_stacks(lhs, rhs):
    assert lhs.keys() == rhs.keys()
    assert lhs["power_flow_sha256"] != rhs["power_flow_sha256"]
    assert all(lhs[k] == rhs[k] for k in lhs if k != "power_flow_sha256")


def verify(base, proposed, *, candidate_rhs="array"):
    a, left = load(base)
    b, right = load(proposed)
    check_stacks(a["stack"], b["stack"])
    assert all(a[k] == b[k] for k in ("future", "examples", "seeds"))
    assert len(left) == len(right) == 80 + 9 * int(a["examples"]) + a["seeds"]
    assert len({row["case"] for row in left}) == len(left)
    summary = Counter()
    maximum = 0
    for x, y in zip(left, right, strict=True):
        name = x["case"]
        assert name == y["case"], name
        assert x["frames"] == y["frames"], name
        assert x["expected_missing"] == y["expected_missing"], name
        assert x["imbalance_MW"] == y["imbalance_MW"], name
        for before, after in zip(x["assignments"], y["assignments"], strict=True):
            assert before["shape"] == after["shape"]
            if before["kind"] == "frame":
                assert after["kind"] == candidate_rhs
                summary["checked_labels"] += 1
            else:
                assert before["kind"] == after["kind"] == "scalar"
                summary["scalar_zeros"] += 1
        if name.startswith("example/ac_dc_meshed/"):
            missing = 12 if name.endswith("/partial") else 40
            assert x["expected_missing"] == {"Link.p0": missing, "Link.p1": missing}
        else:
            assert x["expected_missing"] == {}
        summary["cases"] += 1
        summary["frames"] += len(x["frames"])
        summary["cells"] += inspect_frames(x)
        summary["missing_cells"] += sum(x["expected_missing"].values())
        maximum = max(maximum, x["imbalance_MW"])
    return {**summary, "max_imbalance_MW": maximum}


def benchmark(path):
    header, data = load(path)
    check_stacks(header["environments"]["base"], header["environments"]["candidate"])
    counts = header["passes"]
    assert counts >= 2 and counts % 2 == 0
    cases = SUITES[header["suite"]]
    results = defaultdict(list)
    diagnostics = {}
    fingerprints = {}
    for item in data:
        inspect_frames(item)
        case = tuple(item["case"])
        assert list(case) in cases
        assert fingerprints.setdefault(case, item["frames"]) == item["frames"]
        if item["pass"] == -1:
            assert case not in diagnostics and "ns" not in item
            diagnostics[case] = item["writes"]
        else:
            assert all(item["ns"][k] > 0 for k in ("base", "candidate"))
            results[case].append(item)
    assert len(diagnostics) == len(cases) * int(header["profile"])
    assert len(results) == len(cases)
    output = []
    for k in cases:
        key = tuple(k)
        pairs = results[key]
        assert [x["pass"] for x in pairs] == list(range(counts))
        assert Counter(p["first"] for p in pairs) == {
            "base": counts // 2,
            "candidate": counts // 2,
        }
        ratios = [x["ns"]["base"] / x["ns"]["candidate"] for x in pairs]
        q1, mid, q3 = quantiles(ratios, n=4, method="inclusive")
        output.append(
            {
                "case": k,
                "pairs": counts,
                "base_ms": median(x["ns"]["base"] for x in pairs) / 1e6,
                "candidate_ms": median(x["ns"]["candidate"] for x in pairs) / 1e6,
                "paired_median": mid,
                "paired_iqr": [q1, q3],
                "faster_pairs": sum(r > 1 for r in ratios),
                "writes": diagnostics.get(key),
            }
        )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--compare", nargs=2, metavar=("BASE", "CANDIDATE"))
    p.add_argument(
        "--candidate-rhs",
        choices=["array", "frame"],
        default="array",
        help="In --compare, expect NumPy arrays or labelled bus injection frames",
    )
    action.add_argument("--benchmark", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Run without -O")
    if args.compare:
        print(
            json.dumps(
                verify(*args.compare, candidate_rhs=args.candidate_rhs), indent=2
            )
        )
    if args.benchmark:
        for item in benchmark(args.benchmark):
            print(
                *item["case"],
                f"{item['base_ms']:.2f} -> {item['candidate_ms']:.2f} ms",
                f"{item['paired_median']:.2f}x",
                f"{item['faster_pairs']}/{item['pairs']}",
            )


if __name__ == "__main__":
    main()
