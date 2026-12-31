# SPDX-License-Identifier: MIT
"""Audit paired results without PyPSA, NumPy or pandas. Python 3.11 or newer."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles
from typing import Any

from bench import SUITES, progress, require

Record = dict[str, Any]


def load(path: str | Path) -> tuple[Record, list[Record]]:
    """Read the environment header and subsequent JSON Lines records."""
    with Path(path).open(encoding="utf-8") as f:
        header = json.loads(next(f))
        records = [json.loads(line) for line in f]
    return header, records


def inspect_frames(record: Record) -> int:
    """Validate frame metadata and power balance, then count output cells."""
    frames = record["frames"]
    require(
        {"Bus.p", "Bus.v_mag_pu", "Bus.v_ang"} <= frames.keys(), "Missing bus outputs"
    )
    cells = 0
    for name, frame in frames.items():
        rows, columns = frame["shape"]
        require(rows > 0 and columns > 0, f"Empty frame for {name}")
        require(
            re.fullmatch("[0-9a-f]{64}", frame["digest"]) is not None,
            f"Invalid digest for {name}",
        )
        cells += rows * columns
    require(0 <= record["imbalance_MW"] < 1e-7, "Unexpected power imbalance")
    return cells


def inspect_ring(row: Record) -> None:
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
    actual = {k: v["shape"] for k, v in row["frames"].items()}
    expected = {k: [steps, v] for k, v in widths.items()}
    require(actual == expected, f"Unexpected output shapes for {row['case']}")


def check_stacks(lhs: dict[str, str], rhs: dict[str, str]) -> None:
    """Require matching environments with distinct power flow implementations."""
    require(lhs.keys() == rhs.keys(), "Different environment fields")
    require(
        lhs["power_flow_sha256"] != rhs["power_flow_sha256"],
        "Identical power flow sources",
    )
    require(
        all(lhs[k] == rhs[k] for k in lhs if k != "power_flow_sha256"),
        "Mismatched software versions",
    )


def verify(
    base: str | Path, proposed: str | Path, *, candidate_rhs: str = "array"
) -> dict[str, int | float]:
    """Compare all paired outputs and count the assignments checked."""
    a, left = load(base)
    b, right = load(proposed)
    check_stacks(a["stack"], b["stack"])
    require(
        all(a[k] == b[k] for k in ("future", "examples", "seeds")),
        "Different comparison settings",
    )
    expected_cases = 80 + 9 * int(a["examples"]) + a["seeds"]
    require(
        len(left) == len(right) == expected_cases,
        f"Expected {expected_cases} cases in both files",
    )
    require(
        len({row["case"] for row in left}) == len(left), "Duplicate comparison case"
    )
    summary: Counter[str] = Counter()
    maximum = 0
    for x, y in zip(left, right, strict=True):
        name = x["case"]
        for field in ("case", "frames", "expected_missing", "imbalance_MW"):
            require(x[field] == y[field], f"Mismatched {field} for {name}")
        for before, after in zip(x["assignments"], y["assignments"], strict=True):
            require(
                before["shape"] == after["shape"],
                f"Assignment shape changed for {name}",
            )
            if before["kind"] == "frame":
                require(
                    after["kind"] == candidate_rhs,
                    f"Expected {candidate_rhs} assignment for {name}",
                )
                summary["checked_labels"] += 1
            else:
                require(
                    before["kind"] == after["kind"] == "scalar",
                    f"Expected scalar assignment for {name}",
                )
                summary["scalar_zeros"] += 1
        expected_missing = {}
        if name.startswith("example/ac_dc_meshed/"):
            missing = 12 if name.endswith("/partial") else 40
            expected_missing = {"Link.p0": missing, "Link.p1": missing}
        require(
            x["expected_missing"] == expected_missing,
            f"Unexpected missing cells for {name}",
        )
        summary["cases"] += 1
        summary["frames"] += len(x["frames"])
        summary["cells"] += inspect_frames(x)
        summary["missing_cells"] += sum(x["expected_missing"].values())
        maximum = max(maximum, x["imbalance_MW"])
    return {**summary, "max_imbalance_MW": maximum}


def benchmark(path: Path) -> list[Record]:
    """Check the paired trial design and summarize timings for each case."""
    header, data = load(path)
    check_stacks(header["environments"]["base"], header["environments"]["candidate"])
    counts = header["passes"]
    require(
        counts >= 2 and counts % 2 == 0, "Expected a positive even number of passes"
    )
    cases = SUITES[header["suite"]]
    results = defaultdict(list)
    diagnostics = {}
    fingerprints: dict[tuple[int | str, ...], Record] = {}
    for item in data:
        inspect_frames(item)
        case = tuple(item["case"])
        require(list(case) in cases, f"Unknown benchmark case {case}")
        require(
            fingerprints.setdefault(case, item["frames"]) == item["frames"],
            f"Output changed for {case}",
        )
        if item["pass"] == -1:
            require(
                case not in diagnostics and "ns" not in item,
                f"Duplicate or timed profile for {case}",
            )
            diagnostics[case] = item["writes"]
        else:
            require(
                all(item["ns"][k] > 0 for k in ("base", "candidate")),
                f"Invalid duration for {case}",
            )
            results[case].append(item)
    require(
        len(diagnostics) == len(cases) * int(header["profile"]),
        "Incorrect profile count",
    )
    require(len(results) == len(cases), "Missing timed cases")
    output = []
    for k in cases:
        key = tuple(k)
        pairs = results[key]
        require(
            [x["pass"] for x in pairs] == list(range(counts)),
            f"Invalid trial order for {key}",
        )
        expected = {"base": counts // 2, "candidate": counts // 2}
        require(
            Counter(p["first"] for p in pairs) == expected,
            f"Unbalanced trial order for {key}",
        )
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


def main() -> None:
    """Show a correctness comparison or a timing summary."""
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
        progress(
            json.dumps(
                verify(*args.compare, candidate_rhs=args.candidate_rhs), indent=2
            )
        )
    if args.benchmark:
        for item in benchmark(args.benchmark):
            case = " ".join(map(str, item["case"]))
            progress(
                f"{case} {item['base_ms']:.2f} -> {item['candidate_ms']:.2f} ms "
                f"{item['paired_median']:.2f}x "
                f"{item['faster_pairs']}/{item['pairs']}"
            )


if __name__ == "__main__":
    main()
