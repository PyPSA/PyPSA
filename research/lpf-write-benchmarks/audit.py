# SPDX-License-Identifier: MIT
"""Check paired timings, the correctness matrix and diagnostic traces offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import controls
import review
from bench import SUITES, progress, require

HERE = Path(__file__).resolve().parent
VERSIONS = {
    "305": ("3.0.5", "2.4.6"),
    "306": ("3.0.6", "2.5.5"),
}
SOURCES = {
    "base": "76b2f21c2052a655fc8cf7d8f094004db21f2954aa5a2626401772a4e9e530bd",
    "alt": "0cd02001006c47a2247fd0f13ebf84a59d23a3482ff93037946c664d969b3150",
    "alone": "8a588f85fe1898ca35fa9c6ac291dfa6a56aadd103297356d650fc4ff9866e7d",
    "rows": "b1be95242ce935b41d548393c5700d8f125a593fad58000b64e8688c7a16df09",
    "release": "32a5454ae64092d841c56db718ecf9039728f6d53d61174b8ad4076aee700a89",
    "release-alt": "9b94a5045257ff34ed31e08c2847127a2b00e12bed232952b74b37326a29131a",
}
SERIES = {
    "release-306-report-6": ("release", "release-alt", "306", "report", 6, False),
    "master-306-report-6": ("base", "alt", "306", "report", 6, False),
    "paths-306": ("base", "alt", "306", "paths", 6, True),
    "rows-306-periods-8": ("alt", "rows", "306", "periods", 8, True),
    "rows-305-periods-6": ("alt", "rows", "305", "periods", 6, True),
    "alone-306-periods-8": ("base", "alone", "306", "periods", 8, True),
    "alone-306-selection-6": ("base", "alone", "306", "selection", 6, True),
    "rows-306-selection-6": ("alt", "rows", "306", "selection", 6, True),
    "master-306-wide-6": ("base", "alt", "306", "wide", 6, False),
    "master-306-hours-6": ("base", "alt", "306", "hours", 6, False),
}
TRACE_NAMES = {"base": "PyPSA", "alt": "proposed", "alone": "alone", "rows": "fullrows"}
OUTPUTS = {
    "Bus.p",
    "Bus.v_ang",
    "Bus.v_mag_pu",
    "Generator.p",
    "Line.p0",
    "Line.p1",
    "Load.p",
}


def environment(stack: dict[str, str], key: str, version: str) -> None:
    """Require an exact match to the measured source and library versions."""
    expected_version = "1.4.0" if key.startswith("release") else "1.4.1.dev0"
    df, array = VERSIONS[version]
    expected = {
        "python": "3.12.14",
        "platform": "Linux x86_64",
        "pandas": df,
        "numpy": array,
        "scipy": "1.18.1",
        "pypsa": expected_version,
        "power_flow_sha256": SOURCES[key],
    }
    if stack != expected:
        msg = f"Unexpected software stack for {key} on {version}"
        raise ValueError(msg)


def matrix(
    folder: Path, variant: str, version: str, options: str
) -> dict[str, int | float]:
    """Verify the labels, original missing cells and counters of every paired run."""
    base = folder / f"master-{version}-{options}-128-base.jsonl"
    candidate = folder / f"master-{version}-{options}-128-{variant}.jsonl"
    for key, path in [("base", base), (variant, candidate)]:
        header, samples = review.load(path)
        environment(header["stack"], key, version)
        require(header["future"] == (options == "future"), f"Wrong option in {path}")
        require(
            header["examples"] and header["seeds"] == 128,
            f"Wrong case selection in {path}",
        )
        require(
            [s["case"] for s in samples[-128:]] == [f"tree/{j}" for j in range(128)],
            f"Missing or reordered tree cases in {path}",
        )
        for case in samples:
            require(
                bool(case["assignments"]), f"Missing assignments for {case['case']}"
            )
            for item in case["assignments"]:
                require(
                    len(item["shape"]) == 2 and min(item["shape"]) > 0,
                    f"Invalid assignment shape for {case['case']}",
                )
    kind = "frame" if variant == "alone" else "array"
    stats = review.verify(base, candidate, candidate_rhs=kind)
    expected = {
        "cases": 217,
        "frames": 1706,
        "cells": 626964,
        "checked_labels": 291,
        "scalar_zeros": 12,
        "missing_cells": 184,
    }
    require(
        all(stats[k] == v for k, v in expected.items()),
        f"Unexpected coverage for {variant}: {stats}",
    )
    return stats


def benchmark(folder: Path, name: str) -> list[review.Record]:
    """Check pass order and frame coverage, then calculate paired statistics."""
    path = folder / (name + ".jsonl")
    header, rows = review.load(path)
    left, right, version, group, passes, profile = SERIES[name]
    environment(header["environments"]["base"], left, version)
    environment(header["environments"]["candidate"], right, version)
    settings = (header["suite"], header["passes"], header["profile"])
    require(settings == (group, passes, profile), f"Unexpected settings in {name}")
    cases = SUITES[group]
    require(
        len(rows) == len(cases) * (int(profile) + passes),
        f"Wrong trial count in {name}",
    )
    for i, row in enumerate(rows):
        position = i % len(cases)
        iteration = i // len(cases) - int(profile)
        require(
            row["case"] == cases[position] and row["pass"] == iteration,
            f"Wrong trial at row {i} of {name}",
        )
        first = "candidate" if (max(0, iteration) + position) % 2 else "base"
        require(row["first"] == first, f"Wrong process order at row {i} of {name}")
        review.inspect_ring(row)
        if iteration >= 0:
            require(
                set(row["ns"]) == {"base", "candidate"},
                f"Missing or extra timings at row {i} of {name}",
            )
            require(
                all(type(t) is int and t > 0 for t in row["ns"].values()),
                f"Invalid duration at row {i} of {name}",
            )
        else:
            for side in ["base", "candidate"]:
                trace = row["writes"][side]
                require(
                    trace["single_column_calls"] >= 0,
                    f"Negative call count at row {i} of {name}",
                )
                require(
                    trace["multi_index"] == (row["case"][-1] == "period"),
                    f"Wrong index type at row {i} of {name}",
                )
    return review.benchmark(path)


def profiles(folder: Path) -> dict[str, dict[str, int]]:
    """Require identical output digests in all four instrumented configurations."""
    outputs: dict[str, review.Record] = {}
    variants: dict[str, dict[str, int]] = {}
    for variant, filename in TRACE_NAMES.items():
        header, samples = review.load(folder / ("diag-" + filename + ".jsonl"))
        environment(header["stack"], variant, "306")
        require(
            [x["mode"] for x in samples] == ["plain", "period", "subset", "reversed"],
            f"Invalid selection order for {variant}",
        )
        variants[variant] = {}
        for r in samples:
            mode = r["mode"]
            require(r["size"] == 250, f"Unexpected network size for {variant}/{mode}")
            require(
                outputs.setdefault(mode, r["frames"]) == r["frames"],
                f"Different outputs for {variant}/{mode}",
            )
            require(
                set(r["calls"]) == set(r["frames"]) == OUTPUTS,
                f"Unexpected frame labels for {variant}/{mode}",
            )
            require(
                all(type(n) is int and n >= 0 for n in r["calls"].values()),
                f"Invalid call counts for {variant}/{mode}",
            )
            variants[variant][mode] = sum(r["calls"].values())
    expected = {
        "base": (250, 1513, 1513, 1513),
        "alt": (0, 1513, 1513, 1513),
        "alone": (250, 252, 1513, 1513),
        "rows": (0, 2, 1513, 1513),
    }
    for variant, counts in variants.items():
        require(
            tuple(counts.values()) == expected[variant],
            f"Unexpected calls for {variant}: {counts}",
        )
    return variants


def repeated(folder: Path) -> list[review.Record]:
    """Check the longer follow-up against both unmodified processes."""
    path = folder / "controls-306.jsonl"
    header, _ = review.load(path)
    require(header["passes"] == controls.TRIALS, "Wrong number of control trials")
    for key in controls.KEYS:
        variant = "alone" if key == "candidate" else "base"
        environment(header["environments"][key], variant, "306")
    return controls.summarize(path)


def calculate(folder: Path) -> review.Record:
    """Construct a concise summary using the archived records."""
    if not __debug__:
        msg = "Run without -O"
        raise RuntimeError(msg)
    checks = {}
    for version in VERSIONS:
        for opt in ["current", "future"]:
            for name in ["alt", "alone", "rows"]:
                checks[f"{version}-{opt}-{name}"] = matrix(folder, name, version, opt)
    perf = {k: benchmark(folder, k) for k in SERIES}
    return {
        "correctness": checks,
        "traces": profiles(folder),
        "controls": repeated(folder),
        "benchmarks": perf,
        "timed_pairs": sum(
            item["pairs"] for results in perf.values() for item in results
        ),
        "timed_cases": sum(len(results) for results in perf.values()),
    }


def expected_files() -> set[str]:
    """List the raw records needed for the report."""
    expected = {f"{k}.jsonl" for k in SERIES}
    expected.update(f"diag-{n}.jsonl" for n in TRACE_NAMES.values())
    expected.add("controls-306.jsonl")
    expected.update(
        f"master-{version}-{options}-128-{variant}.jsonl"
        for version in VERSIONS
        for options in ["current", "future"]
        for variant in TRACE_NAMES
    )
    return expected


def audit(folder: Path) -> None:
    """Compare the reconstructed summary with the archived presentation data."""
    info = json.loads((folder / "summary.json").read_bytes())
    reconstructed = calculate(folder)
    if info != reconstructed:
        msg = "Report disagrees with raw paired records"
        raise ValueError(msg)
    sample_digests = json.loads((folder / "digests.json").read_bytes())
    paths = sorted(folder.glob("*.jsonl"))
    actual = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    if actual != sample_digests:
        msg = "A raw record or its digest has changed"
        raise ValueError(msg)
    if expected_files() != set(actual):
        msg = "Unexpected set of raw data files"
        raise ValueError(msg)
    progress(f"Checked {len(info['correctness'])} comparisons of 217 cases each")
    progress(
        f"Matched {info['timed_pairs']} timed pairs in {info['timed_cases']} benchmark configurations"
    )
    progress(f"Pandas per-column calls at 250 buses {info['traces']}")
    triplets = sum(c["trials"] for c in info["controls"])
    progress(f"Repeated control triplets {triplets}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=HERE / "data")
    audit(parser.parse_args().folder)
