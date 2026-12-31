# SPDX-License-Identifier: MIT
"""Recheck the recorded PyPSA results with a standalone analytical model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import family
import longer
import stitch
import vertices

HERE = Path(__file__).resolve().parent
COMMIT = "e46ee0d1db4a5c6d7e9f51f64fb30641b21b92aa"
DIGEST = "01aef50a26f92a4a923f835337a0049a5a2ffdd7a4a81233037d0a8405631575"
STACKS = {"1": ("1.15.1", "3.0.5", "2.4.6"), "2": ("1.16.1", "3.0.6", "2.5.5")}
RESULT_FIELDS = {
    "status",
    "failed_window",
    "windows",
    "pre_solves",
    "bridges",
    "plan",
    "p",
    "cost",
}


def metadata(tag):
    highs, pandas, numpy = STACKS[tag]
    return {
        "target": COMMIT,
        "abstract_sha256": DIGEST,
        "linopy": "0.10.1",
        "highs": highs,
        "pandas": pandas,
        "numpy": numpy,
    }


def read(folder, group, tag):
    path = folder / f"{group}-{tag}.jsonl"
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        if meta != metadata(tag):
            raise ValueError(f"Unexpected source or software in {path.name}")
        return [json.loads(line) for line in stream]


def check_case(row, case, group):
    if not __debug__:
        raise RuntimeError("Run without -O")
    narrow = group == "family"
    modes = family.MODES if narrow else ["full", "plan", "bridge"]
    assert tuple(row["case"]) == case
    required = {"case", *modes}
    if not narrow:
        required.add("edges")
    assert set(row) == required
    for mode in modes:
        result = row[mode]
        for values in (result["p"], result["plan"]):
            if values is not None:
                assert all(type(n) in (int, float) for vector in values for n in vector)
        if result["cost"] is not None:
            assert type(result["cost"]) in (int, float)
        assert set(result) == RESULT_FIELDS
        assert type(result["pre_solves"]) is int and type(result["bridges"]) is int
        if narrow:
            family.verify_result(case, mode, result)
        else:
            edges = row["edges"] if mode == "bridge" else []
            longer.verify(case, mode, result, edges)
    assert family.near(row["full"]["cost"], row["bridge"]["cost"])


def table(folder, group, tag):
    if group not in ("family", "overlap"):
        raise ValueError(group)
    cases = list(family.cases() if group == "family" else longer.cases())
    data = read(folder, group, tag)
    assert len(set(cases)) == len(cases) == len(data)
    for row, case in zip(data, cases, strict=True):
        check_case(row, case, group)
    failed = sum(row["plan"]["status"] == "infeasible" for row in data)
    assert failed == (24 if group == "family" else 38)
    return {
        "instances": len(cases),
        "plan_infeasible": failed,
        "full_feasible": len(cases),
        "bridge_matches_full": len(cases),
        "constraints": sum(row["bridge"]["bridges"] for row in data),
        "observed_pre_solves": sum(
            row[mode]["pre_solves"] for row in data for mode in ("plan", "bridge")
        ),
        "window_calls_with_bridge": sum(len(row["bridge"]["windows"]) for row in data),
        "overlapping": 0 if group == "family" else sum(case[2] > 0 for case in cases),
    }


def calculate(folder):
    if not __debug__:
        raise RuntimeError("Run without -O")
    for case in family.cases():
        vertices.check(case)
    out = {}
    for tag in STACKS:
        out[tag] = {group: table(folder, group, tag) for group in ("family", "overlap")}
    for group in ["family", "overlap"]:
        if read(folder, group, "1") != read(folder, group, "2"):
            raise ValueError(f"Solver records differ for {group}")
    if out["1"] != out["2"]:
        raise ValueError("The solver runs have different results")
    return out


def rows(folder):
    """Use stack 1 for the detailed table. Both stacks must satisfy the oracle."""
    for group in ["family", "overlap"]:
        for record in read(folder, group, "1"):
            case = tuple(record["case"])
            if group == "family":
                side, availability, ramp = case
                horizon, overlap, count = 1, 0, 2
                deficit = 1 - 2 * availability - ramp
                bound_cost = record["bound"]["cost"]
            else:
                side, horizon, overlap, count = case
                demand, _, ramp, _ = longer.inputs(case)
                availability = 0
                start = record["plan"]["failed_window"][0]
                original = (
                    demand[start - 1] if side == "down" else 3 - demand[start - 1]
                )
                deficit = original - (count - start) * ramp
                bound_cost = None
            failure = record["plan"]["failed_window"]
            assert (failure is not None) == (deficit > 0)
            assert family.near(record["full"]["cost"], record["bridge"]["cost"])
            yield {
                "study": group,
                "ramp_direction": side,
                "snapshots": count,
                "horizon": horizon,
                "overlap": overlap,
                "a_MW": availability,
                "ramp_MW_per_step": ramp,
                "gap_MW": deficit,
                "full_cost": record["full"]["cost"],
                "bound_cost": bound_cost,
                "plan_status": record["plan"]["status"],
                "failed_window_start": failure[0] if failure else None,
                "plan_cost": record["plan"]["cost"],
                "bridge_cost": record["bridge"]["cost"],
                "bridge_constraints": record["bridge"]["bridges"],
            }


def case_table(folder):
    """Return the stable CSV representation used in the archive."""
    records = list(rows(folder))
    assert len(records) == 70
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue().encode("utf-8")


def digests(folder):
    expected = {f"{g}-{t}.jsonl" for g in ["family", "overlap"] for t in STACKS}
    assert {p.name for p in folder.glob("*.jsonl")} == expected
    expected.add("cases.csv")
    return {
        k: hashlib.sha256((folder / k).read_bytes()).hexdigest()
        for k in sorted(expected)
    }


def audit(folder):
    data = calculate(folder)
    if case_table(folder) != (folder / "cases.csv").read_bytes():
        raise ValueError("Case table disagreeing with source measurements")
    evidence = {"summary": data, "sha256": digests(folder)}
    if evidence != json.loads((folder / "summary.json").read_bytes()):
        raise ValueError("Summary or archived records have changed")
    stitch.check()
    print("The exact vertex solutions agree with the two-snapshot formulas.")
    for tag, groups in data.items():
        for label, result in groups.items():
            print(
                STACKS[tag][0],
                label,
                result["instances"],
                "instances,",
                result["plan_infeasible"],
                "infeasible plans,",
                result["bridge_matches_full"],
                "full costs recovered",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "data")
    audit(parser.parse_args().folder)
