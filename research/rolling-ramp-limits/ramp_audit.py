# SPDX-License-Identifier: MIT
"""Recheck the recorded PyPSA results with a standalone analytical model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import family
import longer
import stitch
import vertices
from family import require

if TYPE_CHECKING:
    from collections.abc import Iterator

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


Record = dict[str, Any]
Summary = dict[str, int]


def metadata(tag: str) -> dict[str, str]:
    """Return the expected revision and software versions for a solver stack."""
    highs, pandas, numpy = STACKS[tag]
    return {
        "target": COMMIT,
        "abstract_sha256": DIGEST,
        "linopy": "0.10.1",
        "highs": highs,
        "pandas": pandas,
        "numpy": numpy,
    }


def read(folder: Path, group: str, tag: str) -> list[Record]:
    """Load measurements after checking the source and solver metadata."""
    path = folder / f"{group}-{tag}.jsonl"
    with path.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        if meta != metadata(tag):
            msg = f"Unexpected source or software in {path.name}"
            raise ValueError(msg)
        return [json.loads(line) for line in stream]


def check_case(row: Record, case: family.Case | longer.Case, group: str) -> None:
    """Compare one recorded case with its analytical solution."""
    if not __debug__:
        msg = "Run without -O"
        raise RuntimeError(msg)
    narrow = group == "family"
    require(narrow == (len(case) == 3), "Case parameters do not match group")
    modes = family.MODES if narrow else ["full", "plan", "bridge"]
    require(tuple(row["case"]) == case, "Unexpected case parameters")
    required = {"case", *modes}
    if not narrow:
        required.add("edges")
    require(set(row) == required, "Unexpected fields in case record")
    for mode in modes:
        result = row[mode]
        for values in (result["p"], result["plan"]):
            if values is not None:
                require(
                    all(type(n) in (int, float) for vector in values for n in vector),
                    "Dispatch entries must be numbers",
                )
        if result["cost"] is not None:
            require(type(result["cost"]) in (int, float), "Cost must be a number")
        require(set(result) == RESULT_FIELDS, "Unexpected solver result fields")
        require(
            type(result["pre_solves"]) is int and type(result["bridges"]) is int,
            "Pre-solve and bridge counts must be integers",
        )
        if len(case) == 3:
            family.verify_result(case, mode, result)
        else:
            edges = row["edges"] if mode == "bridge" else []
            longer.verify(case, mode, result, edges)
    require(
        family.near(row["full"]["cost"], row["bridge"]["cost"]),
        "Bridge and full-horizon costs differ",
    )


def table(folder: Path, group: str, tag: str) -> Summary:
    """Verify all cases for one stack and count solver outcomes."""
    if group not in ("family", "overlap"):
        raise ValueError(group)
    cases: list[family.Case | longer.Case] = (
        list(family.cases()) if group == "family" else list(longer.cases())
    )
    data = read(folder, group, tag)
    require(len(set(cases)) == len(cases) == len(data), "Missing or duplicated cases")
    for row, case in zip(data, cases, strict=True):
        check_case(row, case, group)
    failed = sum(row["plan"]["status"] == "infeasible" for row in data)
    require(
        failed == (24 if group == "family" else 38),
        "Unexpected number of infeasible plans",
    )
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


def calculate(folder: Path) -> dict[str, dict[str, Summary]]:
    """Check exact optima and compare the two solver runs."""
    if not __debug__:
        msg = "Run without -O"
        raise RuntimeError(msg)
    for case in family.cases():
        vertices.check(case)
    out = {}
    for tag in STACKS:
        out[tag] = {group: table(folder, group, tag) for group in ("family", "overlap")}
    for group in ["family", "overlap"]:
        if read(folder, group, "1") != read(folder, group, "2"):
            msg = f"Solver records differ for {group}"
            raise ValueError(msg)
    if out["1"] != out["2"]:
        msg = "The solver runs have different results"
        raise ValueError(msg)
    return out


def rows(folder: Path) -> Iterator[Record]:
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
            require(
                (failure is not None) == (deficit > 0),
                "Failure disagrees with the predicted ramp gap",
            )
            require(
                family.near(record["full"]["cost"], record["bridge"]["cost"]),
                "Inconsistent costs in case table",
            )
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


def case_table(folder: Path) -> bytes:
    """Return the stable CSV representation used in the archive."""
    records = list(rows(folder))
    require(len(records) == 70, "Expected 70 cases")
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue().encode("utf-8")


def digests(folder: Path) -> dict[str, str]:
    """Hash the four raw result files and the derived CSV table."""
    expected = {f"{g}-{t}.jsonl" for g in ["family", "overlap"] for t in STACKS}
    require(
        {p.name for p in folder.glob("*.jsonl")} == expected,
        "Unexpected set of solver output files",
    )
    expected.add("cases.csv")
    return {
        k: hashlib.sha256((folder / k).read_bytes()).hexdigest()
        for k in sorted(expected)
    }


def audit(folder: Path) -> None:
    """Validate the archived files and summarize both solver runs."""
    data = calculate(folder)
    if case_table(folder) != (folder / "cases.csv").read_bytes():
        msg = "Case table disagreeing with source measurements"
        raise ValueError(msg)
    evidence = {"summary": data, "sha256": digests(folder)}
    if evidence != json.loads((folder / "summary.json").read_bytes()):
        msg = "Summary or archived records have changed"
        raise ValueError(msg)
    stitch.check()
    sys.stdout.write(
        "The exact vertex solutions agree with the two-snapshot formulas.\n"
    )
    for tag, groups in data.items():
        for label, result in groups.items():
            sys.stdout.write(
                f"{STACKS[tag][0]} {label} {result['instances']} instances, "
                f"{result['plan_infeasible']} infeasible plans, "
                f"{result['bridge_matches_full']} full costs recovered\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "data")
    audit(parser.parse_args().folder)
