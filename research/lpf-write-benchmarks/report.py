# SPDX-License-Identifier: MIT
"""Build a portable report from the checked raw results. No network requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import audit
import review
from bench import progress, require

HERE = Path(__file__).resolve().parent
GROUPS = {
    "alone-306-periods-8": "Full periods · standalone",
    "alone-306-selection-6": "Snapshot selection · standalone",
    "release-306-report-6": "Injection array · PyPSA 1.4.0",
    "master-306-report-6": "Injection array · development",
    "paths-306": "Injection array · input layout",
    "master-306-wide-6": "Injection array · network size",
    "master-306-hours-6": "Injection array · number of hours",
    "rows-306-periods-8": "Full periods · on top of the array",
    "rows-305-periods-6": "Full periods · pandas 3.0.5",
    "rows-306-selection-6": "Snapshot selection · combined",
}
LABELS = {
    "base": "Original",
    "alone": "Full slice",
    "alt": "Array",
    "rows": "Array + full slice",
    "release": "Original",
    "release-alt": "Array",
}


def extract(folder: Path, summary: review.Record) -> review.Record:
    """Combine summary statistics with the raw timed pairs for each chart."""
    groups = []
    for key, title in GROUPS.items():
        if key not in summary["benchmarks"]:
            continue
        left, right, version, *_ = audit.SERIES[key]
        _, samples = review.load(folder / (key + ".jsonl"))
        entries = []
        for row in summary["benchmarks"][key]:
            raw = [
                [p["first"], p["ns"]["base"], p["ns"]["candidate"]]
                for p in samples
                if p["case"] == row["case"] and p["pass"] >= 0
            ]
            require(len(raw) == row["pairs"], f"Incorrect timing count for {key}")
            entries.append({**row, "raw": raw})
        groups.append(
            {
                "key": key,
                "title": title,
                "baseline": LABELS[left],
                "candidate": LABELS[right],
                "pypsa": "1.4.0" if left == "release" else "715ffe8",
                "stack": audit.VERSIONS[version],
                "entries": entries,
            }
        )
    return {
        "groups": groups,
        "checks": summary["correctness"],
        "traces": summary["traces"],
        "controls": summary["controls"],
        "pairs": summary["timed_pairs"],
        "caseCount": summary["timed_cases"],
    }


def render(data: review.Record) -> str:
    """Embed the measurements as JSON in the offline HTML template."""
    source = (HERE / "report.tpl").read_text(encoding="utf-8")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    require(
        source.count("@@MEASUREMENTS@@") == 1, "Expected one measurements placeholder"
    )
    return source.replace("@@MEASUREMENTS@@", raw)


def main() -> None:
    """Audit a measurement archive and write a standalone report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE / "report.html")
    args = parser.parse_args()
    audit.audit(args.folder)
    summary = json.loads((args.folder / "summary.json").read_bytes())
    require(
        GROUPS.keys() == summary["benchmarks"].keys(),
        "Report groups differ from the benchmark series",
    )
    result = render(extract(args.folder, summary))
    args.out.write_text(result, encoding="utf-8")
    progress(f"Wrote {len(result)} characters to {args.out}")


if __name__ == "__main__":
    main()
