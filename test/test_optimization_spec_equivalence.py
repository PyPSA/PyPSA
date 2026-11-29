# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Equivalence gate of the spec build against the code-built formulation.

Each case solves a fixed network and compares its optimal objective with the
value recorded on `master`. Record the values again on a `master` checkout with
`python test/test_optimization_spec_equivalence.py <commit>`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from _cases import CASES

import pypsa

REFERENCE = Path(__file__).parent / "data" / "equivalence" / "objectives.json"
RELATIVE_TOLERANCE = 1e-6


def total_cost(case: str) -> float:
    """Return the optimal objective of a case, with the constant term."""
    n = CASES[case]()
    assert n.objective is not None
    assert n.objective_constant is not None
    return n.objective + n.objective_constant


@pytest.mark.parametrize("case", CASES)
def test_objective_matches_master(case: str) -> None:
    expected = json.loads(REFERENCE.read_text())["objectives"][case]
    objective = total_cost(case)
    assert objective == pytest.approx(expected, rel=RELATIVE_TOLERANCE)


if __name__ == "__main__":
    pypsa.options.future.exclude_objective_constant = False
    objectives = {}
    for case in CASES:
        start = time.perf_counter()
        objectives[case] = total_cost(case)
        print(f"{case}: {time.perf_counter() - start:.1f} s", file=sys.stderr)
    REFERENCE.parent.mkdir(exist_ok=True)
    record = {"commit": sys.argv[1], "objectives": objectives}
    REFERENCE.write_text(json.dumps(record, indent=2) + "\n")
