# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Equivalence of the spec formulation and the classic formulation.

Each case solves a fixed network with both formulations in one run and
compares the optimal objectives.
"""

from __future__ import annotations

import pytest
from _cases import CASES

import pypsa
from pypsa._linopy_compat import linopy_uses_v1

RELATIVE_TOLERANCE = 1e-6
CLASSIC_V1_BUG = pytest.mark.xfail(
    linopy_uses_v1(),
    reason="The classic growth limit loses its `name` dimension under linopy v1.",
    strict=True,
)


def total_cost(case: str, formulation: str) -> float:
    """Return the optimal objective of a case, with the constant term."""
    with pypsa.option_context("params.optimize.formulation", formulation):
        n = CASES[case]()
    assert n.objective is not None
    assert n.objective_constant is not None
    return n.objective + n.objective_constant


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, marks=CLASSIC_V1_BUG)
        if case == "multi_period_growth_limit"
        else case
        for case in CASES
    ],
)
def test_spec_matches_classic(case: str) -> None:
    classic = total_cost(case, "classic")
    assert total_cost(case, "spec") == pytest.approx(classic, rel=RELATIVE_TOLERANCE)
