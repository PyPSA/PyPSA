# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT
"""Compare real PyPSA NetCDF imports, including asymmetric default filtering."""

from __future__ import annotations

import pytest

from examples import examples


@pytest.fixture(scope="module")
def checks() -> dict:
    return examples()


@pytest.mark.parametrize("name", ["different_membership", "different_order"])
def test_position_changes_branch_values(checks: dict, name: str) -> None:
    case = checks["examples"][name]
    assert case["positional"]
    assert case["position_would_change_values"]
    assert not case["omitted_in_strict_trial"]
    assert case["reason"] == "different labels or order"
    assert case["baseline_p1"]["A"] != case["position_only_p1"]["A"]


def test_default_filtering_keeps_different_columns(checks: dict) -> None:
    case = checks["examples"]["different_membership"]
    assert case["exported_p0_columns"] == ["A"]
    assert case["exported_p1_columns"] == ["B"]
    assert case["baseline_p1"] == {"A": [0, 0], "B": [-15, -25]}
    assert case["position_only_p1"] == {"A": [-15, -25], "B": [0, 0]}


def test_different_column_order(checks: dict) -> None:
    case = checks["examples"]["different_order"]
    assert case["exported_p0_columns"] == ["A", "B"]
    assert case["exported_p1_columns"] == ["B", "A"]
    assert case["baseline_p1"] == {"A": [-20, -30], "B": [-15, -25]}
    assert case["position_only_p1"] == {"A": [-15, -25], "B": [-20, -30]}


def test_one_step_and_signed_zero(checks: dict) -> None:
    case = checks["examples"]["signed_zero"]
    assert case["positional"]
    assert not case["omitted_in_strict_trial"]
    assert case["zero_sign_changes"] == 1
    assert not checks["examples"]["one_step"]["positional"]


def test_deletion_is_conservative(checks: dict) -> None:
    evidence = checks["examples"]
    assert {k for k, row in evidence.items() if row["omitted_in_strict_trial"]} == {
        "identical",
        "linear_power_flow",
    }
    assert evidence["ac_power_flow"]["reason"] == "different values"
    assert all(row["baseline_p1"] == row["checked_p1"] for row in evidence.values())


@pytest.mark.parametrize(
    ("name", "expected"),
    [("default", 4), ("explicit_none", 4), ("empty_mapping", 0), ("level_one", 1)],
)
def test_compression_filters(checks: dict, name: str, expected: int) -> None:
    observed = checks["compression"][name]
    assert observed["level"] == expected
    assert observed["zlib"] is (expected > 0)
