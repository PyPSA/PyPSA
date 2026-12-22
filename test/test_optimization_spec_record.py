# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The spec build of a network opened lazily from a record equals the in-memory build."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("datarecord")

from _cases import CASES
from datarecord.tools.base import UnsupportedRecordError
from linopy.testing import assert_model_equal

import pypsa
from pypsa.optimization.optimize import OptimizationAccessor

if TYPE_CHECKING:
    from pathlib import Path

INTEGER_SNAPSHOT_CASES = {
    "multi_period",
    "multi_period_expansion_limits",
    "multi_period_growth_limit",
    "multi_period_storage_primary_energy",
    "multi_period_storage_stochastic",
    "unit_commitment",
    "unit_commitment_link",
    "unit_commitment_extendable",
    "unit_commitment_extendable_linearized",
    "unit_commitment_linearized",
    "piecewise_costs",
    "multiport_process",
    "modular_cost_multi_period",
    "ramp_costs",
    "status_max",
    "ramp_limits_time_varying_start_up",
    "modular_build_cost",
    "semi_continuous",
}


def compared(case: str, root: Path) -> int:
    """Run `case`, rebuild each optimisation from a lazily opened record and compare."""
    count = 0
    busy = False

    def hooked(name: str):
        original = getattr(OptimizationAccessor, name)

        def run(self, *args, **kwargs):
            nonlocal count, busy
            if busy:
                return original(self, *args, **kwargs)
            busy = True
            try:
                n = self._n
                path = root / f"{case}-{count}"
                n.export_to_datarecord(path)
                out = original(self, *args, **kwargs)
                lazy = pypsa.Network(path)
                getattr(lazy.optimize, name)(*args, **kwargs)
                assert_model_equal(n.model, lazy.model)
                count += 1
                return out
            finally:
                busy = False

        return run

    with pytest.MonkeyPatch.context() as mp:
        for name in ("__call__", "optimize_security_constrained"):
            mp.setattr(OptimizationAccessor, name, hooked(name))
        CASES[case]()
    return count


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            marks=pytest.mark.xfail(
                case in INTEGER_SNAPSHOT_CASES,
                reason="export to a record refuses integer snapshots",
                raises=UnsupportedRecordError,
                strict=True,
            ),
        )
        for case in CASES
    ],
)
def test_record_build_equals_in_memory(case: str, tmp_path: Path) -> None:
    assert compared(case, tmp_path)
