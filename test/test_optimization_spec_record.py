# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The spec build with its plain keys read off the record a network was opened from.

Each optimisation of a case also exports the network to a record, opens it
lazily and builds it inside `record.direct()`; both models must be equal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("datarecord")

from _cases import CASES
from linopy.testing import assert_model_equal

import pypsa
from pypsa.optimization.optimize import OptimizationAccessor
from pypsa.optimization.spec import record
from pypsa.optimization.spec.record import Reads, direct

if TYPE_CHECKING:
    from pathlib import Path

#: The cases a record holds: the others have integer snapshots, which export refuses.
RECORD_CASES = [
    "ac_dc_meshed",
    "ac_dc_meshed_operational_limit",
    "ac_dc_meshed_stochastic",
    "ac_dc_meshed_snapshot_subset",
    "ac_dc_meshed_inactive_unit",
    "storage_hvdc",
    "storage_hvdc_operational_limit",
    "scigrid_de",
    "scigrid_de_security_constrained",
    "scigrid_de_transmission_losses",
    "model_energy",
    "stochastic_network",
]
REASONS = {v for k, v in vars(record).items() if k.isupper() and isinstance(v, str)}


def built(case: str, root: Path) -> list[Reads]:
    """Run `case` with each optimisation repeated on its record, directly; assert both models equal."""
    logs: list[Reads] = []
    opened: list[pypsa.Network] = []

    def hooked(name: str):
        original = getattr(OptimizationAccessor, name)

        def run(self, *args, **kwargs):
            n = self._n
            if any(n is m for m in opened):
                return original(self, *args, **kwargs)
            path = root / f"{case}-{len(opened)}"
            n.export_to_datarecord(path)
            out = original(self, *args, **kwargs)
            lazy = pypsa.Network(path)
            opened.append(lazy)
            with direct() as reads:
                getattr(lazy.optimize, name)(*args, **kwargs)
            assert_model_equal(n.model, lazy.model)
            logs.append(reads)
            return out

        return run

    with (
        pytest.MonkeyPatch.context() as mp,
        pypsa.option_context("params.optimize.formulation", "spec"),
    ):
        for name in ("__call__", "optimize_security_constrained"):
            mp.setattr(OptimizationAccessor, name, hooked(name))
        CASES[case]()
    return logs


@pytest.fixture(scope="module")
def reads(tmp_path_factory: pytest.TempPathFactory):
    cache: dict[str, list[Reads]] = {}

    def of(case: str) -> list[Reads]:
        if case not in cache:
            cache[case] = built(case, tmp_path_factory.mktemp(case))
        return cache[case]

    return of


@pytest.mark.parametrize("case", RECORD_CASES)
def test_direct_build_equals_in_memory(case: str, reads) -> None:
    logs = reads(case)
    assert logs
    for log in logs:
        assert log.direct
        assert not log.direct & log.pandas.keys()
        assert set(log.pandas.values()) <= REASONS


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("Generator_p_nom_extendable", None),
        ("Generator_sign", None),
        ("Generator_e_sum_max", None),
        ("Generator_bus", None),
        ("Line_bus0", None),
        ("Generator_p_max_pu", None),
        ("Load_p_set", None),
        ("Line_carrier", record.REWRITTEN),
        ("Generator_active", record.PROVIDER),
        ("Generator", record.PROVIDER),
    ],
)
def test_direct_or_pandas(key: str, reason: str | None, reads) -> None:
    (log,) = reads("ac_dc_meshed")
    if reason is None:
        assert key in log.direct
    else:
        assert log.pandas[key] == reason
