# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Experiment: the spec model built from a network opened lazily from its record.

Each case writes a network to a record, opens the record as a lazy network and
builds the spec model from it with each build in `BUILDS`. The model must match
the spec model of the network in memory.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("datarecord")

from _cases import (  # noqa: E402
    committable_extendable_network,
    multi_period_network,
    scigrid_de_network,
)

import pypsa  # noqa: E402
from pypsa.components.components import _UNREAD  # noqa: E402
from pypsa.optimization.spec.record_direct import Reads, direct_reads  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from linopy import Model

AXIS_TYPES = {"Bus", "Carrier", "SubNetwork", "Shape", "LineType", "TransformerType"}


def dated(n: pypsa.Network) -> pypsa.Network:
    """Give integer timesteps a timestamp each, as a record holds only timestamps."""
    steps = n.snapshots.get_level_values(-1)
    if isinstance(steps, pd.DatetimeIndex):
        return n
    stamps = pd.Timestamp("2030-01-01") + pd.to_timedelta(steps.astype(int), unit="h")
    index: pd.Index = pd.DatetimeIndex(stamps)
    if isinstance(n.snapshots, pd.MultiIndex):
        periods = n.snapshots.get_level_values(0)
        index = pd.MultiIndex.from_arrays([periods, stamps], names=n.snapshots.names)
    index.name = "snapshot"
    n._snapshots_data.index = index
    for c in n.components:
        for frame in c.dynamic.values():
            frame.index = index
    return n


def unique(n: pypsa.Network) -> pypsa.Network:
    """Prefix a name two component types share with its type, as a record holds each name once."""
    seen: set[str] = set()
    for c in n.components:
        if c.name in AXIS_TYPES:
            continue
        clash = [name for name in c.names if name in seen]
        if clash:
            c.rename_component_names(**{name: f"{c.name} {name}" for name in clash})
        seen |= set(c.names)
    return n


def cut(n: pypsa.Network, snapshots: int) -> pypsa.Network:
    n.set_snapshots(n.snapshots[:snapshots])
    return n


def ac_dc_stochastic() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.set_scenarios({"low": 0.3, "high": 0.7})
    p_set = n.c.loads.dynamic.p_set
    p_set.loc[:, "high"] = (p_set.loc[:, "high"] * 1.2).to_numpy()
    return n


def ac_dc_inactive_unit() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.c.generators.static.loc["Frankfurt Wind", "active"] = False
    return n


def multi_period_expansion_limits() -> pypsa.Network:
    n = multi_period_network()
    limits = {
        "line_volume": ("transmission_volume_expansion_limit", 150, "<=", "AC", None),
        "line_cost": ("transmission_expansion_cost_limit", 4_000, "==", "AC", 2030),
        "capacity": ("tech_capacity_expansion_limit", 300, "==", "gencarrier", 2020),
    }
    for name, (kind, constant, sense, carrier, period) in limits.items():
        n.add(
            "GlobalConstraint",
            name,
            type=kind,
            constant=constant,
            sense=sense,
            carrier_attribute=carrier,
            investment_period=period,
        )
    return n


def committable_extendable() -> pypsa.Network:
    """A committable and extendable unit without a capacity limit, so its big-M is inferred."""
    n = dated(committable_extendable_network())
    n.add("Carrier", "AC")
    n.c.generators.static.loc["flex", "p_nom_max"] = np.inf
    return n


def first_lines(n: pypsa.Network) -> pd.Index:
    return n.c.lines.static.index[:2]


CASES: dict[str, tuple[Callable[[], pypsa.Network], dict[str, Any]]] = {
    "ac_dc_meshed": (pypsa.examples.ac_dc_meshed, {}),
    "ac_dc_stochastic": (ac_dc_stochastic, {}),
    "ac_dc_inactive_unit": (ac_dc_inactive_unit, {}),
    "storage_hvdc": (lambda: unique(pypsa.examples.storage_hvdc()), {}),
    "scigrid_de": (lambda: unique(cut(scigrid_de_network(), 4)), {}),
    "scigrid_de_outages": (
        lambda: unique(cut(scigrid_de_network(), 1)),
        {"branch_outages": first_lines},
    ),
    "multi_period": (lambda: dated(multi_period_network()), {}),
    "multi_period_expansion_limits": (
        lambda: dated(multi_period_expansion_limits()),
        {},
    ),
    "multi_period_storage_stochastic": (
        lambda: dated(multi_period_network(storage=True, scenarios=True)),
        {},
    ),
    "stochastic_network": (lambda: cut(pypsa.examples.stochastic_network(), 24), {}),
    "model_energy": (lambda: cut(pypsa.examples.model_energy(), 24), {}),
    "unit_commitment_extendable": (committable_extendable, {}),
}


def spec_build(n: pypsa.Network, **options: Any) -> Model:
    return n.optimize.create_model(formulation="spec", **options)


READS: list[Reads] = []


def direct_build(n: pypsa.Network, *, relations: bool = True, **options: Any) -> Model:
    with direct_reads(relations=relations) as reads:
        m = spec_build(n, **options)
    READS.append(reads)
    return m


BUILDS: dict[str, Callable[..., Model]] = {
    "spec": spec_build,
    "positional": functools.partial(direct_build, relations=False),
    "direct": direct_build,
}


def prepared(name: str) -> tuple[pypsa.Network, dict[str, Any]]:
    """Return the network of a case in memory and its build options."""
    build, options = CASES[name]
    n = build()
    options = {k: v(n) if callable(v) else v for k, v in options.items()}
    return n, {**options, "multi_investment_periods": n.has_investment_periods}


def opened(path: Path) -> pypsa.Network:
    lazy = pypsa.Network(path)
    assert lazy.record is not None
    return lazy


def entries(m: Model) -> dict[str, tuple[tuple[int, ...], int]]:
    """Return the shape and the count of built cells of each variable and constraint."""
    items = [*m.variables.items(), *m.constraints.items()]
    return {k: (v.shape, int((v.labels.values != -1).sum())) for k, v in items}


def solved(m: Model) -> Model:
    status, condition = m.solve(solver_name="highs", output_flag=False)
    assert (status, condition) == ("ok", "optimal")
    return m


@pytest.fixture(scope="module", params=CASES)
def case(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, Any], Model]:
    """The record of a case, its build options and the solved spec model of its network in memory."""
    n, options = prepared(request.param)
    path = tmp_path_factory.mktemp(request.param) / "store"
    n.export_to_datarecord(path)
    return path, options, solved(spec_build(n, **options))


@pytest.mark.parametrize("build", BUILDS)
def test_lazy_build_matches(
    case: tuple[Path, dict[str, Any], Model], build: str
) -> None:
    path, options, expected = case
    found = solved(BUILDS[build](opened(path), **options))
    assert entries(found) == entries(expected)
    assert found.objective.value == pytest.approx(expected.objective.value, rel=1e-9)


def test_direct_build_hands_plain_reads_over_as_relations(
    case: tuple[Path, dict[str, Any], Model],
) -> None:
    path, options, _ = case
    direct_build(opened(path), **options)
    reads = READS[-1]
    assert reads.relations
    assert not reads.shadowed()
    assert not set(reads.relations) & set(reads.pandas)


def faulty() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    p_max_pu = n.c.generators.dynamic.p_max_pu
    p_max_pu.iloc[2, 0] = np.nan
    p_max_pu.iloc[3, 1] = np.inf
    n.c.generators.static.loc["Frankfurt Gas", "p_min_pu"] = 0.5
    n.c.generators.dynamic.p_max_pu["Frankfurt Gas"] = 0.4
    n.c.loads.dynamic.p_set.iloc[1, 0] = np.nan
    return n


@pytest.mark.parametrize("network", [faulty, pypsa.examples.ac_dc_meshed])
def test_record_checks_report_what_pandas_checks_report(
    network: Callable[[], pypsa.Network],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    n = network()
    n.export_to_datarecord(tmp_path / "store")
    with caplog.at_level("WARNING", logger="pypsa.consistency"):
        opened(tmp_path / "store").consistency_check()
        expected = sorted(caplog.messages)
        caplog.clear()
        lazy = opened(tmp_path / "store")
        with (
            direct_reads(relations=False),
            pypsa.option_context("debug.runtime_verification", False),
        ):
            lazy.consistency_check()
    assert sorted(caplog.messages) == expected
    held = {
        c.name: list(dict.keys(c._dynamic))
        for c in lazy.components
        if c._dynamic is not _UNREAD
    }
    assert not any(held.values()), held
