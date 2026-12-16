# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""
Test the consistency check for the CP > IP > C precedence of storage levels.
"""

import logging
from typing import Any

import pandas as pd
import pytest

import pypsa
from pypsa.consistency import ConsistencyError

STORAGE_UNIT = {
    "component": "StorageUnit",
    "attrs": {"p_nom": 1, "max_hours": 1, "state_of_charge_initial": 0.5},
    "level": "state of charge",
    "initial": "state_of_charge_initial",
    "c": "cyclic_state_of_charge",
    "cp": "cyclic_state_of_charge_per_period",
    "ip": "state_of_charge_initial_per_period",
}

STORE = {
    "component": "Store",
    "attrs": {"e_nom": 1, "e_initial": 0.5},
    "level": "energy level",
    "initial": "e_initial",
    "c": "e_cyclic",
    "cp": "e_cyclic_per_period",
    "ip": "e_initial_per_period",
}

SPECS = pytest.mark.parametrize(
    "spec", [STORAGE_UNIT, STORE], ids=["StorageUnit", "Store"]
)


def ignored(spec: dict) -> str:
    return f"Cyclic {spec['level']} overrules initial {spec['level']}"


def ip_wins(spec: dict) -> str:
    return f"`{spec['ip']}=True` overrides `{spec['c']}=True`"


def cp_wins(spec: dict) -> str:
    return f"`{spec['cp']}=True` overrides `{spec['c']}=True`"


@pytest.fixture
def network():
    def build(periods: bool = True) -> pypsa.Network:
        n = pypsa.Network()
        if periods:
            n.set_snapshots(
                pd.MultiIndex.from_tuples(
                    [(2030, 0), (2030, 1), (2040, 0), (2040, 1)],
                    names=["period", "timestep"],
                )
            )
            n.set_investment_periods([2030, 2040])
        else:
            n.set_snapshots(range(4))
        n.add("Bus", "bus")
        n.add("Carrier", "carrier")
        n.add("Load", "load", bus="bus", carrier="carrier", p_set=0.1)
        n.add(
            "Generator", "gen", bus="bus", carrier="carrier", p_nom=1, marginal_cost=10
        )
        return n

    return build


def add_storage(n: pypsa.Network, spec: dict, **flags: bool) -> None:
    attrs: dict[str, Any] = {spec[flag]: value for flag, value in flags.items()}
    n.add(
        spec["component"],
        "storage",
        bus="bus",
        carrier="carrier",
        marginal_cost=1,
        **spec["attrs"],
        **attrs,
    )


def check_messages(n: pypsa.Network, caplog: pytest.LogCaptureFixture) -> str:
    with caplog.at_level(logging.WARNING):
        n.consistency_check()
    return "\n".join(r.getMessage() for r in caplog.records)


@SPECS
@pytest.mark.parametrize(
    ("periods", "flags", "expected", "unexpected"),
    [
        (False, {"c": True}, [ignored], [ip_wins, cp_wins]),
        (True, {"c": True}, [ignored], [ip_wins, cp_wins]),
        (True, {"cp": True, "ip": True}, [ignored], [ip_wins, cp_wins]),
        (True, {"c": True, "cp": True}, [ignored, cp_wins], [ip_wins]),
        (True, {"c": True, "ip": True}, [ip_wins], [ignored, cp_wins]),
        (False, {"c": True, "ip": True}, [ignored], [ip_wins, cp_wins]),
        (False, {"c": True, "cp": True}, [ignored], [ip_wins, cp_wins]),
        (True, {"ip": True}, [], [ignored, ip_wins, cp_wins]),
    ],
)
def test_precedence_warnings(
    network, spec, caplog, periods, flags, expected, unexpected
):
    n = network(periods)
    add_storage(n, spec, **flags)
    messages = check_messages(n, caplog)

    for message in expected:
        assert message(spec) in messages
    for message in unexpected:
        assert message(spec) not in messages


@SPECS
def test_strict_raises(network, spec):
    n = network()
    add_storage(n, spec, c=True, ip=True)
    with pytest.raises(ConsistencyError, match=ip_wins(spec)):
        n.consistency_check(strict=["storage_level_precedence"])


@SPECS
def test_warning_with_scenarios(network, spec, caplog):
    """Warnings collapse the scenario dimension, also for scenario-specific levels."""
    n = network()
    add_storage(n, spec, c=True, cp=True)
    n.set_scenarios({"s1": 0.5, "s2": 0.5})
    n.c[spec["component"]].static.loc[("s1", "storage"), spec["initial"]] = 0
    messages = check_messages(n, caplog)

    for message in [ignored, cp_wins]:
        assert f"{spec['component']}s storage: {message(spec)}" in messages


@SPECS
def test_rolling_horizon_warns_once(network, spec, caplog):
    n = network(periods=False)
    add_storage(n, spec, c=True)
    with caplog.at_level(logging.WARNING):
        n.optimize.optimize_with_rolling_horizon(horizon=2)

    assert sum(ignored(spec) in r.getMessage() for r in caplog.records) == 1
