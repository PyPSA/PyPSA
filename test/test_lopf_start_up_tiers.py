# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Tests for hot and warm start-up cost tiers."""

import pandas as pd
import pytest


def test_start_up_tiers_by_downtime(tier_uc_network, tiers):
    load = [0.0] * 36
    for t in (0, 3, 10, 35):
        load[t] = 50.0
    n = tier_uc_network(load, **tiers)
    status, _ = n.optimize()
    assert status == "ok"

    hot = n.c.generators.dynamic.start_up_hot["gen"]
    warm = n.c.generators.dynamic.start_up_warm["gen"]
    assert hot.round(6).to_dict() == {t: float(t == 3) for t in range(36)}
    assert warm.round(6).to_dict() == {t: float(t == 10) for t in range(36)}
    assert n.objective == pytest.approx(4 * 50 + 10 + 50 + 100)


def test_start_up_tiers_hot_only_has_no_warm_variable(tier_uc_network):
    load = [50.0, 0, 0, 50.0, 0, 0, 0, 0, 0, 0, 50.0]
    n = tier_uc_network(
        load, start_up_cost_hot=10, max_down_time_hot=4, max_down_time_warm=12
    )
    n.optimize()
    assert "Generator-start_up_hot" in n.model.variables
    assert "Generator-start_up_warm" not in n.model.variables
    assert n.objective == pytest.approx(3 * 50 + 10 + 100)


def test_start_up_tiers_series_cost(tier_uc_network):
    n = tier_uc_network(
        [50.0, 0, 0, 50.0, 0],
        start_up_cost_hot=10,
        max_down_time_hot=4,
    )
    n.c.generators.dynamic.start_up_cost_hot["gen"] = [10, 10, 10, 30, 10]
    n.optimize()
    assert n.objective == pytest.approx(2 * 50 + 30)


@pytest.mark.parametrize(("time_hot", "start_cost"), [(4, 10), (3.9, 100)])
def test_start_up_tiers_count_hours_with_weightings(
    time_hot, start_cost, tier_uc_network
):
    n = tier_uc_network(
        [50.0, 0, 0, 50.0],
        start_up_cost_hot=10,
        max_down_time_hot=time_hot,
    )
    n.snapshot_weightings.loc[:, :] = 2.0
    n.optimize()
    assert n.objective == pytest.approx(2 * 50 * 2 + start_cost)


def test_start_up_tiers_stop_at_period_boundary(tier_uc_network):
    snapshots = pd.MultiIndex.from_product([[2020, 2030], [0, 1]])
    n = tier_uc_network(
        [50.0, 0, 50.0, 0],
        snapshots=snapshots,
        start_up_cost_hot=10,
        max_down_time_hot=4,
    )
    n.investment_periods = [2020, 2030]
    status, _ = n.optimize(multi_investment_periods=True)
    assert status == "ok"
    hot = n.c.generators.dynamic.start_up_hot["gen"]
    assert hot.abs().max() < 1e-6
    assert n.objective == pytest.approx(2 * 50 + 100)


def test_start_up_tiers_linearized_is_relaxation(tier_uc_network, tiers):
    load = [50.0, 0, 0, 50.0, 0, 0, 0, 0, 0, 0, 50.0]
    objective = {}
    for linearized in (False, True):
        n = tier_uc_network(load, **tiers)
        n.optimize(linearized_unit_commitment=linearized)
        objective[linearized] = n.objective
    assert "Generator-start_up_hot" in n.model.variables
    assert objective[True] <= objective[False] + 1e-6
    assert objective[False] == pytest.approx(3 * 50 + 10 + 50)


def test_no_tier_attributes_keep_model_unchanged(tier_uc_network):
    n = tier_uc_network([50.0, 0, 0, 50.0])
    n.optimize()
    names = list(n.model.constraints)
    assert not any("start-up-" in name for name in names)
    assert not any(
        "start_up_hot" in v or "start_up_warm" in v for v in n.model.variables
    )
    assert n.objective == pytest.approx(2 * 50 + 100)


def test_start_up_tiers_ignored_for_modular_units(tier_uc_network):
    n = tier_uc_network(
        [50.0] * 10 + [300.0],
        p_nom=300,
        p_nom_mod=100,
        up_time_before=1,
        start_up_cost_hot=10,
        max_down_time_hot=4,
    )
    status, _ = n.optimize()
    assert status == "ok"
    assert "Generator-start_up_hot" not in n.model.variables
    assert n.objective == pytest.approx(1000)


def test_start_up_tiers_ban_switch_pairs_while_on(tier_uc_network):
    n = tier_uc_network(
        [50.0] * 4, start_up_cost=0, start_up_cost_hot=0, max_down_time_hot=4
    )

    def force_pair(n, sns):
        n.model.add_constraints(
            n.model["Generator-start_up"].sel(name="gen", snapshot=2) >= 1,
            name="force-pair",
        )

    status, _ = n.optimize(extra_functionality=force_pair)
    assert status == "warning"


def test_start_up_tiers_opex_matches_objective_stochastic(tier_uc_network):
    load = [50.0, 0, 0, 50.0, 0, 0, 0, 0, 0, 0, 50.0]
    n = tier_uc_network(
        load, start_up_cost_hot=10, max_down_time_hot=4, start_up_cost_warm=50
    )
    n.c.generators.static["max_down_time_warm"] = 12
    n.set_scenarios({"a": 0.5, "b": 0.5})
    status, _ = n.optimize()
    assert status == "ok"
    opex = n.statistics.opex(groupby=False).groupby(level="scenario").sum()
    weights = n.scenario_weightings["weight"]
    assert (opex * weights).sum() == pytest.approx(n.objective)
