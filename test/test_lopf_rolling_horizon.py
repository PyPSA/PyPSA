# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest

import pypsa


def assert_ramp_limits_respected(n, tol=0.0):
    ramping = n.c.generators.dynamic.p.diff().fillna(0)
    static = n.c.generators.static
    assert (ramping <= static.eval("ramp_limit_up * p_nom_opt") + tol).all().all()
    assert (ramping >= -static.eval("ramp_limit_down * p_nom_opt") - tol).all().all()


def get_network(committable):
    n = pypsa.Network(snapshots=range(12))

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        ramp_limit_up=0.1,
        ramp_limit_down=0.3,
        marginal_cost=20,
        capital_cost=200,
        p_nom=1000,
        committable=committable,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        ramp_limit_up=0.5,
        ramp_limit_down=0.5,
        marginal_cost=40,
        capital_cost=200,
        p_nom=1000,
        committable=committable,
    )

    n.add("Load", "load", bus="bus", p_set=[400, 600, 500, 800] * 3)

    return n


@pytest.mark.parametrize("committable", [True, False])
def test_rolling_horizon(committable):
    n = get_network(committable)
    # now rolling horizon
    for sns in np.array_split(n.snapshots, 4):
        status, condition = n.optimize(snapshots=sns)
        assert status == "ok"

    assert_ramp_limits_respected(n)


@pytest.mark.parametrize("committable", [True, False])
def test_rolling_horizon_integrated(committable):
    n = get_network(committable)
    n.add(
        "StorageUnit",
        "storage",
        bus="bus",
        p_nom=100,
        p_nom_extendable=False,
        marginal_cost=10,
    )

    n.optimize.optimize_with_rolling_horizon(horizon=3)
    assert_ramp_limits_respected(n)


def test_rolling_horizon_integrated_overlap():
    n = get_network(committable=True)
    n.add(
        "StorageUnit",
        "storage",
        bus="bus",
        p_nom=100,
        p_nom_extendable=False,
        marginal_cost=10,
    )

    with pytest.raises(ValueError):
        n.optimize.optimize_with_rolling_horizon(horizon=1, overlap=2)

    n.optimize.optimize_with_rolling_horizon(horizon=3, overlap=1)
    assert_ramp_limits_respected(n)


def test_rolling_horizon_committable_ramp_limits():
    n = pypsa.Network()
    n.set_snapshots(range(4))

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        p_nom=10000,
        ramp_limit_up=0.5,
        ramp_limit_start_up=0.1,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=False,
        marginal_cost=70,
        p_nom=1000,
    )

    n.add("Load", "load", bus="bus", p_set=[1500, 5000, 5000, 800])

    n.optimize.optimize_with_rolling_horizon(
        linearized_unit_commitment=True,
        horizon=2,
    )

    # Check dispatch for the first two snapshots against expected values
    assert n.generators_t.p.loc[0, "coal"] == 1500.0
    assert (
        n.generators_t.p.loc[0, "gas"] == 0.0 or n.generators_t.p.loc[0, "gas"] == -0.0
    )

    assert n.generators_t.p.loc[1, "coal"] == 4500.0
    assert n.generators_t.p.loc[1, "gas"] == 500.0


def test_rolling_horizon_committable_overlap_matches_full_run():
    n = pypsa.Network()
    n.set_snapshots(range(4))

    n.add("Bus", "bus")

    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        p_nom=10000,
        ramp_limit_up=0.5,
        ramp_limit_down=0.5,
        ramp_limit_start_up=0.1,
    )

    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        p_min_pu=0.0,
        marginal_cost=70,
        p_nom=2000,
        ramp_limit_up=0.8,
        ramp_limit_down=0.8,
        ramp_limit_start_up=0.2,
    )

    n.add("Load", "load", bus="bus", p_set=[1500, 5000, 5000, 800])

    # Full-horizon reference solution
    status_full, cond_full = n.optimize(
        snapshots=n.snapshots,
        linearized_unit_commitment=True,
    )
    assert status_full == "ok", (
        f"Full-horizon optimization failed with status {status_full}, "
        f"condition {cond_full}"
    )
    p_full = n.generators_t.p.copy()

    # Rebuild the same network for rolling horizon
    n.model.solver_model = None
    n_rh = n.copy()

    n_rh.optimize.optimize_with_rolling_horizon(
        linearized_unit_commitment=True,
        horizon=2,
        overlap=1,
    )

    p_rh = n_rh.generators_t.p

    # Dispatch trajectory should match full-horizon run for all snapshots
    assert p_rh.equals(p_full)

    assert_ramp_limits_respected(n_rh)


@pytest.mark.parametrize(
    ("gas_kwargs", "gas_ramp", "load", "check_ramp"),
    [
        pytest.param({"p_nom": 1000}, 0.5, [1000] * 6, True, id="fixed"),
        pytest.param(
            {"p_nom_extendable": True, "capital_cost": 100},
            0.3,
            [400, 450, 800, 820, 900, 880],
            False,
            id="extendable",
        ),
    ],
)
def test_rolling_horizon_noncommittable_ramp_at_seam(
    gas_kwargs, gas_ramp, load, check_ramp
):
    """Regression test for issue #1644.

    Non-committable generators carry no commitment status at a rolling-horizon
    seam. Reading ``status=0`` for them corrupted their seam ramp terms (the
    start-up/shut-down terms for fixed capacity, the capacity-relative term for
    extendable capacity), pinning dispatch at the seam and turning the window
    spuriously infeasible.
    """
    n = pypsa.Network(snapshots=range(6))
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_nom=500,
        p_min_pu=0.3,
        marginal_cost=20,
        ramp_limit_up=0.1,
        ramp_limit_down=0.1,
        ramp_limit_start_up=0.4,
        ramp_limit_shut_down=1.0,
    )
    n.add(
        "Generator",
        "gas",
        bus="bus",
        marginal_cost=40,
        ramp_limit_up=gas_ramp,
        ramp_limit_down=gas_ramp,
        **gas_kwargs,
    )
    n.add("Load", "load", bus="bus", p_set=load)

    n.optimize.optimize_with_rolling_horizon(linearized_unit_commitment=True, horizon=2)

    supply = n.c.generators.dynamic.p.sum(axis=1)
    demand = n.c.loads.dynamic.p_set.sum(axis=1)
    assert np.allclose(supply, demand)

    if check_ramp:
        assert_ramp_limits_respected(n, tol=1e-5)


def test_rolling_horizon_linearized_uc_with_ramp_limits():
    """
    Test rolling horizon with linearized UC and ramp limits on committables.

    Regression test for bug in issue #1454 where coordinate indexing in ramp limit constraints caused KeyError when using rolling horizon optimization with linearized unit commitment and ramp limits defined for committable generators.
    """
    n = pypsa.examples.scigrid_de()

    # Only first 4 snapshots for fast testing
    n.set_snapshots(n.snapshots[:4])

    # Set up a subset of committable generators with ramp limits
    disp = ["Gas", "Hard Coal", "Brown Coal", "Nuclear"]
    committable_mask = n.c.generators.static.carrier.isin(disp)
    n.c.generators.static.loc[committable_mask, "committable"] = True
    n.c.generators.static.loc[committable_mask, "ramp_limit_up"] = 0.5
    n.c.generators.static.loc[committable_mask, "ramp_limit_down"] = 0.5
    n.c.generators.static.loc[committable_mask, "ramp_limit_start_up"] = 0.5

    # This should complete without KeyError
    n.optimize.optimize_with_rolling_horizon(linearized_unit_commitment=True, horizon=2)

    # Lazy check for optimization going through
    assert n.objective > 0

    # Check ramping limits are respected for committable generators
    committable_gens = n.c.generators.static.index[committable_mask]
    ramping = n.c.generators.dynamic.p[committable_gens].diff().fillna(0)
    static = n.c.generators.static.loc[committable_gens]
    ramp_limits = static.eval("ramp_limit_up * p_nom_opt")
    assert (ramping.values <= ramp_limits.values[None, :] + 1e-5).all()


UNIT = {"Generator": {"bus": "bus"}, "Link": {"bus0": "fuel", "bus1": "bus"}}
UNIT["Process"] = UNIT["Link"]


@pytest.mark.parametrize(
    ("min_time", "horizon", "overlap"), [(4, 24, 8), (6, 4, 1)], ids=["long", "short"]
)
@pytest.mark.parametrize("linearized", [False, True], ids=["milp", "linearized"])
@pytest.mark.parametrize(
    ("component", "periods"),
    [("Generator", None), ("Link", None), ("Process", None), ("Generator", [1, 2])],
    ids=["Generator", "Link", "Process", "multi-period"],
)
def test_rolling_horizon_unit_commitment_seams(
    linearized, min_time, horizon, overlap, component, periods
):
    """Regression test for issue #1905.

    Start-ups, shut-downs and minimum up/down times stay consistent with the
    commitment status across window seams, also for fractional statuses.
    """
    n = pypsa.Network(snapshots=range(48))
    if periods:
        n.set_snapshots(pd.MultiIndex.from_product([periods, range(24)]))
        n.set_investment_periods(periods)
    n.add("Bus", ["bus", "fuel"])
    n.add("Generator", "supply", bus="fuel", p_nom=1000)
    n.add(
        component,
        "gen",
        **UNIT[component],
        marginal_cost=50,
        p_nom=100,
        p_min_pu=0.3,
        committable=True,
        min_up_time=min_time,
        min_down_time=min_time,
        start_up_cost=10000,
        shut_down_cost=5000,
        up_time_before=0,
        down_time_before=10,
    )
    availability = [0.8 if i % 24 < 12 else 0.3 for i in range(48)]
    n.add("Generator", "renewable", bus="bus", p_nom=80, p_max_pu=availability)
    load = [55.0] * 16 + [70.0] * 8 + [45.0, 55.0] * 4 + [35.0] * 16
    n.add("Load", "load", bus="bus", p_set=load)

    n.optimize.optimize_with_rolling_horizon(
        linearized_unit_commitment=linearized, horizon=horizon, overlap=overlap
    )

    dynamic = n.c[component].dynamic
    status = dynamic.status["gen"]
    start_up = dynamic.start_up["gen"]
    shut_down = dynamic.shut_down["gen"]
    switch = status.diff().fillna(status.iloc[0])
    assert np.allclose(start_up, switch.clip(lower=0), atol=1e-6)
    assert np.allclose(shut_down, (-switch).clip(lower=0), atol=1e-6)
    assert (start_up.rolling(min_time, min_periods=1).sum() <= status + 1e-6).all()
    assert (shut_down.rolling(min_time, min_periods=1).sum() <= 1 - status + 1e-6).all()
    assert shut_down.sum() > 0


ASSET = {
    "Generator": {"bus": "bus", "p_nom": 1000},
    "Link": {"bus0": "src", "bus1": "bus", "p_nom": 1000},
    "Process": {"bus0": "src", "bus1": "bus", "p_nom": 1000},
    "Store": {"bus": "bus", "e_nom": 1e5, "e_initial": 1e4},
}


def get_e_sum_network(component, attr, limit, kwargs, periods=None):
    n = pypsa.Network(snapshots=range(12))
    if periods:
        n.set_snapshots(pd.MultiIndex.from_product([periods, range(6)]))
        n.set_investment_periods(periods)
    n.add("Bus", ["bus", "src"])
    n.add("Generator", "src", bus="src", p_nom=1e4, p_min_pu=-1)
    n.add("Generator", "coal", bus="bus", marginal_cost=20, p_nom=1000)
    n.add(component, "gen", **{**ASSET[component], **kwargs, attr: limit})
    n.add("Load", "load", bus="bus", p_set=[400, 600, 500, 800] * 3)
    return n


SINK = {"p_nom": 100, "p_min_pu": -1, "p_max_pu": 0}
E_SUM_CASES = {
    "min": ({"marginal_cost": 40}, "e_sum_min", 1500.0, 0.0),
    "max": ({"marginal_cost": 10}, "e_sum_max", 3000.0, 400.0),
    "max-committable": (
        {"marginal_cost": 10, "committable": True, "p_min_pu": 0.4},
        "e_sum_max",
        2800.0,
        400.0,
    ),
    "sink-max": (SINK, "e_sum_max", -500.0, 0.0),
    "sink-min": ({**SINK, "marginal_cost": 30}, "e_sum_min", -500.0, -100.0),
    "min-retiring": (
        {"marginal_cost": 40, "build_year": 1, "lifetime": 1},
        "e_sum_min",
        1500.0,
        0.0,
    ),
    "min-extendable": (
        {
            "marginal_cost": 40,
            "p_nom_extendable": True,
            "p_nom_max": 1000,
            "capital_cost": 1,
        },
        "e_sum_min",
        1500.0,
        0.0,
    ),
}
E_SUM_PARAMS = [
    *(
        pytest.param(
            "Generator",
            key,
            overlap,
            periods,
            id=f"Generator-{key}-overlap{overlap}-{'multi' if periods else 'single'}",
        )
        for key in E_SUM_CASES
        for overlap in (0, 1)
        for periods in (None, [1, 2])
    ),
    *(
        pytest.param(component, key, 0, None, id=f"{component}-{key}")
        for component, keys in {
            "Link": ("min", "sink-max", "max-committable"),
            "Process": ("min", "sink-max"),
        }.items()
        for key in keys
    ),
]


@pytest.mark.parametrize(("component", "case", "overlap", "periods"), E_SUM_PARAMS)
def test_rolling_horizon_e_sum(component, case, overlap, periods):
    """Regression test for issue #1769.

    Volume limits refer to the whole horizon and are met exactly once, not
    once per window. Without foresight, a maximum is depleted and a minimum
    is filled as late as possible. An asset that retires after the first
    period is not expected to produce in later windows.
    """
    kwargs, attr, limit, first = E_SUM_CASES[case]
    n = get_e_sum_network(component, attr, limit, kwargs, periods)

    n.optimize.optimize_with_rolling_horizon(horizon=3, overlap=overlap)

    p = n.c[component].dynamic.p["gen"]
    assert p.sum() == pytest.approx(limit)
    assert p.iloc[0] == pytest.approx(first)
    assert n.c[component].static.loc["gen", attr] == limit


@pytest.mark.parametrize("case", ["min", "max"])
@pytest.mark.parametrize("horizon", [3, 12])
def test_e_sum_multi_invest(case, horizon):
    kwargs, attr, limit, _ = E_SUM_CASES[case]
    n = get_e_sum_network("Generator", attr, limit, kwargs, periods=[1, 2])
    n.investment_period_weightings["years"] = [1, 2]

    n.optimize.optimize_with_rolling_horizon(
        horizon=horizon, multi_investment_periods=True
    )

    p = n.c.generators.dynamic.p["gen"]
    years = n.investment_period_weightings.years
    assert p.mul(years, level="period").sum() == pytest.approx(limit)


def test_e_sum_store():
    n = get_e_sum_network("Store", "e_sum_min", 1500.0, {"marginal_cost": 40})

    n.optimize()

    assert n.c.stores.dynamic.p["gen"].sum() == pytest.approx(1500.0)


def test_rolling_horizon_e_sum_stochastic():
    n = get_e_sum_network("Link", "e_sum_min", 900.0, {"marginal_cost": 40})
    n.set_scenarios({"a": 0.5, "b": 0.5})

    n.optimize.optimize_with_rolling_horizon(horizon=3)

    c = n.c.links
    p = c.dynamic.p.xs("gen", axis=1, level="name")
    assert p.sum().to_list() == pytest.approx([900.0, 900.0])
    assert (c.static.xs("gen", level="name").e_sum_min == 900.0).all()


@pytest.mark.parametrize(
    ("component", "kwargs", "attr", "limit", "match"),
    [
        ("Generator", {"marginal_cost": 40}, "e_sum_min", 1500, "finite p_nom_max"),
        ("Link", {"marginal_cost": 40}, "e_sum_min", 1500, "finite p_nom_max"),
        ("Process", {"marginal_cost": 40}, "e_sum_min", 1500, "finite p_nom_max"),
        ("Store", {"marginal_cost": 1}, "e_sum_max", 3000, "finite max_hours"),
    ],
)
def test_rolling_horizon_e_sum_unbounded_capacity(
    component, kwargs, attr, limit, match, caplog
):
    if component != "Store":
        kwargs = {**kwargs, "p_nom_extendable": True, "capital_cost": 1}
    n = get_e_sum_network(component, attr, limit, kwargs)

    with pytest.raises(ValueError, match=rf"{component} \['gen'\].*{match}"):
        n.optimize.optimize_with_rolling_horizon(horizon=3)

    n.optimize.optimize_with_rolling_horizon(horizon=12)

    assert n.c[component].dynamic.p["gen"].sum() == pytest.approx(limit)
    assert "tracked across the rolling horizon" not in caplog.text


def test_rolling_horizon_failed_window(caplog):
    n = pypsa.Network(snapshots=range(6))
    n.add("Bus", "bus")
    n.add("Generator", "gen", bus="bus", p_nom=100, marginal_cost=1)
    n.add("Load", "load", bus="bus", p_set=[200] * 3 + [50] * 3)

    n.optimize.optimize_with_rolling_horizon(horizon=3)

    assert "Optimization failed" in caplog.text

    n.c.generators.static.loc["gen", "e_sum_max"] = 1000
    with pytest.raises(RuntimeError, match=r"\[0:2\] failed"):
        n.optimize.optimize_with_rolling_horizon(horizon=3)

    assert n.c.generators.static.loc["gen", "e_sum_max"] == 1000


def get_e_sum_plan_network(load, marginal_cost, p_nom=1.0, **kwargs):
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=load)
    n.add("Generator", "backup", bus="bus", p_nom=10, marginal_cost=1)
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=p_nom,
        marginal_cost=marginal_cost,
        **kwargs,
    )
    return n


E_SUM_PLAN_COSTS = [10, 9, 8, 7, 6, 5]
E_SUM_PLAN_CASES = {
    # load, p_nom, e_sum_min, horizon, overlap, solves with the bound
    "overlap": (0.5, 1.0, 1.5, 3, 1, False),
    "no-overlap": (0.5, 1.0, 1.5, 2, 0, False),
    "load-starts-at-zero": ([0, 0, 1, 1, 1, 1], 1.0, 4.0, 3, 1, True),
    "tight-capacity": (0.5, 0.5, 3.0, 3, 1, True),
}


@pytest.mark.parametrize("case", E_SUM_PLAN_CASES)
def test_rolling_horizon_e_sum_plan(case):
    """Regression test for issue #2073.

    The power limits overestimate the energy of later windows if the load is
    smaller than the capacity. A window then leaves more open than the later
    windows can deliver. The dispatch of a pre-solve is reachable.
    """
    load, p_nom, limit, horizon, overlap, solves = E_SUM_PLAN_CASES[case]

    def run(volume_limits):
        n = get_e_sum_plan_network(load, E_SUM_PLAN_COSTS, p_nom, e_sum_min=limit)
        n.optimize.optimize_with_rolling_horizon(
            horizon=horizon, overlap=overlap, volume_limits=volume_limits
        )
        return n

    if solves:
        run("bound")
    else:
        with pytest.raises(RuntimeError, match="volume limits"):
            run("bound")

    n = run("plan")
    assert n.c.generators.dynamic.p["gen"].sum() == pytest.approx(limit)
    assert n.c.generators.static.at["gen", "e_sum_min"] == limit


def test_rolling_horizon_e_sum_plan_matches_pre_solve():
    """Without states between snapshots, the windows reproduce the plan."""
    costs = E_SUM_PLAN_COSTS[::-1]
    n = get_e_sum_plan_network(0.5, costs, e_sum_min=1.5)
    expected = get_e_sum_plan_network(0.5, costs, e_sum_min=1.5)

    n.optimize.optimize_with_rolling_horizon(horizon=3, overlap=1, volume_limits="plan")
    expected.optimize()

    p = n.c.generators.dynamic.p
    pd.testing.assert_frame_equal(p, expected.c.generators.dynamic.p, atol=1e-6)


def test_rolling_horizon_e_sum_plan_max():
    """A minimum part load pushes energy into later windows against a maximum."""
    kwargs = {"p_min_pu": 0.4, "e_sum_max": 3.0}
    costs = [-c for c in E_SUM_PLAN_COSTS[::-1]]
    n = get_e_sum_plan_network(1.0, costs, **kwargs)
    n.add("Generator", "sink", bus="bus", p_nom=10, sign=-1, marginal_cost=0.5)

    n.optimize.optimize_with_rolling_horizon(horizon=2, volume_limits="plan")

    p = n.c.generators.dynamic.p["gen"]
    assert p.sum() <= 3.0 + 1e-6
    assert (p >= 0.4 - 1e-6).all()


def test_rolling_horizon_e_sum_plan_unbounded_capacity():
    """The plan replaces the bound, which is infinite for this capacity."""
    n = get_e_sum_plan_network(0.5, E_SUM_PLAN_COSTS, e_sum_min=1.5)
    n.c.generators.static.loc["gen", ["p_nom_extendable", "capital_cost"]] = [True, 1]

    with pytest.raises(ValueError, match="unbounded power"):
        n.optimize.optimize_with_rolling_horizon(horizon=3)

    n.optimize.optimize_with_rolling_horizon(horizon=3, volume_limits="plan")
    assert n.c.generators.dynamic.p["gen"].sum() == pytest.approx(1.5)


def test_rolling_horizon_volume_limits_invalid():
    n = get_e_sum_plan_network(0.5, E_SUM_PLAN_COSTS)
    with pytest.raises(ValueError, match="volume_limits"):
        n.optimize.optimize_with_rolling_horizon(horizon=3, volume_limits="guess")


def test_rolling_horizon_e_sum_plan_infeasible():
    n = get_e_sum_plan_network(0.5, E_SUM_PLAN_COSTS, e_sum_min=10.0)
    with pytest.raises(RuntimeError, match="pre-solve"):
        n.optimize.optimize_with_rolling_horizon(horizon=3, volume_limits="plan")
    assert n.c.generators.static.at["gen", "e_sum_min"] == 10.0


@pytest.mark.parametrize("consistency_check", [True, False])
@pytest.mark.parametrize(
    "optimize",
    [
        lambda n, **kw: n.optimize(**kw),
        lambda n, **kw: n.optimize.optimize_with_rolling_horizon(horizon=2, **kw),
    ],
    ids=["optimize", "rolling_horizon"],
)
def test_strict_consistency_check_before_solving(optimize, consistency_check):
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", "bus")
    n.add("Generator", "gen", bus="bus", p_nom=100, marginal_cost=1)
    n.add("Load", "load", bus="unknown", p_set=50)

    if consistency_check:
        with pytest.raises(pypsa.consistency.ConsistencyError):
            optimize(n, consistency_check=consistency_check)
    else:
        optimize(n, consistency_check=consistency_check)

    assert n.c.generators.dynamic.p.empty == consistency_check


def test_rolling_horizon_v_ang_covers_all_snapshots():
    n = pypsa.Network(snapshots=pd.date_range("2030-01-01", periods=6, freq="h"))
    n.add("Bus", "bus")
    n.add("Generator", "gen", bus="bus", p_nom=100, marginal_cost=1)
    n.add("Load", "load", bus="bus", p_set=50)

    n.optimize.optimize_with_rolling_horizon(horizon=2, overlap=0)

    assert n.c.buses.dynamic.v_ang.index.equals(n.snapshots)


@pytest.mark.parametrize(
    ("kwargs", "writes_file"),
    [
        ({}, False),
        ({"io_api": "lp"}, True),
        ({"problem_fn": "problem.lp"}, True),
    ],
)
def test_rolling_horizon_writes_problem_file(tmp_path, kwargs, writes_file):
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", "bus")
    n.add("Generator", "gen", bus="bus", p_nom=100, marginal_cost=1)
    n.add("Load", "load", bus="bus", p_set=50)
    if "problem_fn" in kwargs:
        kwargs = {"problem_fn": tmp_path / kwargs["problem_fn"]}

    n.optimize.optimize_with_rolling_horizon(
        horizon=2,
        keep_files=True,
        model_kwargs={"solver_dir": tmp_path},
        **kwargs,
    )

    assert any(fn.stat().st_size for fn in tmp_path.glob("*.lp")) == writes_file


@pytest.mark.parametrize(
    ("component", "initial", "level", "kwargs"),
    [
        ("Store", "e_initial", "e", {"e_nom": 1000}),
        (
            "StorageUnit",
            "state_of_charge_initial",
            "state_of_charge",
            {"p_nom": 1, "max_hours": 1000},
        ),
    ],
)
def test_rolling_horizon_storage_carry_over_stochastic(
    component, initial, level, kwargs
):
    n = get_network(committable=False)
    n.set_scenarios({"a": 0.5, "b": 0.5})
    for name, value in [("s1", 10.0), ("s2", 100.0)]:
        n.add("Bus", name)
        n.add(component, name, bus=name, **kwargs, **{initial: value})

    n.optimize.optimize_with_rolling_horizon(horizon=4)

    result = n.c[component].dynamic[level]
    assert (result.xs("s1", axis=1, level="name") == 10.0).all().all()
    assert (result.xs("s2", axis=1, level="name") == 100.0).all().all()


@pytest.mark.parametrize("committable", [False, True])
def test_ramp_limit_window_multi_period(committable):
    n = pypsa.Network()
    n.set_snapshots(pd.MultiIndex.from_product([[2030, 2040], range(4)]))
    n.set_investment_periods([2030, 2040])
    n.add("Bus", "bus")
    n.add(
        "Generator",
        "gen",
        bus="bus",
        p_nom=100,
        marginal_cost=1,
        ramp_limit_up=0.25,
        committable=committable,
    )
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=[50, 50, 100, 100] * 2)

    n.optimize(n.snapshots[:2])
    n.optimize(n.snapshots[2:4])

    p = n.c.generators.dynamic.p.loc[2030]
    assert np.allclose(p["gen"], [50, 50, 75, 100])
    assert np.allclose(p["backup"], [0, 0, 25, 0])


@pytest.mark.parametrize(
    ("component", "level", "kwargs"),
    [
        ("Store", "e", {"e_nom": 1000}),
        ("StorageUnit", "state_of_charge", {"p_nom": 100, "max_hours": 10}),
    ],
)
def test_rolling_horizon_storage_standing_loss(component, level, kwargs):
    def build():
        n = pypsa.Network(snapshots=range(4))
        n.add("Bus", "bus")
        n.add("Generator", "gen", bus="bus", p_nom=100, marginal_cost=[1, 9, 9, 9])
        n.add("Load", "load", bus="bus", p_set=[0, 0, 0, 10])
        loss = pd.Series([0.1, 0.2, 0.3, 0.05], n.snapshots)
        n.add(component, "storage", bus="bus", standing_loss=loss, **kwargs)
        return n

    full, rolling = build(), build()
    full.optimize()
    rolling.optimize.optimize_with_rolling_horizon(horizon=4, overlap=2)

    pd.testing.assert_frame_equal(
        rolling.c[component].dynamic[level], full.c[component].dynamic[level]
    )


@pytest.mark.parametrize(
    ("ramp_up_cost", "expected"),
    [(100, [10, 10, 10, 10]), (10, [10, 10, 50, 50])],
    ids=["seam-too-costly", "seam-worth-it"],
)
def test_rolling_horizon_ramp_cost_at_seam(ramp_up_cost, expected):
    """The first snapshot of a window pays for the change from the last one."""
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[10, 10, 50, 50])
    n.add(
        "Generator",
        "cheap",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        ramp_up_cost=ramp_up_cost,
    )
    n.add("Generator", "expensive", bus="bus", p_nom=100, marginal_cost=50)

    n.optimize.optimize_with_rolling_horizon(horizon=2)

    dyn = n.c.generators.dynamic
    np.testing.assert_allclose(dyn.p["cheap"], expected)
    np.testing.assert_allclose(dyn.ramp_up.loc[2, "cheap"], expected[2] - 10)
