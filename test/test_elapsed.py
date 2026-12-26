# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import itertools

import numpy as np
import pandas as pd
import pytest

import pypsa
from pypsa.elapsed import Elapsed


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _clock(hours, segment=None):
    hours = np.asarray(hours, dtype=float)
    return Elapsed.over(
        hours, np.zeros(len(hours), int) if segment is None else segment
    )


def test_window_matches_a_plain_loop(rng):
    for _ in range(300):
        size = rng.integers(2, 14)
        hours = rng.choice([0, 0.25, 0.5, 1, 2, 3], size)
        segment = np.sort(rng.integers(0, 3, size))
        keep = np.flatnonzero(rng.random(size) < 0.8)
        duration = rng.choice([0.25, 1, 2.5, 4, 6])
        window = Elapsed.over(hours, segment).at(keep).window(duration)
        for i, t in enumerate(keep):
            reached = [
                s
                for s in keep[: i + 1]
                if segment[s] == segment[t] and hours[s:t].sum() < duration
            ]
            assert window[i] == max(len(reached), 1)


def test_until_and_fits_match_a_plain_loop(rng):
    for _ in range(300):
        size = rng.integers(2, 14)
        hours = rng.choice([0.25, 0.5, 1, 2, 3], size)
        segment = np.sort(rng.integers(0, 3, size))
        duration = rng.choice([0.25, 1, 2.5, 4, 6])
        clock = Elapsed.over(hours, segment)
        until, fits = clock.until(duration), clock.fits(duration)
        for i in range(size):
            left = hours[i:][segment[i:] == segment[i]]
            covered = np.cumsum(left) - left < duration
            assert until[i] == i + covered.sum() - 1
            assert fits[i] == (left.sum() >= duration)


@pytest.mark.parametrize(
    ("hours", "duration", "snapshots"),
    [
        (5 / 60, 1, 12),
        (0.0833, 1, 12),
        (0.0833, 24, 288),
        (0.3333, 24, 72),
        (0.333, 1, 3),
        (0.333, 8, 24),
        (0.083, 1, 12),
        (0.1, 0.3, 3),
        (2, 3, 2),
        (1, 1.05, 2),
        (0.25, 0, 1),
    ],
)
def test_window_counts_whole_snapshots(hours, duration, snapshots):
    window = _clock(np.full(8760, hours)).window(duration)
    assert (window[snapshots:] == snapshots).all()


def test_step_is_the_distance_between_centres():
    segment = np.array([0, 0, 0, 0, 1, 1])
    clock = _clock([1, 3, 1, 1, 2, 4], segment)
    np.testing.assert_allclose(clock.step, [1, 2, 2, 1, 2, 3])
    np.testing.assert_allclose(clock.at(np.array([0, 3])).step, [1, 5])


def _network(hours, periods=None):
    steps = len(hours) // len(periods or [0])
    n = pypsa.Network(snapshots=range(steps))
    if periods:
        n.investment_periods = periods
    n.snapshot_weightings["stores"] = np.asarray(hours, dtype=float)
    n.add("Bus", "bus")
    return n


def _shortest_schedule(cost, hours, segment, up, down, up_before, down_before):
    """Least cost over all schedules that keep the minimum times, by enumeration."""

    def held(since, before, duration):
        return [
            t
            for t in range(max(since, 0), len(hours))
            if segment[t] == segment[max(since, 0)]
            and before + hours[max(since, 0) : t].sum() < duration - 1e-6
        ]

    came_on = int(up_before > 0 and down_before <= 0)
    brought = held(0, up_before, up) if came_on else held(0, down_before, down)
    if not came_on and down_before <= 0:
        brought = []
    best = np.inf
    for schedule in itertools.product((0, 1), repeat=len(hours)):
        z = np.array(schedule)
        before = np.r_[came_on, z[:-1]]
        switches = np.flatnonzero(z != before)
        kept = all(
            (z[held(s, 0, up if z[s] else down)] == z[s]).all() for s in switches
        )
        if kept and (z[brought] == came_on).all():
            best = min(best, z @ cost)
    return best


@pytest.mark.parametrize("cyclic", [True, False])
def test_overlap_matches_a_quarter_hourly_axis(rng, cyclic):
    for _ in range(300):
        quarters = rng.integers(1, 7, rng.integers(1, 9))
        delay = rng.integers(0, 40)
        snapshot = np.repeat(np.arange(len(quarters)), quarters)
        expected = np.zeros((len(quarters), len(quarters)))
        for i, target in enumerate(snapshot):
            if cyclic or i >= delay:
                source = snapshot[(i - delay) % len(snapshot)]
                expected[target, source] += 1 / quarters[target]
        target, source, share = _clock(quarters / 4).overlap(delay / 4, cyclic=cyclic)
        found = np.zeros_like(expected)
        found[target, source] = share
        np.testing.assert_allclose(found, expected, atol=1e-8)


@pytest.mark.parametrize(
    ("hours", "delay", "snapshots"),
    [
        (5 / 60, 1, 12),
        (0.083, 1, 12),
        (0.0833, 24, 288),
        (0.3333, 24, 72),
        (0.1, 0.3, 3),
        (3, 6, 2),
    ],
)
def test_overlap_shifts_by_whole_snapshots(hours, delay, snapshots):
    clock = _clock(np.full(600, hours))
    target, source, share = clock.overlap(delay, cyclic=True)
    np.testing.assert_array_equal(
        source[target.argsort()],
        np.arange(600) - snapshots + 600 * (np.arange(600) < snapshots),
    )
    assert (share == 1).all()


@pytest.mark.parametrize("delay", [24, 100, 100 + 1 / 12])
@pytest.mark.parametrize("minutes", ["even", "uneven"])
def test_long_overlaps_keep_the_energy(rng, minutes, delay):
    hours = np.full(1000, 10) if minutes == "even" else rng.integers(5, 90, 1000)
    hours = hours / 60
    target, source, share = _clock(hours).overlap(delay, cyclic=True)
    np.testing.assert_allclose(np.bincount(target, share), 1)
    np.testing.assert_allclose(np.bincount(source, share * hours[target]), hours)


@pytest.mark.parametrize(
    ("hours", "expected"),
    [([1, 0, 1], [2, 0, 0]), ([1, 1, 0], [1, 0, 1]), ([0, 1, 1], [2, 2, 1])],
)
def test_overlap_with_an_empty_snapshot(hours, expected):
    target, source, share = _clock(hours).overlap(1, cyclic=True)
    assert source[target.argsort()].tolist() == expected
    assert (share == 1).all()


@pytest.mark.parametrize("seed", range(15))
def test_minimum_times_match_every_schedule(seed):
    rng = np.random.default_rng(seed)
    periods = [2020, 2030] if seed % 3 == 0 else None
    hours = rng.choice([0.5, 1, 2, 3], 8)
    up, down = rng.choice([1, 2.5, 4, 6], 2)
    up_before = rng.choice([0, 0.5, 3])
    down_before = 0 if up_before else rng.choice([0, 0.5, 2])
    cost = rng.normal(size=8).round(2)
    n = _network(hours, periods)
    n.add(
        "Generator",
        "unit",
        bus="bus",
        committable=True,
        stand_by_cost=cost,
        min_up_time=up,
        min_down_time=down,
        up_time_before=up_before,
        down_time_before=down_before,
    )
    n.optimize(multi_investment_periods=bool(periods))
    segment = np.repeat([0, 1], 4) if periods else np.zeros(8, int)
    best = _shortest_schedule(cost, hours, segment, up, down, up_before, down_before)
    assert n.objective == pytest.approx(best)


@pytest.mark.parametrize(
    ("hours", "snapshots", "min_up_time", "expected"),
    [
        ([2] * 6, slice(None), 3, [0, 1, 1, 0, 0, 0]),
        ([1, 1, 3, 1, 1, 1], slice(None), 3, [0, 1, 1, 0, 0, 0]),
        ([0.25] * 6, slice(None), 0.5, [0, 1, 1, 0, 0, 0]),
        ([1, 1, 0, 0, 1, 1], slice(None), 2, [0, 1, 1, 1, 1, 0]),
        ([1] * 6, slice(None, None, 2), 3, [0, 0, 1, 0, 1, 0]),
    ],
    ids=["even", "uneven", "sub_hourly", "zero", "left_out"],
)
def test_min_up_time_in_hours(hours, snapshots, min_up_time, expected):
    n = _network(hours)
    n.add(
        "Generator",
        "unit",
        bus="bus",
        p_nom=10,
        committable=True,
        stand_by_cost=[9, 1, 1, 1, 1, 1],
        min_up_time=min_up_time,
        up_time_before=0,
    )
    n.add("Generator", "backup", bus="bus", p_nom=10, marginal_cost=100)
    load = np.zeros(6)
    load[expected.index(1)] = 5
    n.add("Load", "load", bus="bus", p_set=load)
    n.optimize(n.snapshots[snapshots])
    status = n.c.generators.dynamic.status["unit"].iloc[snapshots]
    np.testing.assert_allclose(status, np.array(expected)[snapshots])


@pytest.mark.parametrize("seed", range(6))
def test_minimum_times_hold_across_rolling_windows(seed):
    rng = np.random.default_rng(seed)
    hours, duration = rng.choice([0.5, 1, 2, 3], 9), rng.choice([2.5, 4, 6])
    n = _network(hours)
    times = {"min_up_time": duration, "min_down_time": duration, "up_time_before": 0}
    unit = {"p_nom": 10, "committable": True, "stand_by_cost": 1}
    n.add("Generator", "unit", bus="bus", **unit, **times)
    n.add("Generator", "backup", bus="bus", p_nom=10, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=rng.choice([0.0, 0, 5], 9))
    n.optimize.optimize_with_rolling_horizon(horizon=3)
    status = n.c.generators.dynamic.status["unit"].round().to_numpy()
    for s in np.flatnonzero(status != np.r_[0, status[:-1]]):
        held = [t for t in range(s, 9) if hours[s:t].sum() < duration]
        assert (status[held] == status[s]).all()


RAMPS = {
    "fixed": {},
    "committable": {"committable": True},
    "relaxed": {"committable": True, "committable_linearized": True},
    "extendable": {"p_nom_extendable": True, "p_nom_max": 100, "p_nom_min": 100},
    "committable_extendable": {
        "committable": True,
        "start_up_cost": 1e5,
        "p_nom_extendable": True,
        "p_nom_max": 100,
        "p_nom_min": 100,
    },
}


@pytest.mark.parametrize("kind", RAMPS)
@pytest.mark.parametrize(
    ("hours", "periods", "expected"),
    [
        ([2] * 4, None, [20, 40, 60, 80]),
        ([0.25] * 4, None, [2.5, 5, 7.5, 10]),
        ([1, 3, 1, 1], None, [10, 30, 50, 60]),
        ([2, 2, 1, 1], [2020, 2030], [20, 40, 100, 100]),
    ],
    ids=["two_hours", "quarter_hours", "uneven", "periods"],
)
def test_ramp_limit_per_hour(kind, hours, periods, expected):
    n = _network(hours, periods)
    n.add(
        "Generator",
        "unit",
        bus="bus",
        p_nom=100,
        marginal_cost=1,
        ramp_limit_up=0.1,
        p_init=0,
        **RAMPS[kind],
    )
    n.add("Generator", "backup", bus="bus", p_nom=1000, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=100)
    n.optimize(multi_investment_periods=bool(periods), committable_big_m=1e3)
    p = n.c.generators.dynamic.p["unit"]
    np.testing.assert_allclose(p, expected, atol=1e-4)


def test_ramp_into_a_later_window_uses_the_hours_between():
    n = pypsa.Network(snapshots=range(4))
    n.snapshot_weightings["stores"] = [1, 1, 3, 1]
    n.add("Bus", "bus")
    n.add("Generator", "unit", bus="bus", p_nom=100, ramp_limit_up=0.1, p_init=0)
    n.add("Generator", "backup", bus="bus", p_nom=100, marginal_cost=1)
    n.add("Load", "load", bus="bus", p_set=100)
    for window in (n.snapshots[:2], n.snapshots[2:]):
        n.optimize(window)
    np.testing.assert_allclose(n.c.generators.dynamic.p["unit"], [10, 20, 40, 60])


@pytest.mark.parametrize(
    "attrs", [{"ramp_limit_up": 0.1}, {"committable": True, "min_up_time": 2}]
)
def test_unordered_snapshots_raise(attrs):
    n = pypsa.Network(snapshots=range(5))
    n.add("Bus", "bus")
    n.add("Generator", "unit", bus="bus", p_nom=100, marginal_cost=1, **attrs)
    with pytest.raises(ValueError, match="in the order"):
        n.optimize.create_model(n.snapshots[[3, 1, 4]])


@pytest.mark.parametrize("hours", [0.25, 2])
def test_start_up_and_shut_down_limits_are_levels(hours):
    n = _network([hours] * 4)
    n.add(
        "Generator",
        "unit",
        bus="bus",
        p_nom=100,
        p_min_pu=0.2,
        committable=True,
        up_time_before=0,
        ramp_limit_start_up=0.4,
        ramp_limit_shut_down=0.3,
    )
    n.add("Generator", "backup", bus="bus", p_nom=1000, marginal_cost=100)
    n.add("Load", "load", bus="bus", p_set=[0, 100, 100, 0])
    n.optimize()
    np.testing.assert_allclose(n.c.generators.dynamic.p["unit"], [0, 40, 30, 0])


@pytest.mark.parametrize(
    ("attrs", "scale", "freq", "warns"),
    [
        ({"ramp_limit_up": 0.5}, 8760 / 168, "h", True),
        ({"ramp_limit_down": 0.5}, 1, "3h", True),
        ({"ramp_limit_up": [0.5] * 6}, 1, "3h", True),
        ({"committable": True, "min_up_time": 2}, 2, "h", True),
        ({"min_up_time": 2}, 2, "h", False),
        ({"ramp_limit_up": 0.5}, 3, "3h", False),
        ({"ramp_limit_up": 0.5}, 0.0833, "5min", False),
        ({"ramp_limit_up": 0.5}, 730, "MS", False),
        ({}, 2, "h", False),
    ],
)
def test_warning_where_hours_and_timestamps_disagree(attrs, scale, freq, warns, caplog):
    n = pypsa.Network(snapshots=pd.date_range("2025", periods=6, freq=freq))
    n.snapshot_weightings.loc[:, "stores"] = scale
    n.add("Bus", "bus")
    n.add("Generator", "unit", bus="bus", **attrs)
    n.consistency_check()
    assert ("count in hours" in caplog.text) == warns


@pytest.mark.parametrize(
    "attrs", [{"delay": 1}, {"maintainable": True, "maintenance_duration": 1}]
)
def test_warning_where_hours_of_a_link_and_timestamps_disagree(attrs, caplog):
    n = pypsa.Network(snapshots=pd.date_range("2025", periods=6, freq="3h"))
    n.add("Bus", ["a", "b"])
    n.add("Link", "link", bus0="a", bus1="b", **attrs)
    n.consistency_check()
    assert "count in hours" in caplog.text


def test_no_warning_after_dropping_a_leap_day(caplog):
    index = pd.date_range("2024-02-27", "2024-03-03", freq="h", inclusive="left")
    n = pypsa.Network(snapshots=index)
    n.add("Bus", "bus")
    n.add("Generator", "unit", bus="bus", ramp_limit_up=0.5)
    n.cluster.temporal.resample("3h", drop_leap_day=True).consistency_check()
    assert "count in hours" not in caplog.text
