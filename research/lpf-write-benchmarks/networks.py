# SPDX-License-Identifier: MIT
"""Independent inputs for reproducing the bus assignment in PyPSA/PyPSA#2330."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import pypsa

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def times(kind: str, count: int) -> pd.Index:
    """Create snapshots with exactly the requested number of time steps."""
    if kind == "period":
        if count % 2:
            msg = "Two equal investment periods need an even number of snapshots"
            raise ValueError(msg)
        return pd.MultiIndex.from_product(
            [[2030, 2040], pd.date_range("2025-03-01", periods=count // 2, freq="h")]
        )
    if kind == "labels":
        return pd.Index([f"sample-{i ^ 3}" for i in range(count)])
    if kind == "hour":
        return pd.date_range("2025-03-01", periods=count, freq="h")
    if kind == "integer":
        return pd.Index(10 + 7 * np.arange(count))
    raise ValueError(kind)


def radial(kind: str = "hour", carrier: str = "AC") -> pypsa.Network:
    """Three buses, deliberately stored in reverse electrical order."""
    n = pypsa.Network()
    n.set_snapshots(times(kind, 6))
    n.add("Bus", ["leaf", "middle", "feed"], carrier=carrier)
    n.add(
        "Line",
        ["second", "first"],
        bus0=["middle", "feed"],
        bus1=["leaf", "middle"],
        r=[1 / 256, 1 / 512],
        x=[1 / 256, 1 / 512],
        carrier=carrier,
    )
    n.add("Generator", "ref", bus="feed", control="Slack")
    n.add("Generator", "local", bus="middle", control="PV", p_set=[1, 2, 3, 4, 5, 6])
    n.add("Load", "far", bus="leaf", p_set=[3, 5, 11, 13, 19, 23])
    n.add("Load", "near", bus="middle", p_set=[9, 7, 5, 3, 1, 2])
    n.add("Load", "disabled", bus="middle", active=False, p_set=6000)
    return n


def check_radial(n: pypsa.Network, positions: Iterable[int]) -> None:
    """Check the radial solution independently of either implementation."""
    ref = np.zeros(6)
    last = np.zeros(6)
    mid = np.zeros(6)
    pos = list(positions)
    last[pos] = np.array([3, 5, 11, 13, 19, 23])[pos]
    mid[pos] = np.array([8, 5, 2, -1, -4, -4])[pos]
    ref[:] = last + mid
    buses = n.c.buses.dynamic
    lines = n.c.lines.dynamic
    for key, expected in {"feed": ref, "middle": -mid, "leaf": -last}.items():
        np.testing.assert_allclose(buses.p[key], expected, rtol=1e-12, atol=1e-12)
    for key, expected in {"first": ref, "second": last}.items():
        np.testing.assert_allclose(lines.p0[key], expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lines.p1[key], -expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        n.c.generators.dynamic.p["ref"], ref, rtol=1e-12, atol=1e-12
    )
    dc = n.c.buses.static.at["feed", "carrier"] == "DC"
    for key, shift in {
        "feed": np.zeros(6),
        "middle": -ref / 512,
        "leaf": -ref / 512 - last / 256,
    }.items():
        angle = 0 if dc else shift[pos]
        magnitude = 1 + shift[pos] if dc else 1
        np.testing.assert_allclose(
            buses.v_ang[key].iloc[pos], angle, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            buses.v_mag_pu[key].iloc[pos], magnitude, rtol=1e-12, atol=1e-12
        )


def bare(kind: str, connected: bool) -> pypsa.Network:
    """No one-port components and no controllable branch."""
    n = pypsa.Network()
    n.set_snapshots(times(kind, 6))
    n.add("Bus", ["remote", "reference"])
    if connected:
        n.add("Line", "wire", bus0="reference", bus1="remote", x=0.2)
    return n


def islands(kind: str, component: str = "Link") -> pypsa.Network:
    """Interleaved AC, DC and single-bus grids coupled by multiple ports."""
    n = pypsa.Network()
    n.set_snapshots(times(kind, 6))
    n.add(
        "Bus",
        ["z", "p", "v", "c", "a", "q"],
        carrier=["AC", "DC", "AC", "AC", "AC", "DC"],
    )
    n.add("Line", "west", bus0="a", bus1="z", x=0.2)
    n.add("Line", "off", bus0="a", bus1="z", x=0.5, active=False)
    n.add("Line", "east", bus0="q", bus1="p", carrier="DC", r=0.005)
    n.add("Transformer", "step", bus0="z", bus1="v", s_nom=10, x=0.07, phase_shift=10.0)
    n.add(
        "Generator", ["a-ref", "q-ref", "c-ref"], bus=["a", "q", "c"], control="Slack"
    )
    n.add("Load", "small", bus="v", p_set=[1, 4, np.nan, 7, 5, 6])
    n.add("Load", "big", bus="p", p_set=[2, 3, 5, 7, 11, 13])
    n.add("StorageUnit", "battery", bus="z", p_set=[-3, -2, -1, 1, 2, 3])
    n.add("Store", "buffer", bus="p", p_set=[2, -1, 1, 0, 3, 2])
    n.add("ShuntImpedance", "shunt", bus="z", g=0.02)
    schedule = [1, 2, 3, 4, 5, 6]
    if component == "Link":
        n.add(
            "Link",
            "exchange",
            bus0="v",
            bus1="p",
            bus2="c",
            p_set=schedule,
            efficiency=0.7,
            efficiency2=0.2,
        )
    elif component == "Process":
        n.add(
            "Process",
            "exchange",
            bus0="v",
            bus1="p",
            bus2="c",
            p_set=schedule,
            rate0=-1.0,
            rate1=0.7,
            rate2=0.2,
        )
    else:
        raise ValueError(component)
    return n


def ring(
    size: int, steps: int, seed: int = 0, density: str = "one", kind: str = "hour"
) -> pypsa.Network:
    """Ring with chords following the size convention from the public issue."""
    if size < 50:
        msg = "use at least 50 buses"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    n = pypsa.Network()
    n.set_snapshots(times(kind, steps))
    bus = [f"b{i}" for i in range(size)]
    n.add("Bus", bus)
    starts = bus + bus[::50]
    ends = bus[1:] + bus[:1] + [bus[(i + 25) % size] for i in range(0, size, 50)]
    n.add(
        "Line",
        [f"l{i}" for i in range(len(starts))],
        bus0=starts,
        bus1=ends,
        x=rng.uniform(0.05, 0.5, len(starts)),
    )
    if density == "one":
        n.add("Generator", "slack", bus=bus[0], control="Slack")
    elif density == "all":
        n.add(
            "Generator",
            [f"g{i}" for i in range(size)],
            bus=bus,
            control=["Slack"] + ["PQ"] * (size - 1),
        )
    elif density == "middle":
        n.add("Generator", "slack", bus=bus[size // 2], control="Slack")
    elif density != "none":
        raise ValueError(density)
    n.add("Load", [f"ld{i}" for i in range(size)], bus=bus)
    n.c.loads.dynamic.p_set = pd.DataFrame(
        rng.normal(0, 1, size=(steps, size)),
        index=n.snapshots,
        columns=n.c.loads.static.index,
    )
    return n


def tree(seed: int) -> tuple[pypsa.Network, pd.Index, Callable[[], None]]:
    """Seeded trees with random storage order and bus types. Return an oracle."""
    rng = np.random.default_rng(seed)
    n = pypsa.Network()
    kind = ("period", "labels", "integer", "hour")[seed % 4]
    n.set_snapshots(times(kind, 8))
    size = int(rng.integers(4, 45))
    buses = np.array([f"town-{(37 * i) % 47}" for i in range(size)])
    parent = np.array([rng.integers(i) for i in range(1, size)])
    x = rng.integers(1, 10, size - 1) / 512
    n.add("Bus", rng.permutation(buses).tolist())
    n.add(
        "Line",
        [f"wire{i}" for i in range(1, size)],
        bus0=buses[parent],
        bus1=buses[1:],
        x=x,
    )
    n.add("Generator", "feed", bus=buses[0], control="Slack")
    n.add("Generator", "pv", bus=buses[size // 2], control="PV", p_set=0.125)
    at = rng.integers(size, size=2 * size + 1)
    watts = rng.integers(-100, 1000, size=(8, len(at))) / 128
    n.add("Load", [f"demand{i}" for i in range(len(at))], bus=buses[at])
    n.c.loads.dynamic.p_set = pd.DataFrame(
        watts, index=n.snapshots, columns=n.c.loads.static.index
    )
    selected = rng.permutation(8)[: 1 + seed % 8]
    demand = np.zeros((8, size))
    for j, bus in enumerate(at):
        demand[selected, bus] += watts[selected, j]
    demand[selected, size // 2] -= 0.125
    dispatch = demand.sum(axis=1)
    demand[:, 0] -= dispatch
    flow = demand.copy()
    for i in range(size - 1, 0, -1):
        flow[:, parent[i - 1]] += flow[:, i]
    angle = np.zeros_like(flow)
    for i in range(1, size):
        angle[:, i] = angle[:, parent[i - 1]] - x[i - 1] * flow[:, i]

    def oracle() -> None:
        for actual, want in (
            (n.c.buses.dynamic.p[buses], -demand),
            (n.c.buses.dynamic.v_ang[buses], angle),
            (n.c.generators.dynamic.p["feed"], dispatch),
            (n.c.lines.dynamic.p0, flow[:, 1:]),
            (n.c.lines.dynamic.p1, -flow[:, 1:]),
        ):
            np.testing.assert_allclose(actual, want, rtol=2e-11, atol=2e-11)

    return n, n.snapshots[selected], oracle
