# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import itertools
from pathlib import Path
from typing import Any

import mathspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import xarray as xr
import yaml
from _cases import multiport_process as multiport_process_case
from _cases import piecewise_costs as piecewise_costs_case
from datarecord import WorkingRecord, Workspace
from linopy.spec import SpecDataError
from mathspec.errors import LanguageError

import pypsa
from pypsa._resolve import resolve
from pypsa.optimization.flat import (
    SPEC,
    build_model,
    contract,
    flat,
    open_network,
    set_results,
    sources,
)
from pypsa.optimization.flat.record import curve_values


def three_bus() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2020-01-01", periods=6, freq="2h"))
    n.snapshot_weightings.loc[:, :] = 2.0
    n.add("Bus", ["a", "b", "c"])
    n.add("Generator", "coal", bus="a", p_nom=30, marginal_cost=10)
    n.add(
        "Generator",
        "wind",
        bus="b",
        p_nom_extendable=True,
        capital_cost=60,
        marginal_cost=0.1,
        p_max_pu=[0.9, 0.1, 0.8, 0.2, 0.6, 0.0],
    )
    n.add("Generator", "peaker", bus="c", p_nom=20, p_min_pu=0.25, marginal_cost=50)
    n.add("Load", "demand", bus="c", p_set=[50, 60, 70, 40, 55, 65])
    n.add("Link", "ac", bus0="a", bus1="c", p_nom=25, efficiency=0.9, marginal_cost=0.2)
    n.add(
        "Link",
        "dc",
        bus0="b",
        bus1="c",
        p_nom_extendable=True,
        capital_cost=5,
        efficiency=0.95,
        marginal_cost=[0.3, 0.5, 0.2, 0.6, 0.4, 0.1],
    )
    n.add(
        "Store",
        "battery",
        bus="c",
        e_nom_extendable=True,
        capital_cost=2,
        e_cyclic=True,
        max_hours=4,
    )
    n.add("Store", "tank", bus="b", e_nom=30, e_initial=10)
    return n


def model_energy() -> pypsa.Network:
    n = pypsa.examples.model_energy()
    n.remove("StorageUnit", n.c.storage_units.static.index)
    n.c.generators.static.loc[["wind", "solar"], "marginal_cost"] = [0.01, 0.02]
    n.c.links.static.loc[["electrolysis", "turbine"], "marginal_cost"] = [0.001, 0.002]
    return n


def capacity_set() -> pypsa.Network:
    n = three_bus()
    n.c.generators.static.loc["wind", "p_nom_set"] = 90
    n.c.stores.static.loc["battery", "e_nom_set"] = 40
    return n


def idle_load() -> pypsa.Network:
    n = three_bus()
    n.add("Load", "idle", bus="c")
    return n


def infinite_rating() -> pypsa.Network:
    n = three_bus()
    n.add("Generator", "unbounded", bus="c", p_nom=np.inf, marginal_cost=200)
    n.add(
        "Generator",
        "unbounded_off",
        bus="c",
        p_nom=np.inf,
        p_max_pu=[1, 0, 1, 0, 1, 0],
        marginal_cost=40,
    )
    return n


def modular_sized() -> pypsa.Network:
    n = three_bus()
    n.c.generators.static.loc["wind", ["p_nom_mod", "p_nom_max"]] = [20.0, 100.0]
    n.c.generators.dynamic.p_min_pu["peaker"] = [0.0, 0.3, 0.5, 0.0, 0.2, 0.4]
    n.c.links.static.loc["dc", "p_nom_mod"] = 15.0
    stores = n.c.stores.static
    stores.loc["battery", ["e_nom_mod", "e_nom_min", "e_nom_max"]] = [25.0, 20.0, 100.0]
    stores.loc["tank", "e_min_pu"] = 0.2
    n.c.stores.dynamic.e_max_pu["battery"] = [1.0, 0.8, 0.6, 1.0, 0.9, 1.0]
    n.add(
        "Line",
        "bc",
        bus0="b",
        bus1="c",
        x=0.1,
        s_nom_extendable=True,
        s_nom_mod=10,
        capital_cost=3,
    )
    n.add(
        "StorageUnit",
        "pumped",
        bus="a",
        p_nom_extendable=True,
        p_nom_mod=5,
        max_hours=3,
        capital_cost=4,
        cyclic_state_of_charge=True,
    )
    return n


def modular_commitment() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2020-01-01", periods=8, freq="h"))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[120, 250, 380, 300, 90, 60, 280, 350])
    n.add(
        "Generator",
        "blocks",
        bus="bus",
        committable=True,
        p_nom=300,
        p_nom_mod=100,
        p_min_pu=0.4,
        marginal_cost=20,
        start_up_cost=500,
        shut_down_cost=100,
        min_up_time=3,
        up_time_before=1,
        ramp_limit_up=0.6,
        ramp_limit_start_up=0.5,
    )
    n.add(
        "Generator",
        "units",
        bus="bus",
        committable=True,
        p_nom_extendable=True,
        p_nom_mod=50,
        p_nom_max=200,
        capital_cost=300,
        p_min_pu=0.3,
        marginal_cost=10,
        start_up_cost=200,
        min_down_time=2,
        ramp_limit_up=0.8,
    )
    n.add("Generator", "backup", bus="bus", p_nom=500, marginal_cost=1000)
    return n


def meshed() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.remove("GlobalConstraint", n.c.global_constraints.static.index)
    return n


def meshed_fixed() -> pypsa.Network:
    n = meshed()
    lines = n.c.lines.static
    lines[["s_nom_extendable", "s_nom", "s_max_pu"]] = [False, 1500.0, 0.7]
    return n


def meshed_sized() -> pypsa.Network:
    n = meshed()
    n.c.lines.static.loc["0", "s_nom_set"] = 700.0
    n.c.lines.static.loc["1", ["s_nom_min", "s_nom_max"]] = [300.0, 400.0]
    n.c.lines.static.loc["3", "s_nom_min"] = 900.0
    return n


def phase_shifted() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2020-01-01", periods=2, freq="h"))
    n.add("Bus", ["b0", "b1", "b2"], v_nom=[380.0, 380.0, 220.0])
    n.add("Line", "l01", bus0="b0", bus1="b1", x=0.5, s_nom=2000)
    n.add("Transformer", "t12", bus0="b1", bus1="b2", x=0.1, s_nom=600, tap_ratio=1.1)
    n.add(
        "Transformer",
        "t02",
        bus0="b0",
        bus1="b2",
        x=0.2,
        s_nom=1500,
        s_nom_extendable=True,
        s_nom_max=700,
        capital_cost=1,
        phase_shift=0.15,
    )
    n.add("Generator", "g0", bus="b0", p_nom=1000, marginal_cost=5)
    n.add("Generator", "g2", bus="b2", p_nom=1000, marginal_cost=10)
    n.add("Load", "load", bus="b2", p_set=[800, 950])
    return n


def storage_units() -> pypsa.Network:
    n = three_bus()
    n.add(
        "StorageUnit",
        "hydro",
        bus="a",
        p_nom=20,
        capital_cost=10,
        marginal_cost=0.5,
        max_hours=6,
        p_min_pu=0,
        efficiency_dispatch=0.9,
        standing_loss=0.01,
        state_of_charge_initial=30,
        inflow=[80, 0, 60, 0, 70, 5],
        spill_cost=0.3,
        marginal_cost_storage=0.01,
        state_of_charge_set=[np.nan, np.nan, 60, np.nan, np.nan, np.nan],
    )
    n.add(
        "StorageUnit",
        "pumped",
        bus="c",
        p_nom_extendable=True,
        p_nom_max=40,
        capital_cost=0.5,
        max_hours=3,
        p_min_pu=-0.8,
        efficiency_store=0.9,
        efficiency_dispatch=0.95,
        cyclic_state_of_charge=True,
        marginal_cost=0.05,
    )
    return n


def storage_scheduled() -> pypsa.Network:
    n = storage_units()
    n.c.storage_units.dynamic.p_dispatch_set = pd.DataFrame(
        {"pumped": [np.nan, 12.0, np.nan, np.nan, np.nan, np.nan]},
        index=n.snapshots,
    )
    n.c.storage_units.dynamic.p_store_set = pd.DataFrame(
        {"pumped": [np.nan, np.nan, np.nan, 5.0, np.nan, np.nan]},
        index=n.snapshots,
    )
    return n


def storage_hvdc() -> pypsa.Network:
    n = pypsa.examples.storage_hvdc()
    n.remove("GlobalConstraint", n.c.global_constraints.static.index)
    return n


def energy_limited() -> pypsa.Network:
    n = storage_units()
    emissions = [0.3, 0.2, 0.1, 0.5]
    n.add("Carrier", ["coal", "gas", "reservoir", "fuel"], co2_emissions=emissions)
    n.c.carriers.static["ch4_emissions"] = [0.02, 0.05, 0.0, 0.3]
    n.c.generators.static.loc[["coal", "peaker"], "carrier"] = ["coal", "gas"]
    n.c.generators.static.loc["coal", "efficiency"] = 0.4
    n.c.generators.dynamic.efficiency = pd.DataFrame(
        {"peaker": [0.5, 0.45, 0.5, 0.4, 0.5, 0.55]}, index=n.snapshots
    )
    n.c.storage_units.static.loc["hydro", "carrier"] = "reservoir"
    n.c.stores.static.loc["tank", "carrier"] = "fuel"
    n.add("GlobalConstraint", "co2", sense="<=", constant=80.0)
    n.add(
        "GlobalConstraint",
        "ch4",
        carrier_attribute="ch4_emissions",
        sense="<=",
        constant=4.0,
    )
    limit = {"type": "operational_limit"}
    n.add(
        "GlobalConstraint",
        "coal_floor",
        **limit,
        carrier_attribute="coal",
        sense=">=",
        constant=50.0,
    )
    n.add(
        "GlobalConstraint",
        "hydro_use",
        **limit,
        carrier_attribute="reservoir",
        constant=250.0,
    )
    return n


def expansion_limited() -> pypsa.Network:
    n = meshed()
    n.c.lines.static["length"] = [100.0, 150.0, 80.0, 120.0, 90.0, 110.0, 130.0]
    n.c.links.static["length"] = 200.0
    limit = {"sense": "<=", "carrier_attribute": "AC, DC"}
    n.add(
        "GlobalConstraint",
        "volume",
        type="transmission_volume_expansion_limit",
        **limit,
        constant=6e5,
    )
    n.add(
        "GlobalConstraint",
        "cost",
        type="transmission_expansion_cost_limit",
        sense="<=",
        carrier_attribute="[DC]",
        constant=500.0,
    )
    capacity = {"type": "tech_capacity_expansion_limit"}
    n.add(
        "GlobalConstraint",
        "gas_here",
        **capacity,
        carrier_attribute="gas",
        bus="Manchester",
        sense="<=",
        constant=100.0,
    )
    n.add(
        "GlobalConstraint",
        "wind",
        **capacity,
        carrier_attribute="wind",
        sense=">=",
        constant=4000.0,
    )
    return n


def in_scenarios(n: pypsa.Network) -> pypsa.Network:
    n.set_scenarios({"low": 0.3, "high": 0.7})
    p_set = n.c.loads.dynamic.p_set
    p_set.loc[:, "low"] = (p_set.loc[:, "low"] * 0.9).to_numpy()
    return n


def stochastic_limited() -> pypsa.Network:
    n = in_scenarios(energy_limited())
    generators = n.c.generators.static
    generators.loc[("high", "wind"), ["p_nom_max", "capital_cost"]] = [200.0, 90.0]
    generators.loc[("low", "wind"), "p_nom_min"] = 150.0
    generators.loc[("high", "coal"), "marginal_cost"] = 20.0
    n.c.global_constraints.static.loc[("high", "co2"), "constant"] = 90.0
    n.c.storage_units.static.loc[("high", "hydro"), "state_of_charge_initial"] = 25.0
    return n


def stochastic_committed() -> pypsa.Network:
    return in_scenarios(commitment_ramped_extendable())


def stochastic_maintained() -> pypsa.Network:
    n = in_scenarios(maintenance_mixed())
    n.c.generators.static.loc[("low", "base"), "maintainable"] = False
    return n


def dated(n: pypsa.Network) -> pypsa.Network:
    index = pd.date_range("2020-01-01", periods=len(n.snapshots), freq="h")
    series = {
        (c.name, attribute): frame.set_axis(index)
        for c in n.components
        for attribute, frame in c.dynamic.items()
        if not frame.empty
    }
    n.set_snapshots(index)
    for (component, attribute), frame in series.items():
        n.components[component].dynamic[attribute] = frame
    return n


def multiport_process() -> pypsa.Network:
    return dated(multiport_process_case())


def multiport() -> pypsa.Network:
    n = three_bus()
    n.add("Bus", ["heat", "gas"])
    n.add("Load", "heating", bus="heat", p_set=[5, 8, 6, 9, 4, 7])
    n.add("Generator", "well", bus="gas", p_nom=20, marginal_cost=3)
    n.add("Generator", "boiler", bus="heat", p_nom=10, marginal_cost=40)
    n.add("Generator", "vent", bus="heat", p_nom=100, sign=-1, marginal_cost=0.01)
    n.add(
        "Link",
        "chp",
        bus0="gas",
        bus1="c",
        bus2="heat",
        bus3="b",
        efficiency=0.4,
        efficiency2=[0.3, 0.5, 0.4, 0.2, 0.5, 0.3],
        efficiency3=-0.05,
        p_nom_extendable=True,
        capital_cost=3,
        marginal_cost=1,
    )
    n.add(
        "Process",
        "electrolyser",
        bus0="b",
        bus1="gas",
        bus2="heat",
        rate1=0.8,
        rate2=[0.1, 0.2, 0.1, 0.3, 0.2, 0.1],
        p_nom=15,
        marginal_cost=0.5,
    )
    return n


def delayed() -> pypsa.Network:
    n = multiport()
    n.snapshot_weightings.loc[:, :] = np.array([[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]]).T
    n.c.links.static.loc["ac", "delay"] = 3
    n.c.links.static.loc["chp", ["delay2", "cyclic_delay2", "delay3"]] = [4, False, 14]
    process = n.c.processes.static
    process.loc["electrolyser", ["delay0", "delay1", "cyclic_delay1"]] = [2, 6, False]
    return n


def committable(n: pypsa.Network, *names: str) -> pypsa.Network:
    n.c.generators.static.loc[list(names), "committable"] = True
    return n


def commitment() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2020-01-01", periods=8, freq="h"))
    n.snapshot_weightings.loc[:, :] = np.array([[1.0, 2, 1, 3, 1, 2, 1, 1]]).T
    n.add("Bus", ["el", "gas", "heat"])
    n.add("Load", "demand", bus="el", p_set=[400, 620, 150, 90, 500, 760, 310, 45])
    n.add("Load", "heating", bus="heat", p_set=[30, 10, 50, 0, 40, 20, 60, 10])
    n.add("Generator", "well", bus="gas", p_nom=3000, marginal_cost=8)
    n.add("Generator", "slack", bus="el", p_nom=2000, marginal_cost=300)
    n.add("Generator", "dump", bus="el", p_nom=2000, sign=-1, marginal_cost=40)
    n.add("Generator", "boiler", bus="heat", p_nom=100, marginal_cost=90)
    n.add(
        "Generator",
        "coal",
        bus="el",
        committable=True,
        p_nom=400,
        p_min_pu=0.5,
        marginal_cost=20,
        min_up_time=4,
        up_time_before=2,
        min_down_time=2,
        start_up_cost=900,
        shut_down_cost=300,
        stand_by_cost=15,
    )
    n.add(
        "Generator",
        "lignite",
        bus="el",
        committable=True,
        p_nom=300,
        p_min_pu=0.4,
        marginal_cost=14,
        min_up_time=20,
        min_down_time=5,
        down_time_before=2,
        start_up_cost=[100, 100, 2000, 100, 100, 100, 100, 100],
        stand_by_cost=5,
    )
    n.add(
        "Link",
        "ccgt",
        bus0="gas",
        bus1="el",
        committable=True,
        p_nom=500,
        p_min_pu=0.3,
        efficiency=0.5,
        marginal_cost=3,
        min_up_time=2,
        up_time_before=0,
        min_down_time=3,
        start_up_cost=700,
        shut_down_cost=50,
    )
    n.add(
        "Process",
        "chp",
        bus0="gas",
        bus1="el",
        bus2="heat",
        rate0=-1,
        rate1=0.35,
        rate2=0.4,
        committable=True,
        p_nom=200,
        p_min_pu=0.6,
        marginal_cost=1,
        min_up_time=3,
        up_time_before=5,
        start_up_cost=400,
        shut_down_cost=400,
        stand_by_cost=2,
    )
    return n


def commitment_extendable() -> pypsa.Network:
    n = commitment()
    n.add(
        "Generator",
        "peaker",
        bus="el",
        committable=True,
        p_nom_extendable=True,
        p_nom_max=250,
        capital_cost=30,
        p_min_pu=0.2,
        marginal_cost=60,
        min_up_time=2,
        up_time_before=0,
        start_up_cost=150,
    )
    return n


def commitment_ramped() -> pypsa.Network:
    n = commitment()
    ramps = ["ramp_limit_up", "ramp_limit_down"]
    edges = ["ramp_limit_start_up", "ramp_limit_shut_down"]
    n.c.generators.static.loc["coal", [*ramps, *edges, "p_init"]] = [
        0.3,
        0.4,
        0.6,
        0.7,
        250,
    ]
    n.c.generators.static.loc["coal", "shut_down_cost"] = 900
    n.c.links.static.loc["ccgt", [*edges, "shut_down_cost"]] = [0.5, 0.45, 700]
    n.c.processes.static.loc["chp", ramps] = [0.25, 0.2]
    return n


def commitment_ramped_extendable() -> pypsa.Network:
    n = commitment_ramped()
    peaker = commitment_extendable().c.generators.static.loc[["peaker"]]
    n.add("Generator", "peaker", **peaker.iloc[0].to_dict())
    ramps = ["ramp_limit_up", "ramp_limit_down", "ramp_limit_start_up"]
    n.c.generators.static.loc["peaker", ramps] = [0.4, 0.6, 0.5]
    return n


def ramped() -> pypsa.Network:
    n = multiport()
    generators, links = n.c.generators.static, n.c.links.static
    generators.loc["coal", ["ramp_limit_down", "p_init"]] = [0.3, 20]
    n.c.generators.dynamic["ramp_limit_up"] = pd.DataFrame(
        {"coal": [0.2, 0.1, 0.3, 0.2, 0.1, 0.2]}, index=n.snapshots
    )
    generators.loc["wind", ["ramp_limit_up", "ramp_limit_down"]] = [0.5, 0.4]
    links.loc["ac", ["ramp_limit_down", "p_init"]] = [0.3, 10]
    links.loc["dc", "ramp_limit_up"] = 0.4
    links.loc["chp", "ramp_limit_shut_down"] = 0.5
    n.c.processes.static.loc[
        "electrolyser", ["ramp_limit_down", "ramp_limit_start_up"]
    ] = [0.2, 0.6]
    return n


def maintenance_mixed() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2020-01-01", periods=8, freq="h"))
    n.snapshot_weightings.loc[:, :] = np.array([[1.0, 2, 1, 1, 2, 1, 1, 1]]).T
    n.add("Bus", ["el", "gas"])
    n.add("Load", "demand", bus="el", p_set=[300, 420, 380, 250, 460, 400, 330, 280])
    n.add("Generator", "slack", bus="el", p_nom=1000, marginal_cost=500)
    n.add("Generator", "well", bus="gas", p_nom=500, marginal_cost=5)
    maintained = {"maintainable": True, "maintenance_duration": 2}
    n.add("Generator", "base", bus="el", p_nom=200, marginal_cost=10, **maintained)
    n.c.generators.static.loc["base", ["maintenance_duration", "maintenance_pu"]] = [
        3,
        0.5,
    ]
    n.add(
        "Generator",
        "coal",
        bus="el",
        committable=True,
        p_nom=150,
        p_min_pu=0.3,
        marginal_cost=15,
        start_up_cost=100,
        **maintained,
    )
    n.add(
        "Generator",
        "modules",
        bus="el",
        committable=True,
        p_nom=120,
        p_nom_mod=40,
        p_min_pu=0.5,
        marginal_cost=12,
        maintenance_pu=0.5,
        **maintained,
    )
    n.add(
        "Generator",
        "blocks",
        bus="el",
        committable=True,
        p_nom_extendable=True,
        p_nom_mod=30,
        p_nom_max=90,
        capital_cost=3,
        marginal_cost=20,
        **maintained,
    )
    n.add(
        "Generator",
        "peaker",
        bus="el",
        committable=True,
        p_nom_extendable=True,
        p_nom_max=100,
        p_min_pu=0.2,
        capital_cost=5,
        marginal_cost=30,
        maintainable=True,
        maintenance_duration=1,
    )
    n.add(
        "Generator",
        "wind",
        bus="el",
        p_nom_extendable=True,
        p_nom_min=20,
        p_nom_max=150,
        capital_cost=8,
        p_max_pu=[0.9, 0.5, 0.7, 0.3, 0.8, 0.6, 0.4, 0.9],
        maintenance_events=2,
        maintenance_pu=0.5,
        **maintained,
    )
    n.add(
        "Link",
        "pipe",
        bus0="gas",
        bus1="el",
        p_nom=100,
        efficiency=0.9,
        marginal_cost=1,
        maintainable=True,
        maintenance_duration=1,
    )
    n.add(
        "Process",
        "chp",
        bus0="gas",
        bus1="el",
        rate0=-1,
        rate1=0.4,
        p_nom=80,
        marginal_cost=2,
        **maintained,
    )
    return n


def hourly(count: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=count, freq="h")


def piecewise_costs() -> pypsa.Network:
    return dated(piecewise_costs_case())


def curved_costs() -> pypsa.Network:
    n = pypsa.Network(snapshots=hourly(4))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[60.0, 150.0, 260.0, 340.0])
    n.add("Generator", "flat", bus="bus", p_nom=100, marginal_cost=50)
    curves = {
        "convex": {0.0: 0.0, 0.5: 10.0, 1.0: 40.0},
        "bent": {0.0: 0.0, 0.1: 60.0, 0.5: 35.0, 1.0: 100.0},
    }
    for name, curve in curves.items():
        n.add("Generator", name, bus="bus", p_nom=100, marginal_cost=curve)
    n.add(
        "Generator",
        "gated",
        bus="bus",
        p_nom=80,
        committable=True,
        p_min_pu=0.25,
        start_up_cost=300.0,
        marginal_cost={0.0: 0.0, 0.5: 30.0, 1.0: 20.0},
    )
    builds = {
        "build": ({"p_nom": [0.0, 10, 30, 60], "capital_cost": [0.0, 20, 45, 90]}, 12),
        "lumpy": ({"p_nom": [0.0, 20, 80], "capital_cost": [0.0, 120, 30]}, 14),
    }
    for name, (curve, cost) in builds.items():
        n.add(
            "Generator",
            name,
            bus="bus",
            p_nom_extendable=True,
            p_nom_max=curve["p_nom"][-1],
            marginal_cost=cost,
            capital_cost=pd.DataFrame(curve, dtype=float),
        )
    return n


def curved_ports() -> pypsa.Network:
    n = pypsa.Network(snapshots=hourly(4))
    n.add("Bus", ["source", "sink", "heat"])
    n.add("Generator", "gen", bus="source", p_nom=400, marginal_cost=10)
    n.add("Generator", "backup", bus="sink", p_nom=100, marginal_cost=90)
    n.add("Generator", "boiler", bus="heat", p_nom=100, marginal_cost=70)
    n.add("Load", "load", bus="sink", p_set=[20.0, 45.0, 70.0, 95.0])
    n.add("Load", "heat load", bus="heat", p_set=[10.0, 10.0, 25.0, 25.0])
    n.add(
        "Link",
        "link",
        bus0="source",
        bus1="sink",
        p_nom=100,
        marginal_cost=5,
        efficiency={0.0: 0.0, 0.1: 0.3, 0.5: 0.6, 1.0: 0.4},
    )
    n.add(
        "Link",
        "gated",
        bus0="source",
        bus1="sink",
        p_nom=60,
        committable=True,
        p_min_pu=0.2,
        start_up_cost=40.0,
        efficiency={0.0: 0.0, 0.2: 0.5, 1.0: 0.7},
    )
    n.add(
        "Process",
        "chp",
        bus0="source",
        bus1="sink",
        bus2="heat",
        p_nom=50,
        marginal_cost=2,
        rate0=-1.0,
        rate1={0.0: 0.0, 0.4: 0.5, 1.0: 0.35},
        rate2={0.0: 0.0, 1.0: 0.4},
    )
    return n


def curved_primary() -> pypsa.Network:
    n = pypsa.Network(snapshots=hourly(3))
    n.add("Bus", "bus")
    n.add("Carrier", "gas", co2_emissions=1.0)
    n.add("Load", "load", bus="bus", p_set=[80.0, 120.0, 150.0])
    n.add("Generator", "clean", bus="bus", p_nom=200, marginal_cost=100)
    gas = {"carrier": "gas", "bus": "bus", "p_nom": 70}
    n.add("Generator", "plain", marginal_cost=15, efficiency=0.35, **gas)
    curve = {"p_pu": [0.0, 0.1, 0.5, 1.0], "efficiency": [0.0, 0.3, 0.4, 0.6]}
    n.add(
        "Generator", "curved", marginal_cost=20, efficiency=pd.DataFrame(curve), **gas
    )
    n.add(
        "Generator",
        "gated",
        marginal_cost=18,
        p_min_pu=0.1,
        committable=True,
        efficiency=pd.DataFrame(curve | {"efficiency": [0.0, 0.3, 0.45, 0.5]}),
        **gas,
    )
    n.add(
        "GlobalConstraint",
        "co2_limit",
        sense="<=",
        carrier_attribute="co2_emissions",
        constant=600,
    )
    return n


def curved_storage() -> pypsa.Network:
    n = pypsa.Network(snapshots=hourly(2))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=[70.0, 30.0])
    n.add("Generator", "gen", bus="bus", p_nom=100, marginal_cost=50)
    n.add(
        "Store",
        "store",
        bus="bus",
        e_nom=100,
        e_initial=100,
        marginal_cost={0.0: 0.0, 0.5: 3.0, 1.0: 10.0},
    )
    n.add(
        "StorageUnit",
        "unit",
        bus="bus",
        p_nom=100,
        max_hours=1,
        state_of_charge_initial=75,
        marginal_cost={0.0: 0.0, 0.5: 4.0, 1.0: 12.0},
    )
    return n


def grouped() -> pypsa.Network:
    n = meshed()
    n.groups.add("country", ["UK", "DE", "NO"], cap=[np.nan, 3000.0, np.nan])
    n.groups.add(
        "ccl",
        keys=["country", "carrier"],
        country=["DE", "UK", "NO", "DE"],
        carrier=["gas", "wind", "gas", "DC"],
        min=[np.nan, 300.0, 200.0, np.nan],
        max=[2500.0, np.nan, np.nan, np.nan],
    )
    return n


def full_load_hours() -> pypsa.Network:
    n = meshed()
    gas = n.c.generators.static.carrier == "gas"
    hours = 0.9 * n.snapshot_weightings.generators.sum()
    n.c.generators.static["full_load_hours_min"] = np.where(gas, hours, 0.0)
    return n


def without(network: Any, component: str, *names: str) -> pypsa.Network:
    n = network()
    n.remove(component, list(names))
    return n


def committable_convex() -> pypsa.Network:
    return committable(without(curved_costs, "Generator", "bent", "gated"), "convex")


@pytest.fixture
def record(tmp_path: Path) -> WorkingRecord:
    return open_network(three_bus(), str(tmp_path / "r"))


def patched(**changes: dict) -> dict:
    spec = yaml.safe_load(SPEC.read_text())
    for section, entries in changes.items():
        spec.setdefault(section, {}).update(entries)
    return spec


def given(**entries: dict) -> dict:
    return {"parameters": {**patched()["given"]["parameters"], **entries}}


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (
            patched(given=given(p_dispatch_set={"dims": ["scenario", "entity"]})),
            "'p_dispatch_set'",
        ),
        (
            patched(given=given(p_max_pu={"dims": ["snapshot", "entity"]})),
            "'p_max_pu'",
        ),
        (
            patched(
                given=given(p_nom={"dims": ["scenario", "entity"], "dtype": "int"})
            ),
            "'p_nom'",
        ),
        (
            patched(dimensions={"snapshot": {"dtype": "str", "ordered": True}}),
            "dimension 'snapshot'",
        ),
    ],
    ids=[
        "p_dispatch_set-without-snapshot",
        "p_max_pu-without-scenario",
        "dtype",
        "snapshot-str",
    ],
)
def test_contract_refuses_a_spec_drifting_from_the_record(
    record: WorkingRecord, spec: dict, match: str
) -> None:
    with pytest.raises(LanguageError, match=match):
        contract(record.schema, spec)


@pytest.mark.parametrize("name", ["p_nom_set", "e_nom_set"])
def test_contract_reads_a_set_capacity_without_scenario(
    record: WorkingRecord, name: str
) -> None:
    assert contract(record.schema).program.parameters[name].dims == ("entity",)


def test_a_name_the_record_lacks_stays_given(record: WorkingRecord) -> None:
    spec = patched(given=given(p_nom_typo={"dims": ["scenario", "entity"]}))
    merged = contract(record.schema, spec)
    assert set(merged.program.given.parameters) == {"p_nom_typo"}
    with pytest.raises(SpecDataError, match="given"):
        build_model(record, spec)


def read_without_pandas(
    record: WorkingRecord, merged: Any, monkeypatch: pytest.MonkeyPatch
) -> dict:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("pandas between the record and linopy")

    with monkeypatch.context() as m:
        for cls in (pd.DataFrame, pd.Series):
            m.setattr(cls, "__init__", refuse)
        m.setattr(pd.Index, "__new__", refuse)
        return sources(record, merged)


def test_sources_are_arrow_tables_built_without_pandas(
    record: WorkingRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    merged = contract(record.schema)
    read = read_without_pandas(record, merged, monkeypatch)
    program = merged.program
    assert set(read) == {*program.parameters, *program.relations, *program.dimensions}
    scalars = {name for name, p in program.parameters.items() if not p.dims}
    assert all(type(t) is pa.Table for name, t in read.items() if name not in scalars)
    assert all(type(read[name]) is float for name in scalars)
    assert read["connection"].column_names == ["entity", "port"]


def test_spec_keys_are_linopy_names(record: WorkingRecord) -> None:
    m = build_model(record)
    assert {name for name in m.variables if "_segments_" not in name} == {
        "curve_running_cost",
        "curve_build_cost",
        "curve_delivery",
        "curve_primary",
        "cvar",
        "cvar_excess",
        "value_at_risk",
        "power",
        "power_capacity",
        "energy_capacity",
        "energy",
        "store_power",
        "spill",
        "status",
        "start_up",
        "shut_down",
        "module_count",
        "maintenance",
        "maintenance_start",
        "maintenance_capacity",
        "maintenance_status",
    }
    assert {"power_upper", "power_lower", "nodal_balance"} <= set(m.constraints)


def optimized(
    n: pypsa.Network, tmp_path: Path, spec: Any = SPEC, **options: Any
) -> tuple:
    record = open_network(n, str(tmp_path / "r"), spec)
    m = build_model(record, spec, risk_preference=n.risk_preference)
    m.solve("highs", output_flag=False)
    n.optimize(
        solver_name="highs",
        solver_options={"output_flag": False},
        include_objective_constant=False,
        **options,
    )
    return record, m


def assert_power_matches(n: pypsa.Network, m: Any) -> None:
    c = n.components
    dispatch = [c[ct].dynamic.p for ct in ("Generator", "Load", "Store", "Process")]
    flows = [c[ct].dynamic.p0 for ct in ("Link", "Line", "Transformer")]
    expected = pd.concat([*dispatch, *flows], axis=1).T
    power = m.solution["power"].sel(scenario="base").transpose("entity", "snapshot")
    pd.testing.assert_frame_equal(
        power.to_pandas().loc[expected.index].set_axis(expected.columns, axis=1),
        expected,
        check_names=False,
        check_freq=False,
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "network", [three_bus, model_energy, idle_load, infinite_rating]
)
def test_matches_optimize(network: Any, tmp_path: Path) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert_power_matches(n, m)


@pytest.mark.parametrize("network", [meshed, meshed_fixed, meshed_sized, phase_shifted])
def test_passive_branches_match_optimize(network: Any, tmp_path: Path) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert_power_matches(n, m)
    c = n.components
    s_nom_opt = pd.concat([c[ct].static.s_nom_opt for ct in ("Line", "Transformer")])
    capacity = m.solution["power_capacity"].to_series().dropna()
    chosen = capacity.index.intersection(s_nom_opt.index)
    assert capacity[chosen].to_numpy() == pytest.approx(s_nom_opt[chosen].to_numpy())
    prices = m.constraints["nodal_balance"].dual.sel(scenario="base")
    expected = c["Bus"].dynamic.marginal_price
    found = prices.transpose("snapshot", "bus").to_pandas()[expected.columns]
    assert found.to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-6)


NOMINAL = {
    "Generator": "p_nom",
    "Link": "p_nom",
    "Line": "s_nom",
    "StorageUnit": "p_nom",
}


def by_snapshot(values: xr.DataArray) -> pd.DataFrame:
    found = values.sel(scenario="base").transpose("snapshot", ...).to_pandas()
    return found.set_axis(found.columns.astype(str), axis=1)


def assert_frame_matches(found: pd.DataFrame, expected: pd.DataFrame) -> None:
    assert found[expected.columns].to_numpy() == pytest.approx(
        expected.to_numpy(), abs=1e-6
    )


LIMIT_ROWS = (
    "global_constraint_upper",
    "global_constraint_lower",
    "global_constraint_fix",
)


@pytest.mark.parametrize("network", [energy_limited, expansion_limited])
def test_global_constraints_match_optimize(network: Any, tmp_path: Path) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    limits = n.c.global_constraints.static
    rows = [m.constraints[row].dual for row in LIMIT_ROWS if row in m.constraints]
    found = pd.concat([row.sel(scenario="base").to_series() for row in rows]).dropna()
    assert set(found.index) == set(limits.index)
    assert found[limits.index].to_numpy() == pytest.approx(
        limits.mu.to_numpy(), abs=1e-6
    )
    c = n.components
    chosen = pd.concat(
        [
            c[ct].static[f"{nom}_opt"][c[ct].static[f"{nom}_extendable"]]
            for ct, nom in NOMINAL.items()
        ]
    )
    capacity = m.solution["power_capacity"].to_series()[chosen.index]
    assert capacity.to_numpy() == pytest.approx(chosen.to_numpy(), abs=1e-6)
    generated = c["Generator"].dynamic.p.sum()
    found = by_snapshot(m.solution["power"]).sum()[generated.index]
    assert found.to_numpy() == pytest.approx(generated.to_numpy(), abs=1e-6)


RISK = {"alpha": 0.5, "omega": 0.4}


@pytest.mark.parametrize(
    ("network", "risk"),
    [
        (stochastic_limited, None),
        (stochastic_limited, RISK),
        (stochastic_committed, None),
        (stochastic_maintained, None),
    ],
)
def test_scenarios_match_optimize(
    network: Any, risk: dict[str, float] | None, tmp_path: Path
) -> None:
    n = network()
    if risk:
        n.set_risk_preference(**risk)
    record, m = optimized(n, tmp_path)
    v2 = n.model
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    set_results(record, m)
    cvar = {(): pytest.approx(float(v2.solution["CVaR"]))} if risk else {}
    assert stored(record, "cvar") == cvar
    capacity = m.solution["power_capacity"].to_series()
    for ct, nom in NOMINAL.items():
        if f"{ct}-{nom}" in v2.variables:
            chosen = v2.solution[f"{ct}-{nom}"].to_series().dropna()
            assert capacity[chosen.index].to_numpy() == pytest.approx(
                chosen.to_numpy(), abs=1e-6
            )
    for name, expected in {"cvar": "CVaR", "value_at_risk": "CVaR-theta"}.items():
        assert float(m.solution[name].fillna(0)) == pytest.approx(
            float(v2.solution[expected]) if risk else 0
        )
    if m.type == "LP" and not risk:
        held = [
            m.constraints[r].dual.to_series() for r in LIMIT_ROWS if r in m.constraints
        ]
        mu = pd.concat(held).dropna()
        for name, found in mu.groupby("global_constraint"):
            expected = v2.constraints[f"GlobalConstraint-{name}"].dual.to_series()
            assert found.droplevel("global_constraint")[expected.index].to_numpy() == (
                pytest.approx(expected.to_numpy(), abs=1e-6)
            )


@pytest.mark.parametrize(
    ("network", "unique_levels"),
    [(storage_units, False), (storage_scheduled, True), (storage_hvdc, False)],
)
def test_storage_units_match_optimize(
    network: Any, unique_levels: bool, tmp_path: Path
) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    units = n.c.storage_units
    sol = m.solution
    assert_frame_matches(by_snapshot(sol["power"]), units.dynamic.p_dispatch)
    spill = units.dynamic.spill
    if not spill.empty:
        assert_frame_matches(by_snapshot(sol["spill"]).fillna(0), spill)
    for attribute, variable in [
        ("p_dispatch_set", "power"),
        ("p_store_set", "store_power"),
    ]:
        given = units.dynamic[attribute]
        held = given.notna().to_numpy(dtype=bool)
        found = by_snapshot(sol[variable])[given.columns].to_numpy()
        assert found[held] == pytest.approx(given.to_numpy()[held])
    if unique_levels:
        assert_frame_matches(by_snapshot(sol["store_power"]), units.dynamic.p_store)
        assert_frame_matches(by_snapshot(sol["energy"]), units.dynamic.state_of_charge)
    extendable = units.static.index[units.static.p_nom_extendable]
    capacity = sol["power_capacity"].to_series()[extendable]
    assert capacity.to_numpy() == pytest.approx(units.static.p_nom_opt[extendable])
    prices = by_snapshot(m.constraints["nodal_balance"].dual)
    weight = n.snapshot_weightings.objective.to_numpy()[:, None]
    assert_frame_matches(prices / weight, n.c.buses.dynamic.marginal_price)


@pytest.mark.parametrize(
    ("network", "unique_prices"),
    [(multiport_process, True), (multiport, True), (delayed, False)],
)
def test_multiports_match_optimize(
    network: Any, unique_prices: bool, tmp_path: Path
) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert_power_matches(n, m)
    c = n.components
    p_nom_opt = pd.concat([c[ct].static.p_nom_opt for ct in ("Link", "Process")])
    capacity = m.solution["power_capacity"].to_series().dropna()
    chosen = capacity.index.intersection(p_nom_opt.index)
    assert len(chosen)
    assert capacity[chosen].to_numpy() == pytest.approx(p_nom_opt[chosen].to_numpy())
    if not unique_prices:
        return
    prices = by_snapshot(m.constraints["nodal_balance"].dual)
    weight = n.snapshot_weightings.objective.to_numpy()[:, None]
    assert_frame_matches(prices / weight, n.c.buses.dynamic.marginal_price)


def test_delay_sources_are_the_ones_optimize_uses(tmp_path: Path) -> None:
    n = delayed()
    record = open_network(n, str(tmp_path / "r"))
    read = sources(record, contract(record.schema))
    ports = read["delay"].to_pandas().merge(read["cyclic_delay"].to_pandas())
    ports = ports[ports["delay"] > 0]
    found = read["delay_source"].to_pandas().set_index(["entity", "port"]).sort_index()
    assert set(found.index) == set(zip(ports["entity"], ports["port"], strict=True))
    assert set(zip(ports["delay"], ports["cyclic_delay"], strict=True)) == {
        (3, True),
        (4, False),
        (14, True),
        (2, True),
        (6, False),
    }
    weights = n.snapshot_weightings.generators
    for port in ports.itertuples():
        source, valid = n.c.links.get_delay_source_indexer(
            n.snapshots, weights, port.delay, port.cyclic_delay
        )
        expected = pd.Series(n.snapshots[source], index=n.snapshots)[valid]
        mine = found.loc[(port.entity, port.port)].set_index("snapshot")["source"]
        assert list(mine.index) == list(expected.index)
        assert list(mine) == list(expected)


def test_a_store_with_an_efficiency_is_refused(tmp_path: Path) -> None:
    n = three_bus()
    n.c.stores.static.loc["tank", "efficiency_dispatch"] = 0.9
    record = open_network(n, str(tmp_path / "r"))
    with pytest.raises(SpecDataError, match="store_charges_with_its_net_power"):
        build_model(record)


@pytest.mark.parametrize(
    ("limit", "error", "match"),
    [
        ({"carrier_attribute": "nox"}, ValueError, "'nox'"),
        (
            {"investment_period": 2030},
            SpecDataError,
            "global_constraint_spans_the_horizon",
        ),
        ({"type": "flow_based"}, SpecDataError, "global_constraint_type_is_stated"),
    ],
    ids=["attribute", "period", "type"],
)
def test_a_global_constraint_not_stated_is_refused(
    limit: dict, error: type[Exception], match: str, tmp_path: Path
) -> None:
    n = three_bus()
    n.add("GlobalConstraint", "limit", **limit)
    record = open_network(n, str(tmp_path / "r"))
    with pytest.raises(error, match=match):
        build_model(record)


@pytest.mark.parametrize(
    ("component", "name", "change", "match"),
    [
        ("Generator", "coal", {"active": False}, "entity_is_active"),
        ("Generator", "wind", {"overnight_cost": 600.0}, "capital_cost_is_stored"),
        ("Link", "dc", {"fom_cost": 2.0}, "capital_cost_is_stored"),
    ],
    ids=["inactive", "overnight_cost", "fom_cost"],
)
def test_what_periods_bring_is_refused(
    component: str, name: str, change: dict, match: str, tmp_path: Path
) -> None:
    n = three_bus()
    n.c[component].static.loc[name, list(change)] = list(change.values())
    record = open_network(n, str(tmp_path / "r"))
    with pytest.raises(SpecDataError, match=match):
        build_model(record)


def test_a_multi_period_record_is_refused() -> None:
    n = pypsa.Network()
    periods = pd.MultiIndex.from_product(
        [[2030, 2040], hourly(2)], names=["period", "timestep"]
    )
    n.set_snapshots(periods)
    n.add("Bus", "a")
    schema = n.to_datarecord().schema
    assert schema.over("snapshot") == {"period": "period", "timestep": "timestep"}
    with pytest.raises(LanguageError, match="dimension 'snapshot'"):
        contract(schema)
    ordered = {"over": ["period", "timestep"], "ordered": True}
    with pytest.raises(LanguageError, match="orders no dimension with members"):
        contract(schema, patched(dimensions={"snapshot": ordered}))


def test_cycles_are_a_basis_of_the_network_s(tmp_path: Path) -> None:
    n = meshed()
    record = open_network(n, str(tmp_path / "r"))
    read = sources(record, contract(record.schema))
    weight = read["cycle_weight"].to_pandas()
    found = weight.pivot(index="entity", columns="cycle", values="cycle_weight")
    expected = n.cycle_matrix(apply_weights=True).droplevel(0)
    both = np.hstack([found.reindex(expected.index).fillna(0), expected]) * 1e5
    ranks = [np.linalg.matrix_rank(a) for a in (both, expected * 1e5)]
    assert ranks == [read["cycle"].num_rows] * 2


def test_a_typed_branch_is_refused(tmp_path: Path) -> None:
    n = meshed()
    n.c.lines.static.loc["0", "type"] = "149-AL1/24-ST1A 110.0"
    record = open_network(n, str(tmp_path / "r"))
    with pytest.raises(
        ValueError, match=r"1 passive branch\(es\) with a type .*: \['0'\]"
    ):
        build_model(record)


def test_capacity_set_matches_optimize(tmp_path: Path) -> None:
    n = capacity_set()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert m.solution["power_capacity"].sel(entity="wind").item() == pytest.approx(90)
    assert m.solution["energy_capacity"].sel(entity="battery").item() == pytest.approx(
        40
    )


@pytest.mark.parametrize("network", [modular_sized, modular_commitment])
def test_modules_match_optimize(network: Any, tmp_path: Path) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    sol = m.solution
    chosen = {
        "p_nom": sol["power_capacity"],
        "s_nom": sol["power_capacity"],
        "e_nom": sol["energy_capacity"],
        "n_mod": sol["module_count"],
    }
    for name, v2 in n.model.variables.items():
        attribute = name.partition("-")[2]
        if attribute in chosen:
            expected = v2.solution.to_series().dropna()
            found = chosen[attribute].sel(entity=list(expected.index)).to_numpy()
            assert found == pytest.approx(expected.to_numpy(), abs=1e-6), name
    if sol.sizes["committable"]:
        assert_power_matches(n, m)
        assert_commitment_matches(n, m)
        assert_ramp_rows_match(n.model, m)


def test_a_modular_unit_is_not_linearized(tmp_path: Path) -> None:
    spec = flat(linearized_unit_commitment=True)
    record = open_network(modular_commitment(), str(tmp_path / "r"), spec)
    with pytest.raises(SpecDataError, match="committable_is_not_modular"):
        build_model(record, spec)


def extendable_committable(p_nom_max: float = np.inf) -> pypsa.Network:
    n = committable(three_bus(), "peaker", "wind")
    n.c.generators.static.loc["wind", ["p_min_pu", "p_nom_max"]] = [0.3, p_nom_max]
    return n


@pytest.mark.parametrize(
    "network",
    [lambda: committable(three_bus(), "peaker"), extendable_committable],
    ids=["fixed", "extendable"],
)
def test_committable_matches_optimize(network: Any, tmp_path: Path) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert_power_matches(n, m)
    names = list(m.solution["status"].indexes["committable"])
    status = m.solution["status"].sel(scenario="base").transpose("snapshot", ...)
    expected = n.c.generators.dynamic.status[names].to_numpy()
    assert status.to_numpy() == pytest.approx(expected)
    if "wind" in names:
        assert set(status.sel(committable="wind").to_numpy().round()) == {0, 1}
    capacity = m.solution["power_capacity"].to_series()
    p_nom_opt = n.c.generators.static.p_nom_opt
    assert capacity["wind"] == pytest.approx(p_nom_opt["wind"], rel=1e-6)


def assert_commitment_matches(n: pypsa.Network, m: Any) -> None:
    sol = m.solution.sel(scenario="base")
    names = list(sol.indexes["committable"])
    for variable in ("status", "start_up", "shut_down"):
        found = sol[variable].transpose("snapshot", "committable").to_pandas()
        expected = pd.concat(
            [
                n.components[ct].dynamic[variable]
                for ct in ("Generator", "Link", "Process")
            ],
            axis=1,
        )
        assert found[names].to_numpy() == pytest.approx(
            expected[names].to_numpy(), abs=1e-6
        ), variable


def assert_ramp_rows_match(v2: Any, m: Any) -> None:
    flat_rows = sum(c.ncons for k, c in m.constraints.items() if k.startswith("ramp_"))
    rows = sum(c.ncons for k, c in v2.constraints.items() if "ramp_limit" in k)
    assert flat_rows == rows


@pytest.mark.parametrize(
    "network",
    [
        commitment,
        commitment_extendable,
        commitment_ramped,
        commitment_ramped_extendable,
    ],
)
def test_unit_commitment_matches_optimize(network: Any, tmp_path: Path) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.type == "MILP"
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert_power_matches(n, m)
    assert_commitment_matches(n, m)
    assert_ramp_rows_match(n.model, m)
    status = n.c.generators.dynamic.status
    assert list(status["coal"][:2]) == [1, 1]
    assert list(status["lignite"][:3]) == [0, 0, 0]


@pytest.mark.parametrize("network", [commitment, commitment_ramped])
def test_linearized_unit_commitment_matches_optimize(
    network: Any, tmp_path: Path
) -> None:
    n = network()
    spec = flat(linearized_unit_commitment=True)
    m = build_model(open_network(n, str(tmp_path / "r"), spec), spec)
    m.solve("highs", output_flag=False)
    v2 = n.optimize.create_model(linearized_unit_commitment=True)
    n.optimize.solve_model(solver_name="highs", solver_options={"output_flag": False})
    assert m.type == "LP"
    assert m.objective.value == pytest.approx(v2.objective.value, rel=1e-6)
    tightened = {
        "power_fits_share_on": "com-p-current",
        "previous_power_fits_share_on": "com-p-before",
        "partly_start_up": "com-partly-start-up",
        "partly_shut_down": "com-partly-shut-down",
    }
    for row, name in tightened.items():
        expected = sum(c.ncons for k, c in v2.constraints.items() if k.endswith(name))
        assert m.constraints[row].ncons == expected, row
    assert_ramp_rows_match(v2, m)


MAINTENANCE_ROWS = {
    "maintenance_event_count": "maint-event-count",
    "maintenance_window": "maint-window",
    "maintenance_start_horizon": "maint-start-horizon",
    "maintenance_capacity_upper": "maintcap_upper",
    "maintenance_capacity_upper_max": "maintcap_upper_nommax",
    "maintenance_capacity_lower_max": "maintcap_lower_nommax",
    "maintenance_capacity_lower_min": "maintcap_lower_nommin",
    "maintenance_status_upper": ("maint-status-le-status", "maint-modstatus-le-status"),
    "maintenance_status_upper_modules": (
        "maint-status-le-maint",
        "maint-modstatus-le-maint",
    ),
    "maintenance_status_lower": ("maint-status-lb", "maint-modstatus-lb"),
}


@pytest.mark.parametrize("linearized", [False, True], ids=["milp", "linearized"])
def test_maintenance_matches_optimize(tmp_path: Path, linearized: bool) -> None:
    modular = ("modules", "blocks") if linearized else ()
    n = without(maintenance_mixed, "Generator", *modular)
    spec = flat(linearized_unit_commitment=linearized)
    m = build_model(open_network(n, str(tmp_path / "r"), spec), spec)
    m.solve("highs", output_flag=False)
    v2 = n.optimize.create_model(linearized_unit_commitment=linearized)
    n.optimize.solve_model(solver_name="highs", solver_options={"output_flag": False})
    assert m.objective.value == pytest.approx(v2.objective.value, rel=1e-6)
    for row, names in MAINTENANCE_ROWS.items():
        names = (names,) if isinstance(names, str) else names
        found = m.constraints[row]
        expected = [c for k, c in v2.constraints.items() if k.endswith(names)]
        assert found.ncons == sum(c.ncons for c in expected), row
        terms = sum(int((c.vars != -1).where(c.mask, False).sum()) for c in expected)
        assert int((found.vars != -1).where(found.mask, False).sum()) == terms, row
    events = m.solution["maintenance_start"].sum("snapshot").sel(scenario="base")
    expected = {"base": 1, "blocks": 1, "chp": 1, "coal": 1, "modules": 1, "peaker": 1}
    expected = {k: v for k, v in expected.items() if k not in modular}
    assert events.to_series().to_dict() == pytest.approx(
        {**expected, "pipe": 1, "wind": 2}
    )


def test_ramp_limits_match_optimize(tmp_path: Path) -> None:
    n = ramped()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert_power_matches(n, m)
    assert_ramp_rows_match(n.model, m)
    for direction, ct in itertools.product(
        ("up", "down"), ("Generator", "Link", "Process")
    ):
        v2 = n.model.constraints[f"{ct}-p-ramp_limit_{direction}"].dual
        v2 = v2.rename(name="entity")
        found = m.constraints[f"ramp_{direction}_limit"].dual.sel(entity=v2.entity)
        found = found.transpose(*v2.dims)
        np.testing.assert_allclose(found.to_numpy(), v2.to_numpy(), atol=1e-6)


@pytest.mark.parametrize("p_nom_max", [np.inf, 80.0])
@pytest.mark.parametrize("big_m", [None, 500.0])
def test_big_m_is_the_one_optimize_uses(
    tmp_path: Path, p_nom_max: float, big_m: float | None
) -> None:
    n = extendable_committable(p_nom_max)
    record = open_network(n, str(tmp_path / "r"))
    m = build_model(record, committable_big_m=big_m)
    n.optimize.create_model(committable_big_m=big_m)
    flat = m.constraints["power_upper_committable_big_m"].coeffs.sel(committable="wind")
    expected = n.model.constraints["Generator-com-ext-p-upper-bigM"].coeffs
    assert flat.min().item() == expected.min().item()


def member_form() -> dict:
    written = SPEC.read_text().replace(
        "committable_entity[entity]", "committable[entity]"
    )
    spec = yaml.safe_load(written)
    spec["dimensions"]["committable"] = {"over": ["entity"]}
    for name in ("committable_entity", "entity_committable", "connection_committable"):
        del spec["relations"][name]
    for curve in spec["piecewise"].values():
        curve.pop("activity", None)
    spec["conditions"]["has_status"]["condition"] = (
        "sum(at(p_nom, by=committable[entity]) * 0 + 1, "
        "over=committable, by=committable[entity]) > 0"
    )
    return spec


@pytest.mark.parametrize(
    "network",
    [lambda: committable(three_bus(), "peaker"), extendable_committable],
    ids=["fixed", "extendable"],
)
def test_member_form_matches_relation_form(network: Any, tmp_path: Path) -> None:
    n = network()
    record, m = optimized(n, tmp_path, member_form())
    assert record.schema.over("committable") == {"entity": "entity"}
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)


def stored(record: Any, name: str) -> dict[tuple, float]:
    dims = record.schema.dimensions_of(name)
    rows = record.attributes[name].project(*dims, "value").fetchall()
    return {tuple(r[:-1]): r[-1] for r in rows}


def solved(record: Any, name: str, values: xr.DataArray) -> dict[tuple, float]:
    dims = record.schema.dimensions_of(name)
    frame = values.to_dataframe("value").reset_index().dropna()
    keys = zip(
        *(
            frame[d].map(
                lambda v: v.to_pydatetime() if hasattr(v, "to_pydatetime") else v
            )
            for d in dims
        ),
        strict=True,
    )
    return dict(zip(keys, frame["value"], strict=True))


@pytest.mark.parametrize("names", [(), ("peaker",)], ids=["lp", "milp"])
def test_results_read_back(tmp_path: Path, names: tuple[str, ...]) -> None:
    n = committable(three_bus(), *names)
    record, m = optimized(n, tmp_path)
    set_results(record, m)
    reopened = Workspace.process().write(record, str(tmp_path / "results"))
    results = {
        k: v.solution for k, v in m.variables.items() if v.solution.notnull().any()
    }
    assert ("status" in results) == bool(names)
    if not names:
        results["nodal_balance"] = m.constraints["nodal_balance"].dual
    for name, values in results.items():
        expected = solved(record, name, values)
        assert expected, f"{name} has a solution"
        assert stored(record, name) == expected, f"{name} read back from the record"
        assert stored(reopened, name) == expected, f"{name} read back after a write"


SEGMENTS = {
    piecewise_costs: {"marginal_cost_segments_delta": 6, "capital_cost_lines_chord": 3},
    curved_costs: {
        "marginal_cost_lines_chord": 8,
        "marginal_cost_segments_delta": 20,
        "marginal_cost_segments_active_bound": 8,
        "capital_cost_lines_chord": 3,
        "capital_cost_segments_delta": 2,
    },
    curved_ports: {
        "efficiency_segments_delta": 20,
        "efficiency_segments_active_bound": 8,
        "rate_segments_delta": 12,
    },
    curved_primary: {"primary_segments_delta": 18, "primary_segments_active_bound": 9},
    curved_storage: {"marginal_cost_lines_chord": 8},
}


def built(m: Any) -> dict[str, int]:
    rows = dict(m.variables.items()) | dict(m.constraints.items())
    sizes = {name: int((entry.labels != -1).sum()) for name, entry in rows.items()}
    return {name: size for name, size in sizes.items() if size}


@pytest.mark.parametrize("network", list(SEGMENTS))
def test_curves_match_optimize(network: Any, tmp_path: Path) -> None:
    n = network()
    _, m = optimized(n, tmp_path)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    assert m.type == n.model.type
    assert_power_matches(n, m)
    chosen = m.solution["power_capacity"].to_series().dropna()
    assert chosen.to_dict() == pytest.approx(
        n.c.generators.static.p_nom_opt[chosen.index].to_dict(), abs=1e-6
    )
    if m.solution.sizes["committable"]:
        assert_commitment_matches(n, m)
    suffixes = ("_delta", "_chord", "_active_bound")
    sizes = {name: size for name, size in built(m).items() if name.endswith(suffixes)}
    assert sizes == SEGMENTS[network]


def curve_option(attribute: str, method: str, component: str = "Generator") -> dict:
    return {
        "component": component,
        "attribute": attribute,
        "sign": ">=" if attribute.endswith("cost") else "==",
        "method": method,
    }


@pytest.mark.parametrize(
    ("options", "rows"),
    [
        (
            [curve_option("capital_cost", "incremental")],
            {"capital_cost_segments_delta": 5, "marginal_cost_segments_delta": 6},
        ),
        (
            [
                curve_option("marginal_cost", "incremental", "Link"),
                curve_option("capital_cost", "lp"),
                curve_option("marginal_cost", "auto"),
                curve_option("efficiency", "incremental", "Link"),
            ],
            {"capital_cost_lines_chord": 5, "marginal_cost_segments_delta": 6},
        ),
    ],
    ids=["incremental", "lp"],
)
def test_piecewise_options_pick_the_method(
    options: list[dict], rows: dict[str, int], tmp_path: Path
) -> None:
    n = piecewise_costs()
    n.add(
        "Generator",
        "second",
        bus="bus",
        p_nom_extendable=True,
        p_nom_max=40,
        marginal_cost=11,
        capital_cost=pd.DataFrame(
            {"p_nom": [0.0, 20, 40], "capital_cost": [0.0, 1, 3]}
        ),
    )
    spec = flat(piecewise_options=options)
    m = build_model(open_network(n, str(tmp_path / "r"), spec), spec)
    m.solve("highs", output_flag=False)
    v2 = n.optimize.create_model(piecewise_options=options)
    n.optimize.solve_model(solver_name="highs", solver_options={"output_flag": False})
    assert m.objective.value == pytest.approx(v2.objective.value, rel=1e-6)
    suffixes = ("_delta", "_chord")
    sizes = {name: size for name, size in built(m).items() if name.endswith(suffixes)}
    assert sizes == rows


@pytest.mark.parametrize(
    ("option", "error"),
    [
        (curve_option("p_nom", "lp"), ValueError),
        (curve_option("marginal_cost", "sos2"), NotImplementedError),
        (curve_option("efficiency", "lp", "Link"), NotImplementedError),
        (curve_option("marginal_cost", "lp") | {"sign": "=="}, NotImplementedError),
        (curve_option("marginal_cost", "lp") | {"name": "gen"}, NotImplementedError),
        (
            curve_option("capital_cost", "lp") | {"cumulative_attr": True},
            NotImplementedError,
        ),
    ],
    ids=["attribute", "method", "port-method", "sign", "name", "cumulative"],
)
def test_a_piecewise_option_not_stated_is_refused(
    option: dict, error: type[Exception]
) -> None:
    with pytest.raises(error, match="[Pp]iecewise"):
        flat(piecewise_options=[option])


@pytest.mark.parametrize(
    ("network", "options", "match"),
    [
        (
            curved_costs,
            {"linearized_unit_commitment": True},
            "marginal_cost_curve_is_not_committable",
        ),
        (
            curved_ports,
            {"linearized_unit_commitment": True},
            "connection_curve_is_not_committable",
        ),
        (
            committable_convex,
            {"piecewise_options": [curve_option("marginal_cost", "lp")]},
            "marginal_cost_lines_have_no_status",
        ),
    ],
    ids=["linearized-cost", "linearized-port", "lines-with-status"],
)
def test_a_gated_curve_without_integers_is_refused(
    network: Any, options: dict, match: str, tmp_path: Path
) -> None:
    spec = flat(**options)
    record = open_network(network(), str(tmp_path / "r"), spec)
    with pytest.raises(SpecDataError, match=match):
        build_model(record, spec)


def test_curves_are_not_gated_in_the_linearized_build(tmp_path: Path) -> None:
    n = without(curved_ports, "Link", "gated")
    n.add("Generator", "peaker", bus="sink", p_nom=30, committable=True, p_min_pu=0.5)
    n.c.generators.static.loc["peaker", ["marginal_cost", "start_up_cost"]] = 30, 50
    spec = flat(linearized_unit_commitment=True)
    m = build_model(open_network(n, str(tmp_path / "r"), spec), spec)
    m.solve("highs", output_flag=False)
    v2 = n.optimize.create_model(linearized_unit_commitment=True)
    n.optimize.solve_model(solver_name="highs", solver_options={"output_flag": False})
    assert m.objective.value == pytest.approx(v2.objective.value, rel=1e-6)
    assert "efficiency_segments_active_bound" not in m.constraints
    assert m.variables["status"].attrs["binary"] is False


def test_curve_values_are_read_off_the_curve() -> None:
    corners = {"entity": ["a"] * 3 + ["b"] * 2, "breakpoint": [0, 1, 2, 0, 1]}
    read = {
        "cost_breakpoint": pa.table(corners | {"cost_breakpoint": [0, 0.5, 1, 0, 2.0]}),
        "cost_curve": pa.table(corners | {"cost_curve": [0, 10.0, 40, 0, 0.5]}),
    }
    spec = {
        "dimensions": {"entity": {}, "breakpoint": {"dtype": "int"}},
        "parameters": {
            f"cost_{kind}": {"dims": ["entity", "breakpoint"], "missing": "absent"}
            for kind in ("cumulative", "delivery", "primary", "other")
        },
    }
    values = curve_values(read, mathspec.to_spec(spec).program)
    assert {name: table.column(name).to_pylist() for name, table in values.items()} == {
        "cost_cumulative": [0, 5, 25, 0, 1],
        "cost_delivery": [0, 5, 40, 0, 1],
        "cost_primary": [0, 0.05, 0.025, 0, 4],
    }


CCL = """
dimensions:
  ccl: {dtype: str}
relations:
  entity_ccl: {key: entity, values: ccl, missing: absent}
given:
  parameters:
    min: {dims: [scenario, ccl]}
    max: {dims: [scenario, ccl]}
constraints:
  ccl_min:
    dims: [scenario, ccl]
    expression: sum(power_capacity, over=entity, by=entity_ccl[ccl]) >= min
  ccl_max:
    dims: [scenario, ccl]
    expression: sum(power_capacity, over=entity, by=entity_ccl[ccl]) <= max
"""
OVERRIDES = {
    "group_with_keys": (
        grouped,
        CCL,
        """
        constraints:
          ccl_min:
            dims: [scenario, ccl]
            expression: sum(Generator_p_nom_ext, over=Generator, by=Generator_ccl[ccl]) >= ccl_min
          ccl_max:
            dims: [scenario, ccl]
            expression: sum(Generator_p_nom_ext, over=Generator, by=Generator_ccl[ccl]) <= ccl_max
        """,
    ),
    "group_through_the_bus": (
        grouped,
        """
        dimensions:
          country: {dtype: str}
        relations:
          bus_country: {key: bus, values: country, missing: absent}
        given:
          parameters:
            cap: {dims: [scenario, country]}
        expressions:
          generator_built:
            dims: [entity]
            cases:
              generator:
                when: generator AND power_extendable
                expression: power_capacity
            otherwise: 0
        constraints:
          country_cap:
            dims: [scenario, country]
            expression: >-
              sum(sum(at(generator_built, by=connection[entity]), over=connection,
              by=connection_bus[bus]), over=bus, by=bus_country[country]) <= cap
        """,
        """
        constraints:
          country_cap:
            dims: [scenario, country]
            expression: >-
              sum(Generator_p_nom_ext, over=Generator, by=Generator_country[country])
              <= country_cap
        """,
    ),
    "changed_formula": (
        meshed,
        """
        expressions:
          power_max_pu:
            cases:
              half:
                when: generator AND power_extendable AND NOT has_status
                expression: 0.5 * p_max_pu
        """,
        """
        constraints:
          Generator_ext_p_upper: null
          Generator_p_half:
            dims: [Generator, scenario, snapshot]
            where: Generator_p_nom_extendable AND not Generator_committable AND Generator_activity_mask
            expression: Generator_p <= 0.5 * Generator_p_max_pu * Generator_p_nom_ext
        """,
    ),
    "custom_column": (
        full_load_hours,
        """
        given:
          parameters:
            full_load_hours_min: {dims: [scenario, entity]}
        constraints:
          full_load_hours:
            dims: [scenario, entity]
            where: full_load_hours_min > 0 AND power_extendable AND generator
            expression: >-
              sum(power * snapshot_weighting_generators, over=snapshot)
              >= full_load_hours_min * power_capacity
        """,
        """
        parameters:
          Generator_full_load_hours_min:
            dims: [Generator]
        constraints:
          Generator_full_load_hours:
            dims: [scenario, Generator]
            where: Generator_full_load_hours_min > 0 AND Generator_p_nom_extendable
            expression: >-
              sum(Generator_p * snapshot_weighting_generators, over=snapshot)
              >= Generator_full_load_hours_min * Generator_p_nom_ext
        """,
    ),
}


@pytest.fixture(scope="module")
def meshed_objective() -> float:
    n = meshed()
    n.optimize(
        solver_name="highs",
        solver_options={"output_flag": False},
        include_objective_constant=False,
    )
    return n.objective


@pytest.mark.parametrize("case", list(OVERRIDES))
def test_overrides_match_optimize(
    case: str, tmp_path: Path, meshed_objective: float
) -> None:
    network, patch, reference = OVERRIDES[case]
    n = network()
    _, m = optimized(n, tmp_path, flat(overrides=[patch]), overrides=[reference])
    assert n.objective != pytest.approx(meshed_objective, rel=1e-3)
    assert m.objective.value == pytest.approx(n.objective, rel=1e-6)
    c = n.components
    chosen = pd.concat([c[ct].static[f"{nom}_opt"] for ct, nom in NOMINAL.items()])
    capacity = m.solution["power_capacity"].to_series().dropna()
    assert capacity.to_numpy() == pytest.approx(
        chosen[capacity.index].to_numpy(), abs=1e-5
    )


def test_members_of_a_group_with_keys_are_the_ones_optimize_finds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = grouped()
    spec = flat(overrides=[CCL])
    record = open_network(n, str(tmp_path / "r"), spec)
    read = read_without_pandas(record, contract(record.schema, spec), monkeypatch)
    found = dict(zip(*(read["entity_ccl"][c].to_pylist() for c in ("entity", "ccl"))))
    assert found == resolve(n.c.generators, "ccl").dropna().to_dict()


def test_a_key_no_entity_reaches_is_refused(tmp_path: Path) -> None:
    n = three_bus()
    n.groups.add("zone", ["north"])
    n.groups.add("limit", keys=["zone"], zone=["north"])
    patch = {
        "dimensions": {"limit": {"dtype": "str"}},
        "relations": {
            "entity_limit": {"key": "entity", "values": "limit", "missing": "absent"}
        },
    }
    spec = flat(overrides=[patch])
    record = open_network(n, str(tmp_path / "r"), spec)
    with pytest.raises(ValueError, match="the key 'zone'"):
        build_model(record, spec)


def test_a_record_with_stored_overrides_is_refused() -> None:
    n = three_bus()
    removal = {"constraints": {"Generator_p_ramp_limit_up": None}}
    n.optimize.overrides.register(removal, name="no_ramp")
    with pytest.raises(ValueError, match="no_ramp"):
        contract(n.to_datarecord().schema)
