# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Networks and solved cases shared by the spec equivalence and flow-based tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

import pypsa

if TYPE_CHECKING:
    from collections.abc import Callable

EXACT_MILP = {"mip_rel_gap": 0.0}
BOTTLENECK_LINES = ["316", "527", "602"]
BOTTLENECK_S_NOM = 1715
CNECS = ["AB (+)", "AB (-)", "BC (+)", "BC (-)", "AC (+)", "AC (-)"]

# Equal-reactance triangle A-B-C with C as reference, signs flipped for (-).
_PTDF_POS = {
    "AB": {"A": 1 / 3, "B": -1 / 3, "C": 0.0},
    "BC": {"A": 1 / 3, "B": 2 / 3, "C": 0.0},
    "AC": {"A": 2 / 3, "B": 1 / 3, "C": 0.0},
}
_RAM = {"AB": 1000.0, "BC": 1500.0, "AC": 2000.0}


def triangle_domain() -> pd.DataFrame:
    """Six-CNEC triangle domain, PTDF columns A, B, C plus RAM."""
    rows = {}
    for line, ptdf in _PTDF_POS.items():
        rows[f"{line} (+)"] = {**ptdf, "RAM": _RAM[line]}
        rows[f"{line} (-)"] = {**{z: -v for z, v in ptdf.items()}, "RAM": _RAM[line]}
    return pd.DataFrame.from_dict(rows, orient="index").loc[CNECS]


def zone_network(snapshots=range(3)) -> pypsa.Network:
    n = pypsa.Network(snapshots=snapshots)
    n.add("Bus", ["A", "B", "C"])
    return n


def triangle(ram_overrides=None, snapshots=1, domain=True) -> pypsa.Network:
    """Triangle toy: cheap A exports to B and C, limited by the `AB (+)` CNEC."""
    n = zone_network(snapshots=range(snapshots))
    n.add("Load", ["load A", "load B", "load C"], bus=["A", "B", "C"])
    n.c.loads.static["p_set"] = [500.0, 1500.0, 1000.0]
    n.add(
        "Generator",
        ["gen A", "gen B", "gen C"],
        bus=["A", "B", "C"],
        p_nom=4000,
        marginal_cost=[10, 80, 50],
    )
    if domain:
        d = triangle_domain()
        for cnec, value in (ram_overrides or {}).items():
            d.loc[cnec, "RAM"] = value
        n.c.global_constraints.add_flow_based(d[["A", "B", "C"]], d["RAM"])
    return n


def scigrid_de_network() -> pypsa.Network:
    n = pypsa.examples.scigrid_de()
    n.c.lines.static.loc[BOTTLENECK_LINES, "s_nom"] = BOTTLENECK_S_NOM
    return n


def multi_period_network(
    storage: bool = False, scenarios: bool = False
) -> pypsa.Network:
    n = pypsa.Network(snapshots=range(10))
    n.investment_periods = [2020, 2030, 2040, 2050]
    n.add("Carrier", ["gencarrier", "AC"])
    n.add("Bus", [1, 2], carrier="AC")
    for i, period in enumerate(n.investment_periods):
        factor = (10 + i) / 10
        n.add(
            "Generator",
            [f"gen1-{period}", f"gen2-{period}"],
            bus=[1, 2],
            lifetime=30,
            build_year=period,
            capital_cost=[100 / factor, 100 * factor],
            marginal_cost=[i + 2, i + 1],
            p_nom_extendable=True,
            carrier="gencarrier",
        )
        n.add(
            "Line",
            f"line-{period}",
            bus0=1,
            bus1=2,
            length=1,
            build_year=period,
            lifetime=40,
            capital_cost=30 + i,
            x=0.0001,
            r=0.001,
            s_nom_extendable=True,
            carrier="AC",
        )
    load = np.tile(np.arange(100.0, 110.0), len(n.investment_periods))
    n.add("Load", ["load1", "load2"], bus=[1, 2])
    n.c.loads.dynamic.p_set = pd.DataFrame(
        {"load1": load, "load2": load}, index=n.snapshots
    )
    if storage:
        n.remove("Generator", n.c.generators.static.query('bus == "1"').index)
        n.c.generators.static.capital_cost *= 5
        for i, period in enumerate(n.investment_periods):
            n.add(
                "StorageUnit",
                f"sto1-{period}",
                bus=1,
                lifetime=30,
                build_year=period,
                capital_cost=100 / (10 + i),
                marginal_cost=i,
                p_nom_extendable=True,
            )
    if scenarios:
        n.set_scenarios({"high": 0.6, "low": 0.4})
        p_set = n.c.loads.dynamic.p_set
        p_set.loc[:, "high"] = (p_set.loc[:, "high"] * 1.3).to_numpy()
        p_set.loc[:, "low"] = (p_set.loc[:, "low"] * 0.7).to_numpy()
    return n


def single_bus_network(snapshots: int, load: list[float]) -> pypsa.Network:
    n = pypsa.Network(snapshots=range(snapshots))
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=load)
    return n


def ac_dc_meshed() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.optimize()
    return n


def ac_dc_meshed_operational_limit() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.remove("GlobalConstraint", n.c.global_constraints.static.index)
    n.add(
        "GlobalConstraint",
        "gas_limit",
        type="operational_limit",
        carrier_attribute="gas",
        constant=30_000,
    )
    n.optimize()
    return n


def ac_dc_meshed_stochastic() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.set_scenarios({"low": 0.3, "high": 0.7})
    p_set = n.c.loads.dynamic.p_set
    p_set.loc[:, "high"] = (p_set.loc[:, "high"] * 1.2).to_numpy()
    n.optimize()
    return n


def ac_dc_meshed_snapshot_subset() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.optimize(n.snapshots[3:7])
    return n


def ac_dc_meshed_inactive_unit() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.c.generators.static.loc["Frankfurt Wind", "active"] = False
    n.optimize()
    return n


def storage_hvdc() -> pypsa.Network:
    n = pypsa.examples.storage_hvdc()
    n.optimize()
    return n


def storage_hvdc_operational_limit() -> pypsa.Network:
    n = pypsa.examples.storage_hvdc()
    n.remove("GlobalConstraint", n.c.global_constraints.static.index)
    n.add(
        "GlobalConstraint",
        "battery_limit",
        type="operational_limit",
        carrier_attribute="battery",
        constant=5_000,
    )
    n.c.storage_units.static["state_of_charge_initial"] = 1_000
    n.c.storage_units.static.p_nom_extendable = True
    n.c.storage_units.static.cyclic_state_of_charge = False
    n.optimize()
    return n


def scigrid_de() -> pypsa.Network:
    n = scigrid_de_network()
    n.optimize(n.snapshots[:4])
    return n


def scigrid_de_security_constrained() -> pypsa.Network:
    n = scigrid_de_network()
    outages = n.c.lines.static.index[:2]
    n.optimize.optimize_security_constrained(n.snapshots[0], branch_outages=outages)
    return n


def scigrid_de_transmission_losses() -> pypsa.Network:
    n = scigrid_de_network()
    n.c.lines.static.s_max_pu = 0.7
    losses = {"mode": "tangents", "segments": 2}
    n.optimize(n.snapshots[0], transmission_losses=losses)
    return n


def model_energy() -> pypsa.Network:
    n = pypsa.examples.model_energy()
    n.optimize(n.snapshots[:240])
    return n


def stochastic_network() -> pypsa.Network:
    n = pypsa.examples.stochastic_network()
    n.optimize(n.snapshots[:240])
    return n


def multi_period() -> pypsa.Network:
    n = multi_period_network()
    n.optimize(multi_investment_periods=True)
    return n


def multi_period_expansion_limits() -> pypsa.Network:
    n = multi_period_network()
    n.add(
        "GlobalConstraint",
        "line_volume",
        type="transmission_volume_expansion_limit",
        constant=150,
        sense="<=",
        carrier_attribute="AC",
    )
    n.add(
        "GlobalConstraint",
        "line_cost",
        type="transmission_expansion_cost_limit",
        constant=4_000,
        sense="==",
        carrier_attribute="AC",
        investment_period=2030,
    )
    n.add(
        "GlobalConstraint",
        "generator_capacity",
        type="tech_capacity_expansion_limit",
        constant=300,
        sense="==",
        carrier_attribute="gencarrier",
        investment_period=2020,
    )
    n.optimize(multi_investment_periods=True)
    return n


def multi_period_growth_limit() -> pypsa.Network:
    n = multi_period_network()
    n.add("Generator", "backup", bus=1, p_nom=500, marginal_cost=1_000)
    n.c.carriers.static.at["gencarrier", "max_growth"] = 100
    n.c.carriers.static.at["gencarrier", "max_relative_growth"] = 0.5
    n.optimize(multi_investment_periods=True)
    return n


def multi_period_storage_primary_energy() -> pypsa.Network:
    n = multi_period_network(storage=True)
    n.add("Carrier", "emitting_carrier", co2_emissions=100)
    storage_units = n.c.storage_units.static
    storage_units["state_of_charge_initial"] = 200
    storage_units["cyclic_state_of_charge"] = False
    storage_units["carrier"] = "emitting_carrier"
    n.add("GlobalConstraint", "co2limit", type="primary_energy", constant=3_000)
    n.optimize(multi_investment_periods=True)
    return n


def multi_period_storage_stochastic() -> pypsa.Network:
    n = multi_period_network(storage=True, scenarios=True)
    n.optimize(multi_investment_periods=True)
    return n


def modular_cost_multi_period() -> pypsa.Network:
    n = multi_period_network()
    n.investment_period_weightings["objective"] = [1.0, 0.7, 0.5, 0.3]
    n.add("Carrier", "DC")
    n.add(
        "Link",
        "dc",
        bus0=1,
        bus1=2,
        carrier="DC",
        p_min_pu=-1,
        p_nom_extendable=True,
        p_nom_mod=20,
        build_mode="modular",
        capital_cost=10,
        build_cost=100,
        build_year=2020,
        lifetime=40,
    )
    n.add(
        "Generator",
        "nuclear",
        bus=2,
        carrier="gencarrier",
        p_nom_extendable=True,
        p_nom_mod=50,
        build_mode="modular",
        marginal_cost=0.5,
        capital_cost=60,
        build_cost=500,
        build_year=2020,
        lifetime=30,
    )
    n.add(
        "GlobalConstraint",
        "transmission_cost",
        type="transmission_expansion_cost_limit",
        constant=2_000,
        sense="<=",
        carrier_attribute="AC, DC",
    )
    n.optimize(multi_investment_periods=True, solver_options=EXACT_MILP)
    return n


def unit_commitment() -> pypsa.Network:
    n = single_bus_network(6, [4000, 6000, 5000, 800, 3000, 7000])
    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_min_pu=0.3,
        marginal_cost=20,
        p_nom=10000,
        min_up_time=3,
        min_down_time=2,
        start_up_cost=5000,
        shut_down_cost=1000,
        ramp_limit_up=0.5,
        ramp_limit_down=0.5,
        ramp_limit_start_up=0.6,
        ramp_limit_shut_down=0.6,
    )
    n.add(
        "Generator",
        "gas",
        bus="bus",
        committable=True,
        p_min_pu=0.1,
        marginal_cost=70,
        p_nom=5000,
        up_time_before=0,
        min_up_time=2,
        start_up_cost=500,
    )
    n.add("Generator", "peak", bus="bus", marginal_cost=500, p_nom=10000)
    n.optimize(solver_options=EXACT_MILP)
    return n


def unit_commitment_link() -> pypsa.Network:
    n = pypsa.Network(snapshots=range(4))
    n.add("Bus", ["gas", "electricity"])
    n.add("Generator", "gas", bus="gas", marginal_cost=10, p_nom=20000)
    n.add(
        "Link",
        "OCGT",
        bus0="gas",
        bus1="electricity",
        committable=True,
        p_min_pu=0.1,
        efficiency=0.5,
        up_time_before=0,
        min_up_time=3,
        start_up_cost=3333,
        p_nom=12000,
    )
    n.add("Generator", "wind", bus="electricity", p_nom=800)
    n.add("Load", "load", bus="electricity", p_set=[4000, 6000, 800, 5000])
    n.optimize(solver_options=EXACT_MILP)
    return n


def committable_extendable_network() -> pypsa.Network:
    n = single_bus_network(4, [75, 30, 75, 0])
    n.add(
        "Generator",
        "flex",
        bus="bus",
        committable=True,
        p_nom_extendable=True,
        p_min_pu=0.4,
        p_nom_max=100.0,
        marginal_cost=40.0,
        capital_cost=100.0,
        start_up_cost=50.0,
    )
    n.add(
        "Generator",
        "peak",
        bus="bus",
        p_nom_extendable=True,
        p_nom_max=100.0,
        marginal_cost=120.0,
        capital_cost=50.0,
    )
    return n


def unit_commitment_extendable() -> pypsa.Network:
    n = committable_extendable_network()
    n.optimize(solver_options=EXACT_MILP)
    return n


def unit_commitment_extendable_linearized() -> pypsa.Network:
    n = committable_extendable_network()
    n.optimize(linearized_unit_commitment=True)
    return n


def unit_commitment_linearized() -> pypsa.Network:
    load = np.repeat([500.0, 600.0, 800.0, 1000.0, 700.0, 600.0], [5, 5, 5, 5, 10, 10])
    n = single_bus_network(40, list(load))
    for i in range(40):
        rng = np.random.default_rng(i + 1)
        unit: dict[str, Any] = {
            "p_min_pu": rng.integers(1, 5) / 10,
            "marginal_cost": rng.integers(1, 11) * 10,
            "min_up_time": rng.integers(0, 6),
            "min_down_time": rng.integers(0, 6),
            "p_nom": rng.integers(1, 10) * 5,
            "start_up_cost": rng.integers(1, 5) * 100,
        }
        shut_down_cost = rng.integers(1, 5) * 100 if i >= 20 else unit["start_up_cost"]
        n.add(
            "Generator",
            f"{i}",
            bus="bus",
            committable=True,
            up_time_before=0,
            shut_down_cost=shut_down_cost,
            **unit,
        )
    n.optimize(linearized_unit_commitment=True)
    return n


def ramp_costs() -> pypsa.Network:
    n = single_bus_network(4, [80, 150, 60, 150])
    n.add(
        "Generator",
        "cheap",
        bus="bus",
        p_nom=100,
        marginal_cost=10,
        ramp_up_cost=5,
        ramp_down_cost=1,
        p_init=100,
    )
    n.add(
        "Generator",
        "coal",
        bus="bus",
        committable=True,
        p_nom=100,
        p_min_pu=0.2,
        marginal_cost=20,
        ramp_up_cost=3,
        ramp_down_cost=2,
    )
    n.add("Generator", "peak", bus="bus", p_nom=200, marginal_cost=50)
    n.optimize(solver_options=EXACT_MILP)
    return n


def status_max() -> pypsa.Network:
    n = single_bus_network(4, [250, 250, 250, 250])
    n.add(
        "Generator",
        "fleet",
        bus="bus",
        p_nom=300,
        p_nom_mod=100,
        build_mode="modular",
        committable=True,
        up_time_before=0,
        p_min_pu=0.3,
        marginal_cost=10,
        stand_by_cost=50,
        status_max=[np.nan, 1, 2, 0],
    )
    n.add("Generator", "peak", bus="bus", p_nom=300, marginal_cost=100)
    n.optimize(solver_options=EXACT_MILP)
    return n


def ramp_limits_time_varying_start_up() -> pypsa.Network:
    n = single_bus_network(9, [100] * 9)
    n.add(
        "Generator",
        "base",
        bus="bus",
        p_nom=100,
        committable=True,
        p_min_pu=0.3,
        ramp_limit_up=1,
        ramp_limit_down=1,
        start_up_cost=10,
        shut_down_cost=10,
        marginal_cost=[100, 100, 400, 400, 400, 100, 100, 100, 100],
    )
    n.add("Generator", "peak", bus="bus", p_nom=100, marginal_cost=150)
    dynamic = n.c.generators.dynamic
    dynamic.ramp_limit_start_up["base"] = [1, 1, 1, 1, 1, 0.3, 1, 1, 1]
    dynamic.ramp_limit_shut_down["base"] = [1, 1, 0.4, 1, 1, 1, 1, 1, 1]
    n.optimize(solver_options=EXACT_MILP)
    return n


def piecewise_costs() -> pypsa.Network:
    n = single_bus_network(2, [80, 230])
    n.add("Generator", "flat", bus="bus", p_nom=100, marginal_cost=50)
    n.add(
        "Generator",
        "curve",
        bus="bus",
        p_nom=100,
        marginal_cost={0.0: 0.0, 0.1: 60.0, 0.5: 35.0, 1.0: 100.0},
    )
    n.add(
        "Generator",
        "build",
        bus="bus",
        p_nom_extendable=True,
        p_nom_max=100,
        marginal_cost=10,
        capital_cost=pd.DataFrame(
            {"p_nom": [0.0, 10, 50, 100.0], "capital_cost": [0.0, 1, 1.5, 2.0]}
        ),
    )
    n.optimize(solver_options=EXACT_MILP)
    return n


def modular_build_cost() -> pypsa.Network:
    n = single_bus_network(3, [100, 200, 150])
    n.add("Generator", "backup", bus="bus", p_nom=1000, marginal_cost=100)
    n.add(
        "Generator",
        "gas",
        bus="bus",
        p_nom_extendable=True,
        p_nom_max=500,
        p_nom_mod=60,
        build_mode="modular",
        marginal_cost=10,
        capital_cost=10,
        build_cost=500,
    )
    n.add(
        "Generator",
        "chp",
        bus="bus",
        p_nom_extendable=True,
        p_nom_max=120,
        p_nom_mod=40,
        build_mode="modular",
        marginal_cost=5,
        build_cost_overnight=2e6,
        discount_rate=0.07,
        lifetime=25,
    )
    n.optimize(solver_options=EXACT_MILP)
    return n


def semi_continuous() -> pypsa.Network:
    n = single_bus_network(3, [100, 300, 100])
    n.add("Generator", "backup", bus="bus", p_nom=1000, marginal_cost=100)
    n.add(
        "Generator",
        "gas",
        bus="bus",
        p_nom_extendable=True,
        p_nom_min=50,
        p_nom_max=500,
        build_mode="semi_continuous",
        marginal_cost=10,
        capital_cost=50,
        build_cost=500,
    )
    n.add(
        "Generator",
        "peaker",
        bus="bus",
        p_nom_extendable=True,
        p_nom_min=20,
        p_nom_max=500,
        build_mode="semi_continuous",
        committable=True,
        p_min_pu=0.5,
        status=0,
        up_time_before=0,
        marginal_cost=30,
        capital_cost=1,
        build_cost=100,
    )
    n.optimize(solver_options=EXACT_MILP)
    return n


def multiport_process() -> pypsa.Network:
    n = pypsa.Network(snapshots=range(3))
    n.add("Carrier", ["AC", "H2", "heat", "electrolyser"])
    n.add("Bus", ["elec", "h2", "heat"], carrier=["AC", "H2", "heat"])
    n.add("Generator", "gen", bus="elec", carrier="AC", p_nom=200, marginal_cost=10)
    n.add(
        "Process",
        "electrolyser",
        bus0="elec",
        bus1="h2",
        bus2="heat",
        carrier="electrolyser",
        rate0=-1,
        rate1=0.7,
        rate2=0.2,
        p_nom_extendable=True,
        capital_cost=5,
    )
    n.add("Load", "h2_load", bus="h2", carrier="H2", p_set=[50, 60, 40])
    n.add("Load", "heat_load", bus="heat", carrier="heat", p_set=5)
    n.add("Generator", "heat_sink", bus="heat", carrier="heat", p_nom=100, sign=-1)
    n.optimize()
    return n


CASES: dict[str, Callable[[], pypsa.Network]] = {
    case.__name__: case
    for case in [
        ac_dc_meshed,
        ac_dc_meshed_operational_limit,
        ac_dc_meshed_stochastic,
        ac_dc_meshed_snapshot_subset,
        ac_dc_meshed_inactive_unit,
        storage_hvdc,
        storage_hvdc_operational_limit,
        scigrid_de,
        scigrid_de_security_constrained,
        scigrid_de_transmission_losses,
        model_energy,
        stochastic_network,
        multi_period,
        multi_period_expansion_limits,
        multi_period_growth_limit,
        multi_period_storage_primary_energy,
        multi_period_storage_stochastic,
        modular_cost_multi_period,
        unit_commitment,
        unit_commitment_link,
        unit_commitment_extendable,
        unit_commitment_extendable_linearized,
        unit_commitment_linearized,
        ramp_costs,
        status_max,
        ramp_limits_time_varying_start_up,
        piecewise_costs,
        modular_build_cost,
        semi_continuous,
        multiport_process,
    ]
}
