# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""A minimal PyPSA -> Open Grid Schemas writer, for the round-trip tests only.

It writes what the comparison networks hold: a `system.json` with the
operational components and a `portfolio.json` with the candidate
technologies and the CO2 cap, each with an HDF5 sidecar of its series.
Extendable assets become technologies; one whose existing capacity binds as
its floor (`0 < p_nom <= p_nom_min`) also gets an existing device. Values OGS
has no field for go to `ext` under `pypsa_*` keys.
"""

from __future__ import annotations

import json
import math
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import pypsa

VERSION = "0.5.0"
FINANCE = {  # zero WACC over one year: the annuity is 1, costs are already annual
    "capital_recovery_period": 1,
    "technology_base_year": 2030,
    "debt_fraction": 0.0,
    "debt_rate": 0.0,
    "return_on_equity": 0.0,
    "tax_rate": 0.0,
    "discount_rate": 0.0,
    "inflation_rate": 0.0,
    "interest_rate": 0.0,
}
PRIME_MOVER = {
    "wind": ("WT", None),
    "solar": ("PVe", None),
    "gas": ("CC", "NATURAL_GAS"),
}


def linear(prop: float, const: float = 0.0) -> dict:
    """Return a linear input-output value curve."""
    return {
        "curve_type": "INPUT_OUTPUT",
        "function_data": {
            "function_type": "LINEAR",
            "proportional_term": float(prop),
            "constant_term": float(const),
        },
    }


def cost_curve(mc: float) -> dict:
    """Return a cost curve in currency per MWh."""
    return {
        "variable_cost_type": "COST",
        "power_units": "NATURAL_UNITS",
        "value_curve": linear(mc),
        "vom_cost": linear(0.0),
    }


def fuel_curve(mc: float, efficiency: float) -> dict:
    """Return a fuel curve in GJ whose heat rate and price give the marginal cost and efficiency."""
    return {
        "variable_cost_type": "FUEL",
        "power_units": "NATURAL_UNITS",
        "fuel_units": "GJ",
        "value_curve": linear(3.6 / efficiency),
        "fuel_cost": mc * efficiency / 3.6,
        "vom_cost": linear(0.0),
    }


def finite(v: float) -> float | None:
    """Return a value, or None where JSON cannot hold it."""
    return None if v is None or not math.isfinite(v) else float(v)


def limits(lo: float, hi: float) -> dict:
    """Return a min-max pair, without an infinite bound."""
    return {
        k: v for k, v in (("min", finite(lo)), ("max", finite(hi))) if v is not None
    }


class Writer:
    """Write a network as a system document and a portfolio document."""

    def __init__(self, n: pypsa.Network) -> None:
        """Take the network to write."""
        self.n = n
        self.ids = count(1)
        self.system: dict[str, Any] = self._doc("SystemDocument")
        self.portfolio: dict[str, Any] = self._doc("PortfolioDocument")
        self.series: dict[str, dict[str, np.ndarray]] = {"system": {}, "portfolio": {}}
        self.bus_ids: dict[str, int] = {}
        self.co2 = n.c.carriers.static.get("co2_emissions", pd.Series(dtype=float))

    @staticmethod
    def _doc(kind: str) -> dict:
        doc: dict[str, Any] = {
            "schema_version": VERSION,
            "components": {},
            "supplemental_attributes": [],
            "supplemental_attribute_associations": [],
            "time_series_associations": [],
            "ext": {},
        }
        if kind == "SystemDocument":
            doc |= {
                "plant_associations": [],
                "combined_cycle_associations": [],
                "service_associations": [],
                "time_series_storage_file": "system.h5",
            }
        else:
            doc |= {
                "aggregation": "Area",
                "requirements_associations": [],
                "base_system_file": "system.json",
                "time_series_storage_file": "portfolio.h5",
            }
        return doc

    # -- helpers -------------------------------------------------------------

    def add(self, doc: dict, t: str, row: dict, ext: dict | None = None) -> dict:
        """Add a component with a fresh id; `ext` keys go to the document's `ext`."""
        row = {"id": next(self.ids), **row}
        doc["components"].setdefault(t, []).append(row)
        if ext:
            doc["ext"][str(row["id"])] = ext
        return row

    def attribute(
        self, doc: dict, owner: dict, owner_type: str, t: str, attr: dict
    ) -> None:
        """Attach a supplemental attribute to a component."""
        attr = {"id": next(self.ids), **attr}
        doc["supplemental_attributes"].append(attr)
        doc["supplemental_attribute_associations"].append(
            {
                "component_id": owner["id"],
                "component_type": owner_type,
                "attribute_id": attr["id"],
                "attribute_type": t,
            }
        )

    def ts(
        self,
        doc: str,
        owner: dict,
        owner_type: str,
        field: str,
        values: np.ndarray,
        unit_system: str | None = None,
        per_unit_of: str | None = None,
        units: str | None = None,
    ) -> None:
        """Attach a single time series of a field; its values go to the document's sidecar."""
        sn = self.n.snapshots
        hours = float(self.n.snapshot_weightings.objective.iloc[0])
        uri = f"/ts/{owner['id']}/{field}"
        self.series[doc][uri] = np.asarray(values, dtype=float)
        a = {
            "association_id": next(self.ids),
            "owner_id": owner["id"],
            "owner_type": owner_type,
            "owner_category": "Component",
            "time_series_type": "SingleTimeSeries",
            "name": field,
            "component_field": field,
            "features": {},
            "uri": uri,
            "element_type": "f64",
            "element_shape": [],
            "array_shape": [len(sn)],
            "initial_timestamp": pd.Timestamp(sn[0]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "resolution": pd.Timedelta(hours=hours)
            .isoformat()
            .replace("P0DT", "PT")
            .replace("0M0S", "")
            .replace("0S", ""),
            "length": len(sn),
        }
        a |= {
            k: v
            for k, v in (
                ("unit_system", unit_system),
                ("per_unit_of", per_unit_of),
                ("units", units),
            )
            if v
        }
        (self.system if doc == "system" else self.portfolio)[
            "time_series_associations"
        ].append(a)

    def dynamic(self, c: str, attr: str, name: str) -> np.ndarray | None:
        """Return the series of an attribute, or None if it is static."""
        df = self.n.c[c].dynamic.get(attr)
        if df is not None and name in df:
            return df[name].to_numpy()
        return None

    def codes(self, carrier: str) -> dict:
        """Return the prime mover and fuel of a carrier."""
        pm, fuel = PRIME_MOVER.get(carrier, ("OT", "OTHER"))
        return {"prime_mover_type": pm, **({"fuel": fuel} if fuel else {})}

    # -- types -----------------------------------------------------------------

    def write_buses(self) -> None:
        """Write one area, each bus in it, AC or DC by carrier."""
        self.area = self.add(
            self.system,
            "Area",
            {"name": "all", "base_power": 100.0, "power_units": "NATURAL_UNITS"},
        )
        for i, (name, b) in enumerate(self.n.c.buses.static.iterrows(), 1):
            t = "DCBus" if b.carrier == "DC" else "ACBus"
            row = {
                "name": name,
                "available": True,
                "number": i,
                "base_voltage": float(b.v_nom),
                "area": self.area["id"],
            }
            if t == "ACBus":
                row["bustype"] = "PQ"
            self.bus_ids[name] = self.add(self.system, t, row)["id"]

    def write_loads(self) -> None:
        """Write each load, its demand series as `max_active_power` in MW."""
        for name, ld in self.n.c.loads.static.iterrows():
            p = self.dynamic("Load", "p_set", name)
            static = float(ld.p_set)
            row = self.add(
                self.system,
                "PowerLoad",
                {
                    "name": name,
                    "available": True,
                    "bus": self.bus_ids[ld.bus],
                    "active_power": static,
                    "reactive_power": 0.0,
                    "base_power": 100.0,
                    "power_units": "NATURAL_UNITS",
                    "max_active_power": float(p.max()) if p is not None else static,
                    "max_reactive_power": 0.0,
                },
            )
            if p is not None:
                self.ts(
                    "system",
                    row,
                    "PowerLoad",
                    "max_active_power",
                    p,
                    unit_system="NATURAL_UNITS",
                    units="MW",
                )

    def generator_device(self, name: str, g: pd.Series) -> dict:
        """Write a generator as a thermal or renewable unit of the system."""
        pmax = self.dynamic("Generator", "p_max_pu", name)
        rating = float(g.p_nom) or 1.0
        common = {
            "name": name,
            "available": True,
            "bus": self.bus_ids[g.bus],
            "active_power_setpoint": 0.0,
            "reactive_power_setpoint": 0.0,
            "rating": rating,
            "base_power": rating,
            "power_units": "NATURAL_UNITS",
        }
        if pmax is not None:
            row = self.add(
                self.system,
                "RenewableDispatch",
                common
                | self.codes(g.carrier)
                | {
                    "power_factor": 1.0,
                    "operation_cost": {
                        "cost_type": "RENEWABLE",
                        "variable_operation_cost": cost_curve(g.marginal_cost),
                    },
                },
            )
            row.pop("fuel", None)
            self.ts(
                "system",
                row,
                "RenewableDispatch",
                "max_active_power",
                pmax,
                unit_system="COMPONENT_BASE",
                per_unit_of="rating",
            )
            return row
        row = self.add(
            self.system,
            "ThermalStandard",
            common
            | self.codes(g.carrier)
            | {
                "status": "ONLINE",
                "active_power_limits": {
                    "min": g.p_min_pu * rating,
                    "max": g.p_max_pu * rating,
                },
                "operation_cost": {
                    "cost_type": "THERMAL",
                    "fixed": 0.0,
                    "start_up": 0.0,
                    "shut_down": 0.0,
                    "variable_operation_cost": fuel_curve(
                        g.marginal_cost, g.efficiency
                    ),
                },
            },
        )
        self.emissions(self.system, row, "ThermalStandard", g)
        return row

    def emissions(self, doc: dict, row: dict, t: str, g: pd.Series) -> None:
        """Attach the CO2 emissions of a generator's fuel, per GJ of fuel input."""
        co2 = float(self.co2.get(g.carrier, 0.0) or 0.0)
        if co2:
            self.attribute(
                doc,
                row,
                t,
                "EmissionsData",
                {
                    "name": f"{row['name']} CO2",
                    "pollutant": "CO2",
                    "basis": "FUEL_INPUT",
                    "emission_rate": linear(co2 / 3.6),
                    "mass_unit": "METRIC_TON",
                    "energy_unit": "GJ",
                },
            )

    def write_generators(self) -> None:
        """Write fixed generators as units and extendable ones as supply technologies."""
        for name, g in self.n.c.generators.static.iterrows():
            if not g.p_nom_extendable:
                self.generator_device(name, g)
                continue
            pmax = self.dynamic("Generator", "p_max_pu", name)
            renewable = pmax is not None
            cost = (
                {
                    "cost_type": "RENEWABLE",
                    "variable_operation_cost": cost_curve(g.marginal_cost),
                }
                if renewable
                else {
                    "cost_type": "THERMAL",
                    "fixed": 0.0,
                    "start_up": 0.0,
                    "shut_down": 0.0,
                    "variable_operation_cost": fuel_curve(
                        g.marginal_cost, g.efficiency
                    ),
                }
            )
            codes = self.codes(g.carrier)
            ext = (
                {"pypsa_p_max_pu": float(g.p_max_pu)}
                if pmax is None and g.p_max_pu != 1
                else None
            )
            tech = self.add(
                self.portfolio,
                "SupplyTechnology",
                {
                    "name": name,
                    "available": True,
                    "power_systems_type": "RenewableDispatch"
                    if renewable
                    else "ThermalStandard",
                    "region": [self.bus_ids[g.bus]],
                    "prime_mover_type": codes["prime_mover_type"],
                    "fuel": [codes["fuel"]] if "fuel" in codes else [],
                    "capacity_limits": limits(g.p_nom_min, g.p_nom_max),
                    "capital_costs": {
                        "capital_cost": linear(g.capital_cost),
                        "interconnection_cost": 0.0,
                    },
                    "operation_costs": cost,
                    "financial_data": FINANCE,
                    "min_generation_fraction": float(g.p_min_pu),
                },
                ext,
            )
            self.emissions(self.portfolio, tech, "SupplyTechnology", g)
            if pmax is not None:
                self.ts(
                    "portfolio",
                    tech,
                    "SupplyTechnology",
                    "max_active_power",
                    pmax,
                    units="1",
                )
            if 0 < g.p_nom <= g.p_nom_min:
                device = self.generator_device(name, g)
                self.attribute(
                    self.portfolio,
                    tech,
                    "SupplyTechnology",
                    "ExistingDevices",
                    {"existing_devices": [device["name"]]},
                )

    def arc(self, bus0: str, bus1: str) -> int:
        """Write the arc between two buses."""
        return self.add(
            self.system,
            "Arc",
            {"from_id": self.bus_ids[bus0], "to_id": self.bus_ids[bus1]},
        )["id"]

    def write_lines(self) -> None:
        """Write fixed lines with per-unit impedance on 100 MVA, extendable ones as AC transport technologies."""
        buses = self.n.c.buses.static
        for name, ln in self.n.c.lines.static.iterrows():
            if ln.s_nom_extendable:
                self.add(
                    self.portfolio,
                    "NodalACTransportTechnology",
                    {
                        "name": name,
                        "available": True,
                        "power_systems_type": "Line",
                        "start_node": self.bus_ids[ln.bus0],
                        "end_node": self.bus_ids[ln.bus1],
                        "reactance": float(ln.x),
                        "resistance": float(ln.r),
                        "capacity_limits": limits(ln.s_nom_min, ln.s_nom_max),
                        "capital_costs": {
                            "capital_cost": linear(ln.capital_cost),
                            "interconnection_cost": 0.0,
                        },
                        "financial_data": FINANCE,
                    },
                )
                continue
            z = buses.at[ln.bus0, "v_nom"] ** 2 / 100.0
            dc = (
                buses.at[ln.bus0, "carrier"] == "DC"
                and buses.at[ln.bus1, "carrier"] == "DC"
            )
            if dc:
                self.add(
                    self.system,
                    "TModelHVDCLine",
                    {
                        "name": name,
                        "available": True,
                        "arc": self.arc(ln.bus0, ln.bus1),
                        "r": float(ln.r),
                        "base_current": 1.0,
                        "l": 0.0,
                        "c": 0.0,
                        "operational_flow_limit": {
                            "from_to_min": 0.0,
                            "from_to_max": float(ln.s_nom),
                            "to_from_min": 0.0,
                            "to_from_max": float(ln.s_nom),
                        },
                    },
                )
                continue
            self.add(
                self.system,
                "Line",
                {
                    "name": name,
                    "available": True,
                    "arc": self.arc(ln.bus0, ln.bus1),
                    "r": ln.r / z,
                    "x": ln.x / z,
                    "b": {"from": 0.0, "to": 0.0},
                    "parameter_units": "COMPONENT_BASE",
                    "base_power": 100.0,
                    "power_units": "NATURAL_UNITS",
                    "rating": float(ln.s_nom),
                    "angle_limits": {"min": -1.5708, "max": 1.5708},
                },
            )

    def write_links(self) -> None:
        """Write fixed links as HVDC lines, extendable ones as HVDC transport technologies."""
        for name, lk in self.n.c.links.static.iterrows():
            loss = linear(1 - lk.efficiency)
            if lk.p_nom_extendable:
                ext = {
                    k: float(v)
                    for k, v, d in (
                        ("pypsa_p_min_pu", lk.p_min_pu, -1.0),
                        ("pypsa_p_max_pu", lk.p_max_pu, 1.0),
                    )
                    if v != d
                }
                self.add(
                    self.portfolio,
                    "NodalHVDCTransportTechnology",
                    {
                        "name": name,
                        "available": True,
                        "power_systems_type": "TwoTerminalGenericHVDCLine",
                        "start_node": self.bus_ids[lk.bus0],
                        "end_node": self.bus_ids[lk.bus1],
                        "capacity_limits": limits(lk.p_nom_min, lk.p_nom_max),
                        "line_loss": loss,
                        "capital_costs": {
                            "capital_cost": linear(lk.capital_cost),
                            "interconnection_cost": 0.0,
                        },
                        "financial_data": FINANCE,
                    },
                    ext or None,
                )
                continue
            p = float(lk.p_nom)
            self.add(
                self.system,
                "TwoTerminalGenericHVDCLine",
                {
                    "name": name,
                    "available": True,
                    "arc": self.arc(lk.bus0, lk.bus1),
                    "active_power_setpoint": 0.0,
                    "rating": p,
                    "base_power": p,
                    "power_units": "NATURAL_UNITS",
                    "operational_flow_limit": {
                        "from_to_min": 0.0,
                        "from_to_max": lk.p_max_pu * p,
                        "to_from_min": 0.0,
                        "to_from_max": -lk.p_min_pu * p,
                    },
                    "loss": {"power_units": "NATURAL_UNITS", "value_curve": loss},
                    "reactive_power_limits_from": {"min": 0.0, "max": 0.0},
                    "reactive_power_limits_to": {"min": 0.0, "max": 0.0},
                },
            )

    def write_storage(self) -> None:
        """Write fixed storage units as reservoir storage, extendable ones as storage technologies."""
        dyn = self.n.c.storage_units.dynamic
        for attr in ("inflow", "state_of_charge_set"):
            df = dyn.get(attr)
            if df is not None and not df.empty and df.fillna(0).abs().to_numpy().any():
                msg = f"The writer does not write the storage unit series {attr}."
                raise NotImplementedError(msg)
        for name, su in self.n.c.storage_units.static.iterrows():
            ext = {"pypsa_cyclic": True} if su.cyclic_state_of_charge else None
            cost = {
                "cost_type": "STORAGE",
                "fixed": 0.0,
                "start_up": 0.0,
                "shut_down": 0.0,
                "discharge_variable_cost": cost_curve(su.marginal_cost),
            }
            if su.p_nom_extendable:
                hours = float(su.max_hours) * 60
                self.add(
                    self.portfolio,
                    "StorageTechnology",
                    {
                        "name": name,
                        "available": True,
                        "power_systems_type": "EnergyReservoirStorage",
                        "region": [self.bus_ids[su.bus]],
                        "storage_tech": "LIB",
                        "efficiency": {
                            "in": su.efficiency_store,
                            "out": su.efficiency_dispatch,
                        },
                        "duration_limits": {"min": hours, "max": hours},
                        "losses": float(su.standing_loss),
                        "capacity_limits_charge": limits(su.p_nom_min, su.p_nom_max),
                        "capital_costs": {
                            "charge_capital_cost": linear(su.capital_cost),
                            "discharge_capital_cost": linear(0.0),
                            "energy_capital_cost": linear(0.0),
                            "interconnection_cost": 0.0,
                        },
                        "operation_costs": cost,
                        "financial_data": FINANCE,
                    },
                    ext,
                )
                continue
            p, e = float(su.p_nom), float(su.p_nom * su.max_hours)
            self.add(
                self.system,
                "EnergyReservoirStorage",
                {
                    "name": name,
                    "available": True,
                    "bus": self.bus_ids[su.bus],
                    "prime_mover_type": "BA",
                    "storage_technology_type": "LIB",
                    "storage_capacity": e,
                    "energy_units": "MWH",
                    "storage_level_limits": {"min": 0.0, "max": 1.0},
                    "initial_storage_capacity_level": su.state_of_charge_initial / e
                    if e
                    else 0.0,
                    "rating": p,
                    "active_power_setpoint": 0.0,
                    "reactive_power_setpoint": 0.0,
                    "input_active_power_limits": {"min": 0.0, "max": -su.p_min_pu * p},
                    "output_active_power_limits": {"min": 0.0, "max": su.p_max_pu * p},
                    "efficiency": {
                        "in": su.efficiency_store,
                        "out": su.efficiency_dispatch,
                    },
                    "self_discharge": su.standing_loss / 60,
                    "base_power": p,
                    "power_units": "NATURAL_UNITS",
                    "operation_cost": cost,
                },
                ext,
            )

    def write_caps(self) -> None:
        """Write a CO2 limit on primary energy as a carbon cap on the area."""
        for name, gc in self.n.c.global_constraints.static.iterrows():
            if gc.type != "primary_energy" or gc.carrier_attribute != "co2_emissions":
                msg = f"The writer reads CO2 limits only, not {name}."
                raise NotImplementedError(msg)
            cap = self.add(
                self.portfolio,
                "CarbonCaps",
                {"name": name, "available": True, "max_mtons": gc.constant / 1e6},
            )
            self.portfolio["requirements_associations"].append(
                {"requirement_id": cap["id"], "entity_id": self.area["id"]}
            )

    # -- writing ---------------------------------------------------------------

    def write(self, directory: str | Path) -> Path:
        """Write both documents and their sidecars; return the portfolio's path."""
        for check in ("Transformer", "Store", "ShuntImpedance"):
            if not self.n.c[check].static.empty:
                msg = f"The writer does not write {check}."
                raise NotImplementedError(msg)
        self.write_buses()
        self.write_loads()
        self.write_generators()
        self.write_lines()
        self.write_links()
        self.write_storage()
        self.write_caps()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, doc in (("system", self.system), ("portfolio", self.portfolio)):
            doc["components"] = dict(sorted(doc["components"].items()))
            (directory / f"{name}.json").write_text(json.dumps(doc, indent=1))
            with h5py.File(directory / f"{name}.h5", "w") as f:
                for uri, values in self.series[name].items():
                    f.create_dataset(uri, data=values)
        return directory / "portfolio.json"


def write_ogs(n: pypsa.Network, directory: str | Path) -> Path:
    """Write a network as OGS documents; return the portfolio's path."""
    return Writer(n).write(directory)
