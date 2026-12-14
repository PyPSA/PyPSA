# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Hooks: what a field map cannot express.

Each hook takes the running `Translation` of one type and sets parameters in
`tr.out`, one value per row. A hook reads fields through `tr.value` and
`tr.walk`, so references and units go through the shared steps, and it lists
the fields it reads in its entry's `reads`, for the report.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from pypsa.composite_lib.ogs.translate import Translation

#: MWh of heat per unit of fuel.
MWH_PER_FUEL = {"GJ": 1 / 3.6, "MMBTU": 0.29307107}
#: GJ per unit of heat.
GJ = {"GJ": 1.0, "MMBTU": 1.055056}
#: Tonnes per mass unit.
TONNES = {"KG": 1e-3, "LB": 0.00045359237, "SHORT_TON": 0.90718474, "METRIC_TON": 1.0}


class HookError(ValueError):
    """Data a hook cannot reduce."""


# -- shared reductions ------------------------------------------------------------


def linear_terms(curve: dict) -> tuple[float, float]:
    """Return (proportional, quadratic) terms of a value curve, per unit of x.

    An input-output curve gives its terms; a piecewise-linear one its mean
    slope; an incremental curve its first marginal value. A shortcut: the
    model takes one marginal cost.
    """
    fd = curve["function_data"]
    kind, ftype = curve.get("curve_type", "INPUT_OUTPUT"), fd["function_type"]
    if kind in ("INPUT_OUTPUT", "TIME_SERIES_INPUT_OUTPUT"):
        if ftype == "LINEAR":
            return fd["proportional_term"], 0.0
        if ftype == "QUADRATIC":
            return fd["proportional_term"], fd["quadratic_term"]
        if ftype == "PIECEWISE_LINEAR":
            p = fd["points"]
            return (p[-1]["y"] - p[0]["y"]) / ((p[-1]["x"] - p[0]["x"]) or 1.0), 0.0
    if kind == "INCREMENTAL":
        if ftype == "LINEAR":
            return fd["constant_term"], fd["proportional_term"] / 2
        if ftype == "PIECEWISE_STEP":
            return fd["y_coords"][0], 0.0
    msg = f"Cannot reduce a {kind} curve with {ftype} data to a marginal cost."
    raise HookError(msg)


def reduce_cost(cost: dict | None, base_power: float | None) -> dict[str, float | None]:
    """Reduce a CostCurve or FuelCurve to a marginal cost, its quadratic term and, for fuel, the efficiency."""
    if not cost:
        return {
            "marginal_cost": 0.0,
            "marginal_cost_quadratic": 0.0,
            "efficiency": None,
        }
    prop, quad = linear_terms(cost["value_curve"])
    vom = linear_terms(
        cost.get("vom_cost")
        or {
            "function_data": {
                "function_type": "LINEAR",
                "proportional_term": 0,
                "constant_term": 0,
            }
        }
    )[0]
    if cost.get("power_units") == "COMPONENT_BASE":
        if not base_power:
            msg = "A cost curve per unit needs the component's base_power."
            raise HookError(msg)
        prop, quad, vom = prop / base_power, quad / base_power**2, vom / base_power
    efficiency = None
    if cost.get("variable_cost_type") == "FUEL":
        price = cost.get("fuel_cost") or 0.0
        efficiency = 1 / (prop * MWH_PER_FUEL[cost["fuel_units"]]) if prop else None
        prop, quad = prop * price, quad * price
    return {
        "marginal_cost": prop + vom,
        "marginal_cost_quadratic": quad,
        "efficiency": efficiency,
    }


def co2_rate(tr: Translation, row: dict, cost: dict | None) -> float:
    """Return the CO2 a unit emits per MWh of output, from its EmissionsData and heat rate."""
    total = 0.0
    for e in tr.attributes(row, "EmissionsData"):
        if e.get("pollutant") not in ("CO2", "CO2E") or not e.get("available", True):
            continue
        rate = linear_terms(e["emission_rate"])[0] * TONNES[e.get("mass_unit", "KG")]
        rate *= e.get("gwp", 1.0) if e["pollutant"] == "CO2E" else 1.0
        if e["basis"] == "POWER_OUTPUT":
            total += rate
        elif cost and cost.get("variable_cost_type") == "FUEL":
            heat_rate = linear_terms(cost["value_curve"])[0]
            if cost.get("power_units") == "COMPONENT_BASE":
                heat_rate /= row["base_power"]
            total += rate * heat_rate * GJ[cost["fuel_units"]] / GJ[e["energy_unit"]]
        else:
            msg = f"{tr.t} {row['id']} gives a CO2 rate per fuel input but no fuel curve to turn it into a rate per output."
            raise HookError(msg)
    return total


def annuity(financial: dict | None, default_years: float) -> float:
    """Return the annuity factor of the financial data: the WACC over the capital recovery period.

    The WACC weighs the debt rate after tax and the return on equity by the
    debt fraction. Costs are not inflated from the technology's base year to
    a model year (a shortcut).
    """
    if not financial:
        return 1.0
    f = financial
    wacc = (
        f["debt_fraction"] * f["debt_rate"] * (1 - f["tax_rate"])
        + (1 - f["debt_fraction"]) * f["return_on_equity"]
    )
    years = f.get("capital_recovery_period") or default_years
    return 1 / years if wacc == 0 else wacc / (1 - (1 + wacc) ** -years)


def capex(curve: dict | None) -> float:
    """Return the cost per MW of a capital cost curve."""
    return linear_terms(curve)[0] if curve else 0.0


def _set(tr: Translation, param: str, values: list) -> None:
    tr.out[param] = values


# -- hooks ------------------------------------------------------------------------


def thermal_cost(tr: Translation) -> None:
    """Reduce the operation cost to a marginal cost, its quadratic term and the efficiency; add the CO2 rate."""
    mc, mq, eff, co2 = [], [], [], []
    for row in tr.rows:
        cost = (row.get("operation_cost") or {}).get("variable_operation_cost")
        r = reduce_cost(cost, row.get("base_power"))
        mc.append(r["marginal_cost"])
        mq.append(r["marginal_cost_quadratic"])
        eff.append(r["efficiency"] or 1.0)
        co2.append(co2_rate(tr, row, cost))
    _set(tr, "marginal_cost", mc)
    _set(tr, "marginal_cost_quadratic", mq)
    _set(tr, "efficiency", eff)
    _set(tr, "co2_rate", co2)


def renewable_cost(tr: Translation) -> None:
    """Reduce the variable cost of a renewable unit to a marginal cost."""
    out = []
    for row in tr.rows:
        cost = (row.get("operation_cost") or {}).get("variable_operation_cost")
        out.append(reduce_cost(cost, row.get("base_power"))["marginal_cost"])
    _set(tr, "marginal_cost", out)


def _storage_cost(row: dict, key: str = "operation_cost") -> float:
    cost = (row.get(key) or {}).get("discharge_variable_cost")
    return reduce_cost(cost, row.get("base_power"))["marginal_cost"] or 0.0


def storage_unit(tr: Translation) -> None:
    """Set the charge limit of a storage unit relative to its output, its initial level in MWh and its cost."""
    p_min, soc, mc = [], [], []
    for row in tr.rows:
        out_max = tr.value(row, "output_active_power_limits.max", "MW")
        in_max = tr.value(row, "input_active_power_limits.max", "MW")
        p_min.append(-in_max / out_max if out_max else 0.0)
        capacity = tr.value(row, "storage_capacity", "MWh")
        soc.append(tr.value(row, "initial_storage_capacity_level") * capacity)
        mc.append(_storage_cost(row))
    _set(tr, "p_min_pu", p_min)
    _set(tr, "state_of_charge_initial", soc)
    _set(tr, "marginal_cost", mc)


def hvdc_link(tr: Translation) -> None:
    """Set the flow limits of an HVDC link relative to its rating, with the reverse one negative, and its efficiency from the loss curve."""
    p_min, p_max, eff = [], [], []
    for row in tr.rows:
        rating = tr.value(row, "rating", "MVA")
        ofl = row.get("operational_flow_limit")
        if ofl and rating:
            base = (
                row.get("base_power")
                if row.get("power_units") == "COMPONENT_BASE"
                else 1.0
            )
            p_max.append(ofl["from_to_max"] * base / rating)
            p_min.append(-ofl["to_from_max"] * base / rating)
        else:
            p_max.append(1.0)
            p_min.append(-1.0)
        loss = row.get("loss")
        eff.append(1 - linear_terms(loss["value_curve"])[0] if loss else 1.0)
    _set(tr, "p_min_pu", p_min)
    _set(tr, "p_max_pu", p_max)
    _set(tr, "efficiency", eff)


def transformer(tr: Translation) -> None:
    """Rebase the circuit's per-unit impedance from its base_power onto the rating, as PyPSA takes it."""
    xs, rs = [], []
    for row in tr.rows:
        _, circuit, _, _, _ = tr.walk(row, "circuit.x")
        s_nom = tr.value(row, "circuit.rating", "MVA")
        if circuit.get("parameter_units", "COMPONENT_BASE") != "COMPONENT_BASE":
            msg = f"TwoWindingTransformer {row['id']}: only a per-unit circuit impedance is read."
            raise HookError(msg)
        scale = s_nom / circuit.get("base_power", 100.0)
        xs.append(circuit.get("x", 0.0) * scale)
        rs.append(circuit.get("r", 0.0) * scale)
    _set(tr, "x", xs)
    _set(tr, "r", rs)


def supply_technology(tr: Translation) -> None:
    """Annualise the capital cost; take the operation cost and CO2 rate where no existing device gives them."""
    cc, mc, mq, eff, co2 = [], [], [], [], []
    for row in tr.rows:
        c = row.get("capital_costs") or {}
        a = annuity(row.get("financial_data"), row.get("lifetime", 100))
        cc.append(
            a * (capex(c.get("capital_cost")) + c.get("interconnection_cost", 0.0))
        )
        cost = (row.get("operation_costs") or {}).get("variable_operation_cost")
        r = reduce_cost(cost, None)
        mc.append(r["marginal_cost"])
        mq.append(r["marginal_cost_quadratic"])
        eff.append(r["efficiency"] or 1.0)
        co2.append(co2_rate(tr, row, cost))
    _set(tr, "capital_cost", cc)
    _set(tr, "marginal_cost", mc)
    _set(tr, "marginal_cost_quadratic", mq)
    _set(tr, "efficiency", eff)
    _set(tr, "co2_rate", co2)


def storage_technology(tr: Translation) -> None:
    """Annualise the charge, discharge and energy capital costs; price discharge on the store side."""
    charge, discharge, energy, mc = [], [], [], []
    for row in tr.rows:
        c = row.get("capital_costs") or {}
        a = annuity(row.get("financial_data"), row.get("lifetime", 100))
        charge.append(
            a
            * (capex(c.get("charge_capital_cost")) + c.get("interconnection_cost", 0.0))
        )
        discharge.append(a * capex(c.get("discharge_capital_cost")))
        energy.append(a * capex(c.get("energy_capital_cost")))
        out = (row.get("efficiency") or {}).get("out", 1.0)
        mc.append(_storage_cost(row, "operation_costs") * out)
    _set(tr, "capital_cost_charge", charge)
    _set(tr, "capital_cost_discharge", discharge)
    _set(tr, "capital_cost_energy", energy)
    _set(tr, "marginal_cost", mc)


def transport_technology(tr: Translation) -> None:
    """Annualise the capital cost of a transport technology; read a linear loss curve as an efficiency."""
    cc, eff = [], []
    for row in tr.rows:
        c = row.get("capital_costs") or {}
        a = annuity(row.get("financial_data"), 100)
        cc.append(
            a * (capex(c.get("capital_cost")) + c.get("interconnection_cost", 0.0))
        )
        loss = row.get("line_loss")
        eff.append(1 - linear_terms(loss)[0] if isinstance(loss, dict) else 1.0)
    _set(tr, "capital_cost", cc)
    if "efficiency" in (tr.entry.composite or {}).get("parameters", {}):
        _set(tr, "efficiency", eff)


HOOKS: dict[str, Callable[[Translation], Any]] = {
    f.__name__: f
    for f in (
        thermal_cost,
        renewable_cost,
        storage_unit,
        hvdc_link,
        transformer,
        supply_technology,
        storage_technology,
        transport_technology,
    )
}

__all__ = ["HOOKS", "annuity", "reduce_cost"]
