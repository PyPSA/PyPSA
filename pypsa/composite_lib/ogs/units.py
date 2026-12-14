# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Unit conversion from the schema's annotations.

A field's source unit is its `x-unit`, or the entry of `x-units` that its
`x-unit-discriminator` sibling selects. A per-unit value is first brought to
its natural unit: a power on the component's own `base_power`, an impedance
on `base_voltage**2 / base_power` with the voltage found through a reference,
a voltage on its `x-unit-base` sibling. The natural value then converts to
the unit the field map asks for with the factors of `Core/units.json`.
"""

from __future__ import annotations

from typing import Any

POWER = {"ActivePower", "ReactivePower", "ApparentPower", "ActivePowerChangeRate"}
IMPEDANCE = {"Resistance", "Reactance", "Impedance"}
ADMITTANCE = {"Conductance", "Susceptance"}
#: Natural unit of a per-unit power, by its pu spelling and quantity.
NATURAL_POWER = {
    "ActivePower": "MW",
    "ReactivePower": "MVAr",
    "ApparentPower": "MVA",
    "ActivePowerChangeRate": "MW/min",
}
#: Target units PyPSA uses that the OGS vocabulary lacks: (quantity, to_default).
EXTRA = {
    "h": ("OperationalDuration", 60.0),
    "1/h": ("FractionPerTime", 1 / 60),
    "MW/h": ("ActivePowerChangeRate", 1 / 60),
}


class UnitError(ValueError):
    """A value whose unit the library cannot convert."""


class Units:
    """The unit vocabulary of one release."""

    def __init__(self, table: dict) -> None:
        """Index the vocabulary by unit and quantity."""
        self.factor: dict[tuple[str, str], float | None] = {}
        self.kinds: dict[str, list[str]] = {}
        for kind, unit, to_default in table["units"]:
            self.factor[kind, unit] = to_default
            self.kinds.setdefault(unit, []).append(kind)
        for unit, (kind, to_default) in EXTRA.items():
            self.factor[kind, unit] = to_default
            self.kinds.setdefault(unit, []).append(kind)

    def kind(self, unit: str, quantity: str | None) -> str:
        """Return the quantity of a unit, using the field's `x-quantity` where the unit is ambiguous."""
        kinds = self.kinds.get(unit, [])
        if quantity and quantity in kinds:
            return quantity
        if len(kinds) == 1:
            return kinds[0]
        msg = f"The unit {unit!r} names the quantities {kinds}; the field needs an `x-quantity`."
        raise UnitError(msg)

    def factor_to(self, src: str, dst: str, quantity: str | None) -> float:
        """Return the factor from a natural unit to another unit of its quantity."""
        if src == dst:
            return 1.0
        kind = self.kind(src, quantity)
        a, b = self.factor.get((kind, src)), self.factor.get((kind, dst))
        if not a or not b:
            msg = f"Cannot convert {src!r} to {dst!r} ({kind})."
            raise UnitError(msg)
        return a / b


def source_unit(annotation: dict, row: dict) -> str | None:
    """Return the unit a field of a row is written in, or None if it has none."""
    if "unit" in annotation:
        return annotation["unit"]
    if "units" in annotation:
        disc = annotation["unit-discriminator"]
        basis = row.get(disc)
        if basis is None:
            basis = annotation.get("_disc_default")
        if basis is None:
            msg = f"The field needs `{disc}` to know its unit, and the row has none."
            raise UnitError(msg)
        return annotation["units"][basis]
    return None


def natural(
    value: float,
    unit: str,
    quantity: str | None,
    row: dict,
    annotation: dict,
    base_voltage: float | None = None,
) -> tuple[float, str]:
    """Return a value in its natural unit: per-unit values on their recorded base."""
    if not unit.startswith("pu"):
        return value, unit
    kind = quantity or ("ActivePowerChangeRate" if unit == "pu/min" else None)
    if "unit-base" in annotation:
        return value * row[annotation["unit-base"]], "kV"
    if kind in POWER:
        return value * _base_power(row), NATURAL_POWER[kind]
    if kind in IMPEDANCE | ADMITTANCE:
        if base_voltage is None:
            msg = "A per-unit impedance needs the base voltage of its bus; give the field map `base_voltage`."
            raise UnitError(msg)
        z = base_voltage**2 / _base_power(row)
        return (value * z, "ohm") if kind in IMPEDANCE else (value / z, "S")
    msg = f"Cannot bring a per-unit {kind} to its natural unit."
    raise UnitError(msg)


def _base_power(row: dict) -> float:
    if not row.get("base_power"):
        msg = f"A per-unit value of component {row.get('id')} needs its `base_power`."
        raise UnitError(msg)
    return float(row["base_power"])


def convert(
    units: Units, value: Any, src: str | None, dst: str | None, quantity: str | None
) -> Any:
    """Convert a natural value to the target unit; no target keeps it."""
    if dst is None or src is None or value is None:
        return value
    return value * units.factor_to(src, dst, quantity)
