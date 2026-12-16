<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: MIT
-->

# OGS composite library (prototype)

`OGSchemas` reads [Open Grid Schemas](https://github.com/Sienna-Platform/SiennaSchemas) 0.5
documents into a PyPSA v2 network. Each entry binds one OGS type to a target:
- a **composite** type;
- a plain **component**, for buses, which need no composite;
- a **group**, for regions;
- an **override**, for requirements, added as a group plus a stored math override;
- **absorbed**: Arc and TransformerCircuit are only reached through references.

```python
from pypsa.composite_lib import OGSchemas

lib = OGSchemas(version="0.5")            # ext_ignore="psse" skips PSS/E pass-through keys
data = lib.open("portfolio.json")         # a SystemDocument, or a PortfolioDocument with its base_system_file
n = pypsa.Network()
n.set_snapshots(data.snapshots)
lib.add_components(n, data)               # buses, as plain components
for t in data.composite_types:            # in dependency order
    n.composites.register(lib[t])
    n.add(lib.name(t), **data.get(t))
lib.complete(n, data)                     # weightings, carriers, groups, stored overrides
n.optimize()
n.statistics.optimal_capacity(groupby="composite")
data.report()                             # per type and field: derived, default applied, component skipped, not mapped
```

`lib.build(path)` does all of the above and records timings in `n.ogs_data.timings`.

## Translator

Each type is translated in three layers (`translate.py`):

1. **Shared loading steps**, the same for every type:
   - follow integer id references, also over several hops (`arc.from_id.base_voltage`); `refs.py` is the table of reference fields;
   - convert units from `x-unit`, `x-units` with `x-unit-discriminator` and `x-quantity`; per-unit values on `base_power`, and impedances on `base_voltage² / base_power` of the bus reached through the arc;
   - flatten `{min, max}`, `{from, to}` and `{in, out}`;
   - attach SingleTimeSeries from the HDF5 sidecar as single-block frames;
   - check `ext` against the entry's declared keys and the ignore list.
2. **Field map** in `entries/<Type>.yaml`. It holds no arithmetic: `field`, `ref`, `const`, `table` (code → carrier), `series`, `ext`, `fallback`, `unit`, `per_unit_of`.
3. **Hook** in `hooks.py`, used only where the map cannot express the value: cost curves, annuities, flow limits relative to a rating, and impedance rebasing.

Validation uses JSON Schema against the vendored schema sources. It covers components, typed supplemental attributes and time series associations. It does not use the power-openapi-models pydantic models, because in 0.5.0 they lag the schemas: 26 of 187 types still have the pre-rename fields (`active_power` rather than `active_power_setpoint`).

## Entries

| OGS type | target | members | map only / hook | own math |
|---|---|---|---|---|
| Arc, TransformerCircuit | absorbed | – | map only (via references) | |
| ACBus, DCBus | component | Bus | map only | plain buses, which have their own names |
| PowerLoad, StandardLoad | composite | Load | map only | |
| Line, TModelHVDCLine | composite | Line | map only | |
| ThermalStandard | composite | Generator | `thermal_cost`: CostCurve or FuelCurve → marginal cost, efficiency; EmissionsData → CO2 rate | |
| RenewableDispatch | composite | Generator | `renewable_cost`: cost curve | |
| EnergyReservoirStorage | composite | StorageUnit | `storage_unit`: charge limit relative to output, initial level in MWh | |
| TwoTerminalGenericHVDCLine | composite | Link | `hvdc_link`: flow limits relative to rating, reverse limit negative, efficiency from the loss curve | |
| TwoWindingTransformer | composite | Transformer | `transformer`: rebases per-unit impedance from the circuit's base onto its rating | |
| SupplyTechnology | composite | Generator | `supply_technology`: annuity (WACC), costs | |
| StorageTechnology | composite | Store, Bus, 2 Links | `storage_technology`: three annuitised capital costs | charger and discharger share one rating; duration limits |
| Nodal{AC,HVDC}TransportTechnology | composite | Line / Link | `transport_technology`: annuity, loss | |
| ElectrolyserWithTank (**stand-in**, not OGS) | composite | Link, Bus, Store, Load | map only | |
| Area, LoadZone | group | – | map only | |
| CarbonCaps, MinimumCapacityRequirements | override | – | map only; constraint over a group | |

Existing capacity: `ExistingDevices` names devices of the technology's `power_systems_type`.
- Those devices join their technology instead of being added on their own.
- Their operational parameters replace the technology's, listed under `inherit`.
- Their summed rating becomes `p_nom` and the floor `p_nom_min` (`sum_existing`).

Requirements: `requirements_associations` give each region or device a column named after the requirement type, holding the requirement's name. PyPSA follows the chain generator → bus → area → carbon_caps. The override sums over that group, and its dual goes back to the group as `mu_<constraint>`.

## Decisions

- **The member takes the instance name** (`name: $name`, ported from feat/composite-instance-name). `n.c.generators.static.loc["Gas 1"]` is the OGS component, carrying `ogs_id`; other members are `<instance> <member>`.
- **Instance names are unique per composite type** (a PyPSA change), not across types. An OGS bus and load may share a name. Names that collide across entity types follow the PyPSA v2 rule and get `-<OGSType>`.
- **Naming:** OGS titles in snake case (`TwoTerminalGenericHVDCLine` → `two_terminal_generic_hvdc_line`). A member may not be named after its type or a dimension (`line`, `bus`, …).
- **GlobalConstraint is not a member:** requirements are groups plus overrides, stored in the network.
- A saved network rebuilds the same model without the library: composites, groups and overrides are stored in netCDF.

## Rebuild the vendored schema files

```bash
python pypsa/composite_lib/ogs/_build.py /path/to/SiennaSchemas
```
