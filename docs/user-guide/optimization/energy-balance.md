<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Energy Balances

The energy balance equations are the most important constraints. They enforce that incoming and outgoing energy flows balance out at each bus $n$, in each scenario $s$ and at each snapshot $t$ (like Kirchhoff's current law for electrical buses, see [Linearised Power Flow](../optimization/power-flow.md)). The balance holds at each bus that has a component attached:

<!-- md:spec buses_nodal_balance buses_injection -->

Each component adds its injection at its bus. A positive term feeds energy in, a negative term withdraws it:

<!-- md:spec generators_injection loads_injection storage_units_injection stores_injection links_injection processes_injection lines_injection transformers_injection -->

The dispatch $g_{i,s,t}$ of a [`Generator`][pypsa.components.Generators] $i$, the discharge $h^{-}_{v,s,t}$ and charge $h^{+}_{v,s,t}$ of a [`StorageUnit`][pypsa.components.StorageUnits] $v$, the dispatch $h_{y,s,t}$ of a [`Store`][pypsa.components.Stores] $y$ and the demand $d_{j,s,t}$ of a [`Load`][pypsa.components.Loads] $j$ enter at the bus of the component.

!!! note

    The orientation of each dispatch variable can be inverted or rescaled through the `sign` attribute of the component.

The flow $p_{l,s,t}$ on a [`Line`][pypsa.components.Lines] $l$ (and on a [`Transformer`][pypsa.components.Transformers] $q$) withdraws from `bus0` and feeds in at `bus1` if $p_{l,s,t}>0$. With [lossy transmission](../optimization/power-flow.md#linear-loss-approximation), each end loses half of the loss $\psi_{l,s,t}$.

The flow $f_{k,s,t}$ on a [`Link`][pypsa.components.Links] $k$ withdraws from `bus0`: port 0 has the efficiency $-1$. Each further port $\beta$ (`bus1`, `bus2`, ...) receives what arrives there: $f_{k,s,t}$ times the efficiency $\eta_{k,\beta,s,t}$ of the port. For a link with more than two outputs (e.g. a combined heat and power plant), there are more ports with their own efficiencies. The efficiencies may also be negative to denote additional inputs rather than multiple outputs.

For processes, the port of each `bus{i}` receives the internal dispatch $r_{m,s,t}$ of a [`Process`][pypsa.components.Processes] $m$ times the `rate{i}` attribute of the port. A negative rate denotes an input.

When a link has a non-zero `delay` attribute, the power that arrives in snapshot $t$ was sent in the same hours, `delay` hours earlier. The hours of a snapshot are its weighting in the `stores` column of `n.snapshot_weightings`, see [Elapsed time](unit-commitment.md#elapsed-time). If the earlier hours lie in several snapshots, the power that arrives is the mean of the powers sent, weighted by the share $\mathrm{shr}$ of the hours of $t$:

<!-- md:spec links_port_arrival links_port_linear_arrival -->

With `cyclic_delay=True` (default), energy sent in the last hours of the horizon, or of an investment period, arrives in its first hours. So the energy that arrives equals the energy sent times the efficiency, also where snapshots differ in length. With `cyclic_delay=False`, nothing arrives in the first hours, and the energy sent in the last hours is lost. See the [Link component page](../components/links.md) for usage details. Processes delay their ports in the same way.

The dual variable $\lambda_{n,s,t}$ of the balance represents the shadow price of the constraint (e.g. market clearing price, dynamic locational marginal prices). PyPSA scales it by the snapshot weighting $w^{\mathrm{o}}_t$ to yield units of currency per unit of energy regardless of the time resolution, and stores it in `n.buses_t.marginal_price`.

The energy balance constraints are called `buses_nodal_balance`.

??? note "Symbols"

    <!-- md:spec-legend buses_nodal_balance generators_injection loads_injection storage_units_injection stores_injection links_injection links_port_linear_arrival processes_injection lines_injection transformers_injection -->
