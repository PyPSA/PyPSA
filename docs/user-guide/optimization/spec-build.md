<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: CC-BY-4.0
-->

# Spec Build (experimental)

!!! warning "Experimental"

    This applies to the experimental spec build only. Install it with `pip install "pypsa[spec]"` (Python 3.12 or later) and enable it with `n.optimize(formulation="spec")`. Its keys, its overrides and the layout of `n.model` may change before PyPSA 2.0, without a deprecation path.

PyPSA can build the model of
[`n.optimize()`][pypsa.optimization.OptimizationAccessor.__call__] from a YAML
specification of the formulation, see
[Formulation (generated)](formulation/index.md). The default build stays the
code-built formulation (`"classic"`) until PyPSA 2.0. Both builds give the same
optimum and write the same results to the network. You need no change to keep
your code working.

## Enable the spec build

1. Install the optional dependencies: `pip install "pypsa[spec]"`. They need
   Python 3.12 or later. Without them, `formulation="spec"` raises an
   `ImportError` that names the extra.
2. Select the build:
    * for one call, with the argument `formulation="spec"` of `n.optimize()`,
      `n.optimize.create_model()`, `n.optimize.optimize_security_constrained()`
      and the MGA methods;
    * for all calls, with the option
      `pypsa.options.params.optimize.formulation = "spec"`, or with the
      environment variable `PYPSA_PARAMS__OPTIMIZE__FORMULATION=spec`.

The first spec build of a session gives a
`pypsa.optimization.spec.ExperimentalWarning`.

## Features of the spec build

* [Overrides](custom-constraints.md#overriding-the-formulation) change the
  formulation for one call, without linopy code.
* [Stored overrides](custom-constraints.md#storing-overrides-on-the-network)
  make an override part of the network.
* [Composites](../optimization/composites.md) add groups of components with the math that ties
  them.
* [`n.optimize.spec()`](custom-constraints.md#inspecting-the-effective-specification)
  returns the specification that the next build reads.
* [`include_expressions=True`](custom-constraints.md#reading-expressions) adds
  the named expressions of the specification to `n.model`.

With the default build, each of these raises a `ValueError` that names the
switch. `n.optimize.spec()` reads the option only:

``` python
with pypsa.option_context("params.optimize.formulation", "spec"):
    s = n.optimize.spec()
```

To register a composite type or a stored override, you need the `spec` extra.
A saved network keeps its composite types and stored overrides with either
build.

## Layout of `n.model`

The spec build lays out `n.model` differently from the default build. This
matters only for code that reads or extends `n.model`, as in
`extra_functionality`. The rules below do not apply to the default build.

``` python
# Select by label, not by position, and drop the scenario dimension.
n.model["Generator-p"].solution.sel(scenario="base").to_pandas()
```

### Dimensions

* **Order.** Each variable and constraint lists the dimension `name` first,
  then its other dimensions by name, as `(name, snapshot)` or
  `(name, scenario, snapshot)`. An entry without `name` lists its dimensions
  by name only, as `Kirchhoff-Voltage-Law` over `(cycle, scenario, snapshot)`.
  Some piecewise entries put `_breakpoint` last. Select by label, as
  `.sel(name=...)`.
* **Scenario.** A network without scenarios has a `scenario` dimension with
  the one label `"base"` on every entry that depends on the scenario, as
  `Generator-p` over `(name, scenario, snapshot)`. Entries that all scenarios
  share, as `Generator-p_nom`, have no `scenario` dimension. The expressions
  of `n.optimize.expressions` carry the dimension too. Use
  `.sel(scenario="base")` or `.squeeze("scenario")`.
* **Snapshots.** A multi-period model always has a flat `snapshot` dimension,
  labelled by the `(period, timestep)` tuples. The option
  `pypsa.options.optimization.model_snapshot_index` must be `"auto"` or
  `"flat"`.
* **Shared capacities.** In a network with scenarios, the capacity bounds, as
  `Generator-ext-p_nom-lower`, have one row per asset, not one per asset and
  scenario. The duals are one value per asset. A `p_nom_set` that differs
  across scenarios raises a `ValueError`.
* **Masks.** An entry lists every unit of its component and masks the units
  without a row. For example, `Generator-p_nom` lists the non-extendable
  generators too, and `FlowBased-net_position` lists every bus. A constraint
  without any row is left out of the model.

### Names

| Default build | Spec build |
|---|---|
| `Bus-meshed-<k>-nodal_balance` with `meshed_thresholds` | one `Bus-nodal_balance`; `meshed_thresholds` has no effect and warns |
| `Link-p2_piecewise`, one variable per port | `Link-p_piecewise` over the dimension `port` |
| `..._order_binary`, `..._link`, `..._output_link` of a piecewise curve | `..._piecewise_order`, and one constraint per quantity, as `..._p` and `..._cost` |
| dimension `_breakpoint_piece` | `_breakpoint` |
| `CVaR-excess-s1`, one per scenario | `CVaR-excess` over `scenario` |
| `Line-loss_tangents-1-1`, one per cut | `Line-loss_tangents-pos`, `-neg` over `cut` |
| dimension `secant` of the loss secants | `cut` |
| `Line-fix-s-upper-security-for-Line-outage-in-sub-network-0` | `Line-fix-s-upper-security` over `outage`, for all sub-networks and periods |

Transformers follow lines.

### Other differences

* **Sparse backend.** The model is always built on linopy's sparse backend,
  so a bus with many attached components does not pad every row of the nodal
  balance. Expressions in `extra_functionality` are sparse too.
* **Order of the problem.** The rows and columns of the problem come in
  another order. If the optimum is not unique, the solver can return another
  optimal solution, so duals such as the `mu` of a global constraint or the
  `marginal_price` of a bus can differ.
* **Linearised unit commitment.** A committable component with a
  [piecewise](piecewise.md) `marginal_cost`, `efficiency` or `rate` curve
  raises a `ValueError` with `linearized_unit_commitment=True`.
* **Errors.** Unsupported input raises a `ValueError` that quotes the broken
  assumption.
