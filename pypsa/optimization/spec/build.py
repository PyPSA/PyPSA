# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build PyPSA's linopy model from the spec and the network's data."""

from __future__ import annotations

import functools
import logging
import operator
from typing import TYPE_CHECKING, Any

from linopy import Model

from pypsa.optimization.spec.checks import check
from pypsa.optimization.spec.layers import build_spec, spec, spec_scalings
from pypsa.optimization.spec.naming import relabel
from pypsa.optimization.spec.render import spec_files, unit_dims
from pypsa.optimization.spec.scaling import scale, scaling_rules
from pypsa.optimization.spec.sources import SpecSources

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd
    from mathspec.spec import Spec

    from pypsa import Network
    from pypsa.optimization.piecewise import PiecewiseOptions
    from pypsa.optimization.spec.layers import Override

logger = logging.getLogger(__name__)


#: The commitment decisions that a strict and a relaxed variable share out.
COMMITMENT = ("status", "start_up", "shut_down")


def _add_commitment(m: Model, s: Spec) -> None:
    """Add each commitment decision over all committable units to the expressions of `m`, as `generators_status`.

    The build adds it with every named expression on request. Code that
    extends the model reads it without the request: a sum of the strict and
    the relaxed variable by itself is absent for each unit, as a unit has a
    row in only one of them. A decision that a layer of `s` states differently
    is left to the request.
    """
    stated, default = s.expressions, spec().expressions
    for c, _ in spec_files():
        for decision in COMMITMENT:
            name = f"{c.list_name}_{decision}"
            names = (f"{name}_strict", f"{name}_linearized")
            parts = [m.variables[k] for k in names if k in m.variables]
            if name in m.expressions or not parts:
                continue
            if stated.get(name) != default[name]:
                logger.info(
                    "An override changes the expression '%s'. Pass "
                    "`include_expressions=True` to read it from `n.model.expressions`.",
                    name,
                )
                continue
            if len(parts) == 1:
                m.add_expressions(1 * parts[0], name=name)
                continue
            held = functools.reduce(operator.or_, [p.labels != -1 for p in parts])
            total = sum(p.fillna(0) for p in parts)
            m.add_expressions(total, name=name, mask=held)


def build_model(
    n: Network,
    network_index: pd.Index,
    model_index: pd.Index,
    *,
    linearized_unit_commitment: bool = False,
    model_kwargs: dict | None = None,
    multi_invest: bool = False,
    transmission_losses: dict | None = None,
    piecewise_options: Sequence[PiecewiseOptions] = (),
    overrides: Sequence[Override] = (),
    objective_scaling: float = 1.0,
    include_expressions: bool = False,
    **options: Any,
) -> Model:
    """Build the model of `n` over the build's snapshots from the spec, with its user groups, its composites, its stored overrides and then *overrides* laid over it.

    Raises
    ------
    mathspec.errors.LanguageError
        A layer does not hold, as where an override in *overrides* removes an
        entry a stored override removes already.

    """
    from pypsa.composites import providers  # noqa: PLC0415
    from pypsa.optimization.spec import groups  # noqa: PLC0415

    check(
        n,
        network_index,
        multi_invest=multi_invest,
        linearized_unit_commitment=linearized_unit_commitment,
        piecewise_options=piecewise_options,
    )
    model_kwargs = model_kwargs or {}
    n.calculate_dependent_values()
    s, expanded, generated = build_spec(n, piecewise_options, overrides)
    if stored := list(n.optimize.overrides):
        logger.info("The build applies the stored overrides %s.", stored)
    sources = SpecSources(
        n,
        s,
        network_index,
        model_index,
        multi_invest=multi_invest,
        transmission_losses=transmission_losses,
        linearized_unit_commitment=linearized_unit_commitment,
        providers=providers(n) | groups.providers(n, generated),
        **options,
    )
    m = Model.from_spec(
        expanded,
        sources,
        expressions=include_expressions,
        dim_order=unit_dims(),
        **model_kwargs,
    )
    relabel(
        m,
        model_index=model_index,
        network_index=network_index,
        tables=[*n.groups._user_names, *n.composites],
    )
    rules = scaling_rules(spec_scalings(), tuple(s.piecewise))
    scale(m, n, sources, rules, objective_scaling)
    _add_commitment(m, s)
    return m
