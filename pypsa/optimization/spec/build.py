# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Build PyPSA's linopy model from the spec and the network's data."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from linopy import Model

from pypsa.optimization.spec.checks import check
from pypsa.optimization.spec.layers import (
    build_spec,
    curved,
    spec_scalings,
    written_out,
)
from pypsa.optimization.spec.naming import relabel
from pypsa.optimization.spec.render import unit_dims
from pypsa.optimization.spec.scaling import scale, scaling_rules
from pypsa.optimization.spec.sources import SpecSources

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from pypsa import Network
    from pypsa.optimization.piecewise import PiecewiseOptions
    from pypsa.optimization.spec.layers import Override

logger = logging.getLogger(__name__)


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
    s, generated = build_spec(
        n, linearized_unit_commitment, piecewise_options, overrides
    )
    expanded = written_out(
        s, linearized_unit_commitment, bool(piecewise_options) or curved(n)
    )
    if stored := list(n.optimize.overrides):
        logger.info("The build applies the stored overrides %s.", stored)
    sources = SpecSources(
        n,
        s,
        network_index,
        model_index,
        multi_invest=multi_invest,
        transmission_losses=transmission_losses,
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
    relabel(m, model_index=model_index, network_index=network_index)
    scalings = spec_scalings(linearized_unit_commitment)
    rules = scaling_rules(scalings, tuple(s.piecewise))
    scale(m, n, sources, rules, objective_scaling)
    return m
