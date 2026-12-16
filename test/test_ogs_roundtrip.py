# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Round trip PyPSA -> OGS -> PyPSA through the OGS composite library.

Each network is written as OGS (`ogs_writer`), built back with
`OGSchemas.build`, solved with HiGHS and compared with the original: static
tables, series, total system cost and optimal capacities, per asset through
`optimal_capacity(groupby="composite")`. A saved and reloaded network solves
the same without the library.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pypsa
from pypsa.composite_lib import OGSchemas

pytest.importorskip("h5py", reason="the writer and the reader of time series need h5py")
from ogs_writer import write_ogs  # noqa: E402

pytestmark = pytest.mark.skipif(
    not all(find_spec(m) for m in ("highspy", "h5py", "jsonschema")),
    reason="needs highspy, h5py and jsonschema",
)
EXAMPLES = Path(__file__).parents[1] / "examples" / "networks"
SOLVER = {"solver_name": "highs"}

#: Columns compared per class; capital costs only for extendable assets.
COLUMNS = {
    "Bus": ["v_nom"],
    "Generator": ["marginal_cost", "efficiency", "p_nom_max", "p_min_pu"],
    "Line": ["x", "r"],
    "Link": ["efficiency", "p_min_pu", "p_max_pu"],
}
EXTENDABLE = {
    "Generator": ("p_nom", "p_nom_min"),
    "Line": ("s_nom", "s_nom_min"),
    "Link": ("p_nom", "p_nom_min"),
}


def load(name: str) -> pypsa.Network:
    """Load an example network without the storage series OGS cannot hold."""
    n = pypsa.Network(EXAMPLES / name / f"{name}.nc")
    dyn = n.c.storage_units.dynamic
    for attr in ("inflow", "state_of_charge_set"):  # a StorageTechnology has neither
        if attr in dyn:
            dyn[attr] = dyn[attr].iloc[:, :0]
    return n


def total_cost(n: pypsa.Network) -> float:
    """Return the objective with its constant: the writer drops start values of extendable capacity."""
    return float(n.objective or 0.0) + float(n.objective_constant or 0.0)


@pytest.fixture(scope="module")
def lib() -> OGSchemas:
    return OGSchemas(version="0.5")


@pytest.fixture(scope="module", params=["ac-dc-meshed", "storage-hvdc"])
def pair(request, lib, tmp_path_factory):
    n0 = load(request.param)
    path = write_ogs(n0, tmp_path_factory.mktemp(request.param))
    n = lib.build(path)
    n0.optimize(**SOLVER)
    n.optimize(**SOLVER)
    return n0, n, path


def test_tables(pair):
    n0, n, _ = pair
    for c, cols in COLUMNS.items():
        a, b = n0.c[c].static, n.c[c].static.reindex(n0.c[c].static.index)
        pd.testing.assert_frame_equal(a[cols], b[cols], check_dtype=False, rtol=1e-9)
        ext = (
            a[EXTENDABLE.get(c, ("x",))[0] + "_extendable"] if c in EXTENDABLE else None
        )
        if ext is not None:
            pd.testing.assert_series_equal(
                a.capital_cost[ext], b.capital_cost[ext], rtol=1e-9
            )
            pd.testing.assert_series_equal(a[ext.name], b[ext.name].astype(bool))
            # fixed capacity is kept; extendable start values only where they bind as a floor
            cap, floor = EXTENDABLE[c]
            pd.testing.assert_series_equal(
                a[cap][~ext], b[cap][~ext], check_dtype=False
            )
            pd.testing.assert_series_equal(
                np.maximum(a[floor], a[cap].where(a[cap] <= a[floor], 0))[ext],
                b[floor][ext],
                check_dtype=False,
                check_names=False,
            )
    pd.testing.assert_series_equal(
        n0.snapshot_weightings.objective,
        n.snapshot_weightings.objective.set_axis(n0.snapshots),
    )


def test_series(pair):
    n0, n, _ = pair
    for c, attr in (("Generator", "p_max_pu"), ("Load", "p_set")):
        a = n0.get_switchable_as_dense(c, attr)
        b = n.get_switchable_as_dense(c, attr).set_axis(a.index)[a.columns]
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-12)


def test_objective_and_capacities(pair):
    n0, n, _ = pair
    assert total_cost(n) == pytest.approx(total_cost(n0), rel=1e-6)
    for c, attr in (
        ("Generator", "p_nom_opt"),
        ("Line", "s_nom_opt"),
        ("Link", "p_nom_opt"),
    ):
        a = n0.c[c].static[attr]
        np.testing.assert_allclose(
            n.c[c].static[attr][a.index], a, rtol=1e-5, atol=1e-3
        )
    # an extendable storage unit is a storage technology: its charger takes the unit's rating
    su = n0.c.storage_units.static
    members = (
        n.composites["storage_technology"].members
        if "storage_technology" in n.composites
        else None
    )
    for name, row in su.iterrows():
        if row.p_nom_extendable:
            charger = (
                members.loc[name, "charger"]
                if members is not None
                else f"{name} charger"
            )
            assert n.c.links.static.at[charger, "p_nom_opt"] == pytest.approx(
                row.p_nom_opt, abs=1e-3
            )
        else:
            assert n.c.storage_units.static.at[name, "p_nom_opt"] == pytest.approx(
                row.p_nom_opt
            )


def test_provenance(pair):
    n0, n, _ = pair
    cap = n.statistics.optimal_capacity(groupby="composite")
    assert cap.index.names == ["component", "composite"]
    gens = cap.loc["Generator"]
    expected = n0.c.generators.static.p_nom_opt
    expected = expected[expected > 1e-6]
    np.testing.assert_allclose(gens[expected.index], expected, rtol=1e-5)
    for c in ("Generator", "Line", "Link"):
        static = n.c[c].static
        assert static["composite"].ne("").all(), f"{c} has members without a composite"
        named = static.index.isin(static["composite"])
        assert (static.loc[named, "ogs_id"] > 0).all()
    # buses are plain components, except the buses inside a composite
    buses = n.c.buses.static
    plain = buses.get("composite", pd.Series("", buses.index)).fillna("").eq("")
    assert plain.any()
    assert (buses.loc[plain, "ogs_id"] > 0).all()
    assert set(buses.index[plain]) == set(n0.c.buses.static.index) & set(buses.index)


def test_netcdf_without_library(pair, tmp_path):
    _, n, _ = pair
    path = tmp_path / "ogs.nc"
    n.export_to_netcdf(path)
    m = pypsa.Network(path)
    assert set(m.composites) == set(n.composites)
    assert set(m.optimize.overrides) >= set(n.optimize.overrides)
    m.optimize(**SOLVER)
    assert m.objective == pytest.approx(n.objective, rel=1e-6)
    pd.testing.assert_series_equal(
        m.c.generators.static.p_nom_opt, n.c.generators.static.p_nom_opt, rtol=1e-5
    )


def test_carbon_cap_binds(pair):
    n0, n, _ = pair
    gc = n0.c.global_constraints.static
    if "co2_limit" not in gc.index:
        pytest.skip("no CO2 limit")
    mu0 = gc.at["co2_limit", "mu"]
    # the dual of `carbon_caps_limit` goes back to the group as `mu_limit`
    mu = n.groups["carbon_caps"].static.at["co2_limit", "mu_limit"]
    assert abs(mu) == pytest.approx(abs(mu0), rel=1e-5)
