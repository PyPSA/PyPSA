# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""User groups in files: round trip in all four formats."""

from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest

import pypsa

SUFFIX = {"netcdf": ".nc", "csv_folder": "", "hdf5": ".h5", "excel": ".xlsx"}

FILES = [
    "netcdf",
    "csv_folder",
    pytest.param(
        "hdf5",
        marks=pytest.mark.skipif(
            find_spec("tables") is None, reason="PyTables not installed"
        ),
    ),
    pytest.param(
        "excel",
        marks=pytest.mark.skipif(
            find_spec("openpyxl") is None, reason="openpyxl not installed"
        ),
    ),
]


def _network(kind: str, scenarios: bool) -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(range(3))
    n.add("Bus", "b0")
    n.add("Carrier", ["solar", "onwind"])
    if scenarios:
        n.set_scenarios({"low": 0.5, "high": 0.5})
    n.groups.add("country", ["DE", "FR"], nice_name=["Germany", "France"])
    n.groups.add("region")
    if kind == "keyed":
        n.groups.add(
            "ccl",
            keys=["country", "carrier"],
            country="DE",
            carrier=["solar", "onwind"],
            max=[50e3, 80e3],
        )
    if kind == "dynamic":
        demand = pd.DataFrame(
            {"north": [1.0, 2.0, 3.0], "south": [0.5, 0.0, 1.0]}, index=n.snapshots
        )
        n.groups.add("zone", ["north", "south"], demand=demand, area=[1, 2])
    if scenarios:
        n.groups.country.static.loc[("high", "FR"), "nice_name"] = "Frankreich"
    return n


def _saved(n: pypsa.Network, form: str, tmp_path: Path) -> Path:
    path = tmp_path / f"n{SUFFIX[form]}"
    getattr(n, f"export_to_{form}")(path)
    return path


@pytest.mark.parametrize("scenarios", [False, True])
@pytest.mark.parametrize("kind", ["plain", "keyed", "dynamic"])
@pytest.mark.parametrize("form", FILES)
def test_round_trip(form, kind, scenarios, tmp_path):
    if scenarios and form != "netcdf":
        pytest.skip("Only netCDF stores scenarios.")
    n = _network(kind, scenarios)
    m = pypsa.Network(_saved(n, form, tmp_path))
    assert m.equals(n, log_mode="strict")
    assert m.groups._user_names == n.groups._user_names
    assert all(g.n is m for g in m.groups._user_groups())


@pytest.mark.parametrize("form", FILES)
def test_import_replaces_groups(form, tmp_path):
    path = _saved(_network("plain", False), form, tmp_path)
    n = _network("dynamic", False)
    getattr(n, f"import_from_{form}")(path)
    assert n.groups._user_names == ("country", "region")
    assert n.groups.country.static.nice_name.to_list() == ["Germany", "France"]


@pytest.mark.parametrize("form", FILES)
def test_removed_group_is_not_read_back(form, tmp_path):
    n = _network("dynamic", False)
    path = _saved(n, form, tmp_path)
    n.groups.remove("zone")
    getattr(n, f"export_to_{form}")(path)
    assert "zone" not in pypsa.Network(path).groups
