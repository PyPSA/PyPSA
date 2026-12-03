# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""User groups in files: round trip in all formats."""

from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest

import pypsa
from pypsa.components.groups import Group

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


def _network(kind: str, scenarios: bool, dated: bool = False) -> pypsa.Network:
    n = pypsa.Network()
    hours = pd.date_range("2030-01-01", periods=3, freq="h")
    n.set_snapshots(hours if dated else range(3))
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
    if kind in ("dynamic", "periods"):
        demand = pd.DataFrame(
            {"north": [1.0, 2.0, 3.0], "south": [0.5, 0.0, 1.0]}, index=n.snapshots
        )
        n.groups.add("zone", ["north", "south"], demand=demand, area=[1, 2])
    if kind == "periods":
        n.set_investment_periods([2030, 2040])
    if scenarios:
        n.groups.country.static.loc[("high", "FR"), "nice_name"] = "Frankreich"
    return n


def _groups(n: pypsa.Network) -> list[Group]:
    return [g for g in n.groups if isinstance(g, Group)]


def _saved(n: pypsa.Network, form: str, tmp_path: Path) -> Path:
    path = tmp_path / f"n{SUFFIX[form]}"
    getattr(n, f"export_to_{form}")(path)
    return path


@pytest.mark.parametrize("scenarios", [False, True])
@pytest.mark.parametrize("kind", ["plain", "keyed", "dynamic", "periods"])
@pytest.mark.parametrize("form", FILES)
def test_round_trip(form, kind, scenarios, tmp_path):
    if scenarios and form != "netcdf":
        pytest.skip("Only netCDF stores scenarios.")
    n = _network(kind, scenarios)
    m = pypsa.Network(_saved(n, form, tmp_path))
    assert m.equals(n, log_mode="strict")
    assert [g.name for g in _groups(m)] == [g.name for g in _groups(n)]
    for mine, theirs in zip(_groups(m), _groups(n), strict=True):
        assert mine.n is m
        pd.testing.assert_frame_equal(
            mine.static, theirs.static, check_dtype=form != "excel"
        )


@pytest.mark.parametrize("form", FILES)
def test_round_trip_numeric_labels(form, tmp_path):
    n = pypsa.Network()
    n.groups.add("zone", ["1", "2"])
    n.groups.add("site", ["s", "t"], zone=["2", None])
    n.add("Bus", ["a", "b", "c"], zone=["1", "2", None])
    m = pypsa.Network(_saved(n, form, tmp_path))
    assert m.c.buses.static.zone.dropna().to_list()[:2] == ["1", "2"]
    assert m.groups.site.static.zone.to_list()[0] == "2"
    m.consistency_check(strict=["unknown_group_labels"])


@pytest.mark.parametrize("form", FILES)
def test_round_trip_without_buses(form, tmp_path):
    n = pypsa.Network()
    n.groups.add("country", ["DE", "FR"], v=[1.0, 2.0])
    m = pypsa.Network(_saved(n, form, tmp_path))
    assert m.equals(n, log_mode="strict")
    assert not repr(m).startswith("Empty")


@pytest.mark.parametrize("form", FILES)
def test_stale_dynamic_data_is_not_read_back(form, tmp_path):
    path = _saved(_network("dynamic", False), form, tmp_path)
    n = pypsa.Network()
    n.set_snapshots(range(6))
    n.groups.add("zone", ["north"])
    getattr(n, f"export_to_{form}")(path)
    assert not pypsa.Network(path).groups.zone.dynamic


def test_excel_refuses_long_sheet_names(tmp_path):
    pytest.importorskip("openpyxl")
    n = pypsa.Network()
    n.groups.add("a_group_name_with_32_characters_", ["x"])
    with pytest.raises(ValueError, match="31 characters"):
        n.export_to_excel(tmp_path / "n.xlsx")
    assert not (tmp_path / "n.xlsx").exists()


@pytest.mark.parametrize("form", FILES)
def test_import_replaces_groups(form, tmp_path):
    path = _saved(_network("plain", False), form, tmp_path)
    n = _network("dynamic", False)
    getattr(n, f"import_from_{form}")(path)
    assert [g.name for g in _groups(n)] == ["country", "region"]
    assert n.groups.country.static.nice_name.to_list() == ["Germany", "France"]


@pytest.mark.parametrize("form", FILES)
def test_removed_group_is_not_read_back(form, tmp_path):
    n = _network("dynamic", False)
    path = _saved(n, form, tmp_path)
    n.groups.remove("zone")
    getattr(n, f"export_to_{form}")(path)
    assert "zone" not in pypsa.Network(path).groups
