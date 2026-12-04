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


def _dated(kind: str, scenarios: bool) -> pypsa.Network:
    n = _network(kind, scenarios, dated=True)
    n.add("Generator", ["g0", "g1"], bus="b0", country=["DE", None])
    return n


def _assert_same_groups(m: pypsa.Network, n: pypsa.Network) -> None:
    assert [g.name for g in _groups(m)] == [g.name for g in _groups(n)]
    for mine, theirs in zip(_groups(m), _groups(n), strict=True):
        assert mine.n is m
        pd.testing.assert_frame_equal(mine.static, theirs.static)
        assert set(mine.dynamic) == set(theirs.dynamic)
        for attr, df in theirs.dynamic.items():
            pd.testing.assert_frame_equal(mine.dynamic[attr], df, check_freq=False)


@pytest.mark.parametrize("scenarios", [False, True])
@pytest.mark.parametrize("kind", ["plain", "keyed", "dynamic", "periods"])
def test_datarecord_round_trip(kind, scenarios, tmp_path):
    pytest.importorskip("datarecord")
    n = _dated(kind, scenarios)
    n.export_to_datarecord(tmp_path / "store")
    m = pypsa.Network(tmp_path / "store")
    _assert_same_groups(m, n)
    assert m.c.generators.static.country.dropna().unique().tolist() == ["DE"]
    m.consistency_check(strict=["unknown_group_labels"])


def test_datarecord_commit_keeps_group_changes(tmp_path):
    pytest.importorskip("datarecord")
    _dated("dynamic", False).export_to_datarecord(tmp_path / "store")
    n = pypsa.Network(tmp_path / "store")
    n.groups.country.add("PL", nice_name="Poland")
    n.groups.zone.dynamic["demand"].loc[:, "north"] = 9.0
    n.groups.remove("region")
    n.commit()
    _assert_same_groups(pypsa.Network(tmp_path / "store"), n)


def test_datarecord_stores_groups_as_dims(tmp_path):
    pytest.importorskip("datarecord")
    _dated("keyed", False).export_to_datarecord(tmp_path / "store")
    record = pypsa.Network(tmp_path / "store").record
    assert record.dimensions["country"].fetchall() == [("DE",), ("FR",)]
    properties = record.schema.properties
    assert properties["entity"]["country"].one_of == "country"
    assert properties["ccl"]["carrier"].one_of == "carrier"
    assert record.schema.attributes["max"].dims == {"ccl", "scenario"}


def test_datarecord_commit_drops_removed_group(tmp_path):
    pytest.importorskip("datarecord")
    _dated("dynamic", False).export_to_datarecord(tmp_path / "store")
    n = pypsa.Network(tmp_path / "store")
    n.groups.remove("zone")
    n.commit()
    n = pypsa.Network(tmp_path / "store")
    assert "zone" not in n.groups
    n.groups.add("zone", ["north", "east"])
    n.commit()
    _assert_same_groups(pypsa.Network(tmp_path / "store"), n)


def test_datarecord_refuses_group_named_like_its_schema(tmp_path):
    pytest.importorskip("datarecord")
    n = _dated("plain", False)
    n.groups.add("entity", ["a"])
    with pytest.raises(ValueError, match="Rename the group"):
        n.export_to_datarecord(tmp_path / "store")


def test_datarecord_import_replaces_groups(tmp_path):
    pytest.importorskip("datarecord")
    saved = _dated("plain", False)
    saved.export_to_datarecord(tmp_path / "store")
    n = _dated("dynamic", False)
    n.import_from_datarecord(tmp_path / "store")
    _assert_same_groups(n, saved)
