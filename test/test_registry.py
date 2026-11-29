# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""The network registry: stored on the network, saved, copied and merged for any kind."""

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import xarray as xr

import pypsa
from pypsa._registry import ordered
from pypsa.network.io import (
    EXCEL_CELL_LIMIT,
    _ImporterCSV,
    _ImporterExcel,
    _ImporterHDF5,
    _ImporterNetCDF,
)

STORED = {
    "kind": {"b": {"y": [1, "z"], "z": None}, "a": {"x": 1}},
    "unknown": {"c": {"nested": {"deep": True}}},
}

SUFFIX = {"netcdf": ".nc", "hdf5": ".h5", "excel": ".xlsx", "csv_folder": ""}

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


@pytest.fixture
def n() -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.add("Bus", ["north", "south"])
    n.add("Generator", "gas", bus="north", p_nom=10, marginal_cost=1)
    n.add("Load", "load", bus="north", p_set=1)
    n.meta["wildcards"] = {"clusters": 5}
    return n


def _path(form: str, tmp_path: Path) -> Path:
    return tmp_path / f"n{SUFFIX[form]}"


def _saved(n: pypsa.Network, form: str, tmp_path: Path) -> Path:
    path = _path(form, tmp_path)
    getattr(n, f"export_to_{form}")(path)
    return path


def _importer(path: Path, form: str) -> Any:
    importers = {
        "netcdf": lambda: _ImporterNetCDF(path),
        "csv_folder": lambda: _ImporterCSV(path, None, '"'),
        "hdf5": lambda: _ImporterHDF5(path),
        "excel": lambda: _ImporterExcel(path),
    }
    return importers[form]()


def _has_slot(path: Path, form: str) -> bool:
    if form == "netcdf":
        with xr.open_dataset(path) as ds:
            return "registries" in ds.attrs
    if form == "csv_folder":
        return (path / "registries.json").exists()
    if form == "hdf5":
        with pd.HDFStore(path, mode="r") as store:
            return "/registries" in store
    with pd.ExcelFile(path) as book:
        return "registries" in book.sheet_names


def _built(n: pypsa.Network, form: str, tmp_path: Path) -> pypsa.Network:
    if form == "copy":
        return n.copy()
    if form == "snapshots":
        return n.copy(snapshots=n.snapshots[:1])
    if form == "slice":
        return n.slice_network(["north"])
    if form == "cluster":
        busmap = n.c.buses.static.index.to_series()
        return n.cluster.spatial.cluster_by_busmap(busmap)
    if form == "merge":
        other = pypsa.Network()
        other.set_snapshots(n.snapshots)
        return other.merge(n)
    return pypsa.Network(_saved(n, form, tmp_path))


def test_a_new_network_has_an_empty_registry(n):
    assert n._registries == {}


@pytest.mark.parametrize(
    "form", [*FILES, "copy", "snapshots", "slice", "cluster", "merge"]
)
def test_a_built_or_loaded_network_keeps_its_own_registries(n, form, tmp_path):
    n._registries = {k: dict(v) for k, v in STORED.items()}
    other = _built(n, form, tmp_path)
    assert ordered(other._registries) == ordered(STORED)
    other._registries["kind"]["a"]["x"] = 2
    assert n._registries == STORED


@pytest.mark.parametrize("form", FILES)
def test_a_saved_network_holds_the_registries_in_their_own_slot(n, form, tmp_path):
    n._registries = STORED
    path = _saved(n, form, tmp_path)
    with _importer(path, form) as importer:
        assert ordered(importer.get_registries()) == ordered(STORED)
        assert importer.get_meta() == n.meta
    assert pypsa.Network(path).meta == n.meta


@pytest.mark.parametrize("form", FILES)
def test_an_empty_registry_writes_no_slot(n, form, tmp_path):
    n._registries = STORED
    path = _saved(n, form, tmp_path)
    assert _has_slot(path, form)
    n._registries = {}
    getattr(n, f"export_to_{form}")(path)
    assert not _has_slot(path, form)


@pytest.mark.parametrize("form", FILES)
def test_a_file_without_the_slot_loads_with_an_empty_registry(n, form, tmp_path):
    path = _saved(n, form, tmp_path)
    n._registries = STORED
    m = pypsa.Network(path)
    assert m._registries == {}
    assert m.meta == n.meta
    getattr(n, f"import_from_{form}")(path)
    assert n._registries == {}


def test_an_old_file_loads_with_an_empty_registry():
    path = Path(__file__).parent / "data" / "ac-dc-meshed" / "results-lopf"
    m = pypsa.Network(path)
    assert m._registries == {}
    assert m.meta == {}


@pytest.mark.parametrize("form", FILES)
def test_the_meta_key_pypsa_is_ordinary_user_data(n, form, tmp_path):
    n.meta["_pypsa"] = {"kind": {"a": {"x": 1}}}
    m = pypsa.Network(_saved(n, form, tmp_path))
    assert m.meta == n.meta
    assert m._registries == {}


def test_excel_holds_one_row_per_entry(n, tmp_path):
    pytest.importorskip("openpyxl")
    n._registries = STORED
    df = pd.read_excel(_saved(n, "excel", tmp_path), sheet_name="registries")
    assert df.to_dict("list") == {
        "kind": ["kind", "kind", "unknown"],
        "name": ["b", "a", "c"],
        "entry": [
            '{"y": [1, "z"], "z": null}',
            '{"x": 1}',
            '{"nested": {"deep": true}}',
        ],
    }


def test_excel_refuses_an_entry_longer_than_a_cell(n, tmp_path):
    pytest.importorskip("openpyxl")
    n._registries = {"kind": {"a": {"x": "y" * EXCEL_CELL_LIMIT}}}
    path = _path("excel", tmp_path)
    with pytest.raises(ValueError, match="more than the 32767 an Excel cell holds"):
        n.export_to_excel(path)
    assert not path.exists()


def test_merge_unites_every_kind_of_both_networks(n):
    other = pypsa.Network()
    other.set_snapshots(n.snapshots)
    n._registries = {"kind": {"a": {"x": 1}, "b": {"x": 2}}}
    other._registries = {"kind": {"c": {"x": 3}, "a": {"x": 1}}, "new": {"d": {}}}
    merged = n.merge(other)
    assert ordered(merged._registries) == {
        "kind": [("a", {"x": 1}), ("b", {"x": 2}), ("c", {"x": 3})],
        "new": [("d", {})],
    }


def test_merge_refuses_different_entries_under_one_name(n):
    other = pypsa.Network()
    other.set_snapshots(n.snapshots)
    n._registries = {"kind": {"a": {"x": 1}, "b": {"x": 2}}}
    other._registries = {"kind": {"a": {"x": 9}, "b": {"x": 2}}, "new": {"d": {}}}
    with pytest.raises(
        ValueError, match=r"different 'kind' entry under the names \['a'\]"
    ):
        n.merge(other, inplace=True)
    assert n._registries == {"kind": {"a": {"x": 1}, "b": {"x": 2}}}
    assert "gas" in n.c.generators.static.index


def test_equals_follows_the_order_of_the_entries(n):
    other = n.copy()
    n._registries = {"kind": {"a": {}, "b": {}}}
    other._registries = {"kind": {"b": {}, "a": {}}}
    assert not n.equals(other)
    assert n.equals(n.copy())


@pytest.mark.parametrize(
    "root", ["garbage", {"kind": "garbage"}, {"kind": {"old": "garbage"}}]
)
def test_malformed_registries_fail_on_merge(n, root):
    n._registries = root
    with pytest.raises(ValueError, match="must map each name to a mapping, not"):
        n.merge(pypsa.Network(snapshots=n.snapshots))
