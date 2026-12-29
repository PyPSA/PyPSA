# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import sys

import pandas as pd
import pytest
from geopandas.testing import assert_geodataframe_equal
from numpy.testing import assert_array_almost_equal as equal
from packaging.version import Version

import pypsa

try:
    import tables  # noqa: F401

    tables_installed = True
except ImportError:
    tables_installed = False

try:
    import openpyxl  # noqa: F401
    import python_calamine  # noqa: F401

    excel_installed = True
except ImportError:
    excel_installed = False


def custom_equals(n1, n2, ignore_attrs=None):
    """
    Custom equality check that allows certain attributes to be different.
    Parameters
    ----------
    n1, n2 : pypsa.Network
        Networks to compare
    ignore_attrs : list of str, optional
        List of attribute names that are allowed to be different.
    """
    if not ignore_attrs:
        return n1.equals(n2, log_mode="strict")

    # Copy networks to avoid modifying originals
    n1 = n1.copy()
    n2 = n2.copy()

    for attr in ignore_attrs:
        for net in (n1, n2):
            obj = net
            parts = attr.split(".")
            for part in parts[:-1]:
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                else:
                    break
            else:
                if hasattr(obj, parts[-1]):
                    setattr(obj, parts[-1], None)

    return n1.equals(n2, log_mode="strict")


# TODO classes could be further parametrized
class TestCSVDir:
    @pytest.mark.parametrize(
        "meta",
        [
            {"test": "test"},
            {"test": "test", "test2": "test2"},
            {"test": {"test": "test", "test2": "test2"}},
        ],
    )
    def test_csv_io(self, scipy_network, tmpdir, meta, no_warnings):
        fn = tmpdir / "csv_export"
        scipy_network.meta = meta
        scipy_network.export_to_csv_folder(fn)
        with pypsa.option_context("future.string_dtype", False):
            pypsa.Network(fn)
            reloaded = pypsa.Network(fn)
        assert reloaded.meta == scipy_network.meta

    @pytest.mark.parametrize(
        "meta",
        [
            {"test": "test"},
            {"test": "test", "test2": "test2"},
            {"test": {"test": "test", "test2": "test2"}},
        ],
    )
    def test_csv_io_quotes(self, scipy_network, tmpdir, meta):
        fn = tmpdir / "csv_export"
        scipy_network.meta = meta
        scipy_network.export_to_csv_folder(fn, quotechar="'")
        imported = pypsa.Network()
        imported.import_from_csv_folder(fn, quotechar="'")
        assert imported.meta == scipy_network.meta

    def test_csv_io_Path(self, scipy_network, tmpdir):
        fn = tmpdir / "csv_export"
        scipy_network.export_to_csv_folder(fn)
        pypsa.Network(fn)

    def test_csv_io_piecewise(self, tmpdir, piecewise_network):
        fn = tmpdir / "csv_piecewise"
        piecewise_network.export_to_csv_folder(fn)
        imported = pypsa.Network(fn)
        assert custom_equals(piecewise_network, imported)

    def test_csv_io_multiindexed(self, ac_dc_periods, tmpdir):
        fn = tmpdir / "csv_export"
        ac_dc_periods.export_to_csv_folder(fn)
        m = pypsa.Network(fn)
        pd.testing.assert_frame_equal(
            m.c.generators.dynamic.p,
            ac_dc_periods.c.generators.dynamic.p,
            check_index_type=False,
            check_column_type=False,
        )

    def test_csv_io_shapes(self, ac_dc_shapes, tmpdir):
        fn = tmpdir / "csv_export"
        ac_dc_shapes.export_to_csv_folder(fn)
        m = pypsa.Network(fn)
        assert_geodataframe_equal(
            m.c.shapes.static,
            ac_dc_shapes.c.shapes.static,
            check_less_precise=True,
        )

    def test_csv_io_shapes_with_missing(self, ac_dc_shapes, tmpdir):
        fn = tmpdir / "csv_export"
        n = ac_dc_shapes.copy()
        n.c.shapes.static.loc["Manchester", "geometry"] = None
        n.export_to_csv_folder(fn)
        m = pypsa.Network(fn)
        assert_geodataframe_equal(
            m.c.shapes.static,
            n.c.shapes.static,
            check_less_precise=True,
        )

    @pytest.mark.skipif(
        sys.version_info < (3, 13) or sys.platform not in ["linux", "darwin"],
        reason="Unstable test in CI. Remove with 1.0",
    )
    def test_io_equality(self, networks_including_solved, tmp_path):
        """
        Test if the network is equal after export and import using CSV format.
        """
        n = networks_including_solved
        if n.has_scenarios:
            with pytest.raises(
                NotImplementedError,
                match="Stochastic networks are not supported*",
            ):
                n.export_to_csv_folder(tmp_path / "network")
            return
        n.export_to_csv_folder(tmp_path / "network")
        n3 = pypsa.Network(tmp_path / "network")
        # Allow difference for solved networks
        # TODO: Remove _components.links with #1128
        ignore = (
            [
                "_components.sub_networks.static.obj",
                "_components.links",
                "_components.lines",
            ]
            if n.model is not None
            else []
        )
        assert custom_equals(n, n3, ignore_attrs=ignore)


class TestNetcdf:
    @pytest.mark.parametrize(
        "meta",
        [
            {"test": "test"},
            {"test": "test", "test2": "test2"},
            {"test": {"test": "test", "test2": "test2"}},
        ],
    )
    def test_netcdf_io(self, scipy_network, tmpdir, meta, no_warnings):
        fn = tmpdir / "netcdf_export.nc"
        scipy_network.meta = meta
        scipy_network.export_to_netcdf(fn)
        with pypsa.option_context("future.string_dtype", False):
            reloaded = pypsa.Network(fn)
        assert reloaded.meta == scipy_network.meta

    def test_netcdf_io_Path(self, scipy_network, tmpdir):
        fn = tmpdir / "netcdf_export.nc"
        scipy_network.export_to_netcdf(fn)
        pypsa.Network(fn)

    def test_netcdf_io_piecewise(self, tmpdir, piecewise_network):
        ds = piecewise_network.export_to_netcdf(path=None)
        imported = pypsa.Network()
        imported.import_from_netcdf(ds)
        assert custom_equals(piecewise_network, imported)

    def test_netcdf_io_datetime(self, tmpdir):
        fn = tmpdir / "temp.nc"
        exported_sns = pd.date_range(start="2013-03-01", end="2013-03-02", freq="h")
        n = pypsa.Network()
        n.set_snapshots(exported_sns)
        n.export_to_netcdf(fn)
        imported_sns = pypsa.Network(fn).snapshots

        assert (imported_sns == exported_sns).all()

    def test_netcdf_io_multiindexed(self, ac_dc_periods, tmpdir):
        fn = tmpdir / "netcdf_export.nc"
        ac_dc_periods.export_to_netcdf(fn)
        m = pypsa.Network(fn)
        pd.testing.assert_frame_equal(
            m.c.generators.dynamic.p,
            ac_dc_periods.c.generators.dynamic.p,
            check_index_type=False,
            check_column_type=False,
        )
        pd.testing.assert_frame_equal(
            m.snapshot_weightings,
            ac_dc_periods.snapshot_weightings[
                m.snapshot_weightings.columns
            ],  # reset order
        )

    def test_netcdf_io_shapes(self, ac_dc_shapes, tmpdir):
        fn = tmpdir / "netcdf_export.nc"
        ac_dc_shapes.export_to_netcdf(fn)
        m = pypsa.Network(fn)
        assert_geodataframe_equal(
            m.c.shapes.static,
            ac_dc_shapes.c.shapes.static,
            check_less_precise=True,
        )

    def test_netcdf_io_shapes_with_missing(self, ac_dc_shapes, tmpdir):
        fn = tmpdir / "netcdf_export.nc"
        n = ac_dc_shapes.copy()
        n.c.shapes.static.loc["Manchester", "geometry"] = None
        n.export_to_netcdf(fn)
        m = pypsa.Network(fn)
        assert_geodataframe_equal(
            m.c.shapes.static,
            n.c.shapes.static,
            check_less_precise=True,
        )

    def test_netcdf_io_shapes_memory(self, tmpdir):
        import tracemalloc

        import numpy as np
        from shapely.geometry import Polygon

        angles = np.linspace(0, 2 * np.pi, 200000, endpoint=False)
        coords = np.round(np.c_[100 * np.cos(angles), 100 * np.sin(angles)], 6)
        detailed = Polygon(coords)
        geometry = [Polygon([(0, 0), (1, 0), (1, 1)])] * 150 + [detailed]
        names = [f"s{i}" for i in range(len(geometry))]

        n = pypsa.Network()
        n.add("Bus", names)
        n.add("Shape", names, geometry=geometry, component="Bus", idx=names)
        fn = tmpdir / "netcdf_export.nc"
        n.export_to_netcdf(fn)

        tracemalloc.start()
        m = pypsa.Network(fn)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert peak < 500e6
        assert_geodataframe_equal(
            m.c.shapes.static, n.c.shapes.static, check_less_precise=True
        )

    def test_netcdf_from_url(self):
        url = "https://data.pypsa.org/networks/examples/latest/scigrid_de.nc"
        pypsa.Network(url)

    def test_netcdf_io_no_compression(self, scipy_network, tmpdir):
        fn = tmpdir / "netcdf_export.nc"
        scipy_network.export_to_netcdf(fn, float32=False, compression=None)
        scipy_network_compressed = pypsa.Network(fn)
        assert (
            (
                scipy_network.c.loads.dynamic.p_set
                == scipy_network_compressed.c.loads.dynamic.p_set
            )
            .all()
            .all()
        )

    def test_netcdf_io_custom_compression(self, scipy_network, tmpdir):
        fn = tmpdir / "netcdf_export.nc"
        digits = 5
        compression = {"zlib": True, "complevel": 9, "least_significant_digit": digits}
        scipy_network.export_to_netcdf(fn, compression=compression)
        scipy_network_compressed = pypsa.Network(fn)
        assert (
            (
                (
                    scipy_network.c.loads.dynamic.p_set
                    - scipy_network_compressed.c.loads.dynamic.p_set
                ).abs()
                < 1 / 10**digits
            )
            .all()
            .all()
        )

    def test_netcdf_io_typecast(self, scipy_network, tmpdir):
        fn = tmpdir / "netcdf_export.nc"
        scipy_network.export_to_netcdf(fn, float32=True, compression=None)
        pypsa.Network(fn)

    def test_netcdf_io_typecast_and_compression(self, scipy_network, tmpdir):
        fn = tmpdir / "netcdf_export.nc"
        scipy_network.export_to_netcdf(fn, float32=True)
        pypsa.Network(fn)

    @pytest.mark.parametrize("flag", [True, False, None])
    def test_netcdf_io_string_dtypes(self, tmpdir, flag):
        """String data follows `future.string_dtype` (#1585)."""
        fn = tmpdir / "string_dtypes.nc"

        n = pypsa.Network()
        n.set_snapshots(pd.date_range("2025-01-01", periods=4, freq="h"))
        n.add("Bus", "bus0")
        n.add("Generator", "gen0", bus="bus0", p_nom=100, marginal_cost=10)
        n.add("Load", "load0", bus="bus0", p_set=50)
        n.export_to_netcdf(fn)

        with pypsa.option_context("future.string_dtype", flag):
            if flag is None:
                with pytest.warns(pypsa.PyPSA2Warning, match="string_dtype"):
                    m = pypsa.Network(fn)
            else:
                m = pypsa.Network(fn)

        as_object = flag is not True
        for c in m.components:
            df = c.static
            assert pd.api.types.is_object_dtype(df.index.dtype) == as_object, (
                f"{c.name}.static.index is {df.index.dtype}"
            )
            for col, dtype in df.dtypes.items():
                if c.defaults.at[col, "type"] == "string":
                    assert pd.api.types.is_object_dtype(dtype) == as_object, (
                        f"{c.name}.static[{col!r}] is {dtype}"
                    )

    def test_string_dtypes_reach_xarray_as_object(self):
        """Canary: drop `_strings_to_object` once xarray accepts `StringDtype`.

        xarray rejects string extension arrays (`TypeError: Invalid array type`), so
        `_as_xarray` casts them to object. When a future xarray fixes this, the
        `pytest.raises` fails. See https://github.com/pydata/xarray/issues/10301.
        """
        import xarray as xr  # noqa: PLC0415

        import pypsa.examples  # noqa: PLC0415

        with pypsa.option_context("future.string_dtype", True):
            n = pypsa.examples.ac_dc_meshed()

        bus = n.c.generators.static.bus
        assert isinstance(bus.dtype, pd.StringDtype)

        with pytest.raises(TypeError, match="Invalid array type"):
            xr.DataArray(bus).sel(name=bus.index[:1])

        assert n.c.generators._as_xarray("bus").dtype == object

    @pytest.mark.skipif(
        sys.version_info < (3, 13) or sys.platform not in ["linux", "darwin"],
        reason="Unstable test in CI. Remove with 1.0",
    )
    def test_io_equality(self, networks_including_solved, tmp_path):
        """
        Test if the network is equal after export and import using netCDF format.
        """
        n = networks_including_solved
        n.export_to_netcdf(tmp_path / "network.nc")
        n2 = pypsa.Network(tmp_path / "network.nc")
        # Allow difference for solved networks
        # TODO: Remove _components.links with #1128
        ignore = (
            [
                "_components.sub_networks.static.obj",
                "_components.links",
                "_components.lines",
            ]
            if n.model is not None
            else []
        )
        assert custom_equals(n, n2, ignore_attrs=ignore)

    def test_779(self):
        """
        Importing from xarray dataset.
        See https://github.com/PyPSA/PyPSA/issues/779.
        """
        n1 = pypsa.Network()
        n1.add("Bus", "bus")
        xarr = n1.export_to_netcdf()
        n2 = pypsa.Network()
        n2.import_from_netcdf(xarr)

    def test_1522(self, tmp_path):
        """
        NetCDF export corrupts dynamic attributes with direct DataFrame assignment.
        See https://github.com/PyPSA/PyPSA/issues/1522.
        """
        fn = tmp_path / "test.nc"

        n = pypsa.Network()
        n.set_snapshots(range(3))
        n.add("Bus", ["bus0", "bus1"])
        n.add("Generator", ["gen0", "gen1"], bus=["bus0", "bus1"], p_nom=100)
        n.add("Link", ["link0", "link1"], bus0=["bus0", "bus1"], bus1=["bus1", "bus0"])

        # Direct assignment without proper column name
        n.generators_t.marginal_cost = pd.DataFrame(
            {"gen0": [10.0, 20.0, 30.0], "gen1": [15.0, 25.0, 35.0]},
            index=n.snapshots,
        )
        n.links_t.marginal_cost = pd.DataFrame(
            {"link0": [1.0, 2.0, 3.0], "link1": [0.5, 1.5, 2.5]},
            index=n.snapshots,
        )

        n.export_to_netcdf(fn)
        m = pypsa.Network(fn)

        assert set(m.generators_t.marginal_cost.columns) == {"gen0", "gen1"}
        assert set(m.links_t.marginal_cost.columns) == {"link0", "link1"}


@pytest.mark.skipif(not tables_installed, reason="PyTables not installed")
class TestHDF5:
    @pytest.mark.parametrize(
        "meta",
        [
            {"test": "test"},
            {"test": "test", "test2": "test2"},
            {"test": {"test": "test", "test2": "test2"}},
        ],
    )
    def test_hdf5_io(self, scipy_network, tmpdir, meta, no_warnings):
        fn = tmpdir / "hdf5_export.h5"
        scipy_network.meta = meta
        scipy_network.export_to_hdf5(fn)
        pypsa.Network(fn)
        reloaded = pypsa.Network(fn)
        assert reloaded.meta == scipy_network.meta

    def test_hdf5_io_Path(self, scipy_network, tmpdir):
        fn = tmpdir / "hdf5_export.h5"
        scipy_network.export_to_hdf5(fn)
        pypsa.Network(fn)

    def test_hdf5_io_piecewise(self, tmpdir, piecewise_network):
        fn = tmpdir / "hdf5_piecewise.h5"
        piecewise_network.export_to_hdf5(fn)
        imported = pypsa.Network(fn)
        assert custom_equals(piecewise_network, imported)

    def test_hdf5_io_multiindexed(self, ac_dc_periods, tmpdir):
        fn = tmpdir / "hdf5_export.h5"
        ac_dc_periods.export_to_hdf5(fn)
        m = pypsa.Network(fn)
        pd.testing.assert_frame_equal(
            m.c.generators.dynamic.p,
            ac_dc_periods.c.generators.dynamic.p,
            check_index_type=False,
            check_column_type=False,
        )

    def test_hdf5_io_shapes(self, ac_dc_shapes, tmpdir):
        fn = tmpdir / "hdf5_export.h5"
        ac_dc_shapes.export_to_hdf5(fn)
        m = pypsa.Network(fn)
        assert_geodataframe_equal(
            m.c.shapes.static,
            ac_dc_shapes.c.shapes.static,
            check_less_precise=True,
        )

    def test_hdf5_io_shapes_with_missing(self, ac_dc_shapes, tmpdir):
        fn = tmpdir / "hdf5_export.h5"
        n = ac_dc_shapes.copy()
        n.c.shapes.static.loc["Manchester", "geometry"] = None
        n.export_to_hdf5(fn)
        m = pypsa.Network(fn)
        assert_geodataframe_equal(
            m.c.shapes.static,
            n.c.shapes.static,
            check_less_precise=True,
        )

    @pytest.mark.skipif(
        sys.version_info < (3, 13) or sys.platform not in ["linux", "darwin"],
        reason="Unstable test in CI. Remove with 1.0",
    )
    def test_io_equality(self, networks_including_solved, tmp_path):
        """
        Test if the network is equal after export and import using HDF5 format.
        """
        n = networks_including_solved
        if n.has_scenarios:
            with pytest.raises(
                NotImplementedError,
                match="Stochastic networks are not supported*",
            ):
                n.export_to_hdf5(tmp_path / "network.h5")
            return
        n.export_to_hdf5(tmp_path / "network.h5")
        n5 = pypsa.Network(tmp_path / "network.h5")
        # Allow difference for solved networks
        # TODO: Remove _components.links with #1128
        ignore = (
            [
                "_components.sub_networks.static.obj",
                "_components.links",
                "_components.lines",
            ]
            if n.model is not None
            else []
        )
        assert custom_equals(n, n5, ignore_attrs=ignore)


@pytest.mark.skipif(not excel_installed, reason="openpyxl not installed")
class TestExcelIO:
    @pytest.mark.parametrize(
        "meta",
        [
            {"test": "test"},
            {"test": "test", "test2": "test2"},
            {"test": {"test": "test", "test2": "test2"}},
        ],
    )
    def test_excel_io(self, scipy_network, tmpdir, meta, no_warnings):
        fn = tmpdir / "excel_export.xlsx"
        scipy_network.meta = meta
        scipy_network.export_to_excel(fn)
        reloaded = pypsa.Network(fn)
        assert reloaded.meta == scipy_network.meta

    def test_excel_io_Path(self, scipy_network, tmpdir):
        fn = tmpdir / "excel_export.xlsx"
        scipy_network.export_to_excel(fn)
        pypsa.Network(fn)

    def test_excel_io_piecewise(self, tmpdir, piecewise_network):
        fn = tmpdir / "excel_piecewise.xlsx"
        piecewise_network.export_to_excel(fn)
        imported = pypsa.Network(fn)
        assert custom_equals(piecewise_network, imported)

    def test_excel_io_datetime(self, tmpdir):
        fn = tmpdir / "temp.xlsx"
        exported_sns = pd.date_range(start="2013-03-01", end="2013-03-02", freq="h")
        n = pypsa.Network()
        n.set_snapshots(exported_sns)
        n.export_to_excel(fn)
        imported_sns = pypsa.Network(fn).snapshots
        assert (imported_sns == exported_sns).all()

    def test_excel_io_multiindexed(self, ac_dc_periods, tmpdir):
        fn = tmpdir / "excel_export.xlsx"
        ac_dc_periods.export_to_excel(fn)
        m = pypsa.Network(fn)
        pd.testing.assert_frame_equal(
            m.c.generators.dynamic.p,
            ac_dc_periods.c.generators.dynamic.p,
            check_index_type=False,
            check_column_type=False,
        )
        pd.testing.assert_frame_equal(
            m.snapshot_weightings,
            ac_dc_periods.snapshot_weightings[m.snapshot_weightings.columns],
            check_dtype=False,  # TODO Remove once validation layer leads to safer types
            check_index_type=False,
        )

    def test_excel_io_shapes(self, ac_dc_shapes, tmpdir):
        fn = tmpdir / "excel_export.xlsx"
        ac_dc_shapes.export_to_excel(fn)
        m = pypsa.Network(fn)
        assert_geodataframe_equal(
            m.c.shapes.static,
            ac_dc_shapes.c.shapes.static,
            check_less_precise=True,
        )

    def test_excel_io_shapes_with_missing(self, ac_dc_shapes, tmpdir):
        fn = tmpdir / "excel_export.xlsx"
        n = ac_dc_shapes.copy()
        n.c.shapes.static.loc["Manchester", "geometry"] = None
        n.export_to_excel(fn)
        m = pypsa.Network(fn)
        assert_geodataframe_equal(
            m.c.shapes.static,
            n.c.shapes.static,
            check_less_precise=True,
        )

    @pytest.mark.skipif(
        sys.version_info < (3, 13) or sys.platform not in ["linux", "darwin"],
        reason="Unstable test in CI. Remove with 1.0",
    )
    def test_io_equality(self, networks_including_solved, tmp_path):
        """
        Test if the network is equal after export and import using Excel format.
        """
        n = networks_including_solved
        if n.has_scenarios:
            with pytest.raises(
                NotImplementedError,
                match="Stochastic networks are not supported*",
            ):
                n.export_to_excel(tmp_path / "network.xlsx")
            return
        n.export_to_excel(tmp_path / "network.xlsx")
        n4 = pypsa.Network(tmp_path / "network.xlsx")
        # Allow difference for solved networks
        # TODO: Remove _components.links with #1128
        ignore = (
            [
                "_components.sub_networks.static.obj",
                "_components.links",
                "_components.lines",
            ]
            if n.model is not None
            else []
        )
        assert custom_equals(n, n4, ignore_attrs=ignore)

    def test_io_time_dependent_efficiencies_excel(self, tmpdir):
        n = pypsa.Network()
        s = [1, 0.95, 0.99]
        n.snapshots = range(len(s))
        n.add("Bus", "bus")
        n.add("Generator", "gen", bus="bus", efficiency=s)
        n.add("Store", "sto", bus="bus", standing_loss=s)
        n.add(
            "StorageUnit",
            "su",
            bus="bus",
            efficiency_store=s,
            efficiency_dispatch=s,
            standing_loss=s,
        )
        fn = tmpdir / "network-time-eff.xlsx"
        n.export_to_excel(fn)
        m = pypsa.Network(fn)
        assert not m.c.stores.dynamic.standing_loss.empty
        assert not m.c.storage_units.dynamic.standing_loss.empty
        assert not m.c.generators.dynamic.efficiency.empty
        assert not m.c.storage_units.dynamic.efficiency_store.empty
        assert not m.c.storage_units.dynamic.efficiency_dispatch.empty
        equal(m.c.stores.dynamic.standing_loss, n.c.stores.dynamic.standing_loss)
        equal(
            m.c.storage_units.dynamic.standing_loss,
            n.c.storage_units.dynamic.standing_loss,
        )
        equal(m.c.generators.dynamic.efficiency, n.c.generators.dynamic.efficiency)
        equal(
            m.c.storage_units.dynamic.efficiency_store,
            n.c.storage_units.dynamic.efficiency_store,
        )
        equal(
            m.c.storage_units.dynamic.efficiency_dispatch,
            n.c.storage_units.dynamic.efficiency_dispatch,
        )

    def test_1268(self, tmpdir):
        """
        Excel import without snapshots sheet should not raise KeyError.
        See https://github.com/PyPSA/PyPSA/issues/1268.
        """
        fn = str(tmpdir / "no_snapshots.xlsx")

        buses = pd.DataFrame({"v_nom": [132]}, index=["bus1"])
        with pd.ExcelWriter(fn, engine="openpyxl") as writer:
            buses.to_excel(writer, sheet_name="buses")

        n = pypsa.Network()
        n.import_from_excel(fn)
        assert len(n.c.buses.static) == 1


@pytest.mark.skipif(
    sys.version_info < (3, 13) or sys.platform not in ["linux", "darwin"],
    reason="Unstable test in CI. Remove with 1.0",
)
def test_io_equality(networks_including_solved, tmp_path):
    """
    Test if the network is equal after export and import.
    """
    n = networks_including_solved
    n.export_to_netcdf(tmp_path / "network.nc")
    n2 = pypsa.Network(tmp_path / "network.nc")
    # Allow difference for solved networks
    # TODO: Remove _components.links with #1128
    ignore = (
        [
            "_components.sub_networks.static.obj",
            "_components.links",
            "_components.lines",
        ]
        if n.model is not None
        else []
    )
    assert custom_equals(n, n2, ignore_attrs=ignore)

    # Only check with supported io formats
    if n.has_scenarios:
        return

    n.export_to_csv_folder(tmp_path / "network")
    n3 = pypsa.Network(tmp_path / "network")
    assert custom_equals(n, n3, ignore_attrs=ignore)

    if excel_installed:
        n.export_to_excel(tmp_path / "network.xlsx")
        n4 = pypsa.Network(tmp_path / "network.xlsx")
        assert custom_equals(n, n4, ignore_attrs=ignore)

    if tables_installed:
        n.export_to_hdf5(tmp_path / "network.h5")
        n5 = pypsa.Network(tmp_path / "network.h5")
        assert custom_equals(n, n5, ignore_attrs=ignore)


@pytest.mark.parametrize(
    "example_network",
    [
        "ac_dc_meshed",
        "storage_hvdc",
        "scigrid_de",
        "model_energy",
    ],
)
def test_examples_consistency(tmp_path, example_network):
    # Round-trip example networks through CSV export/import to catch schema drift
    n = getattr(pypsa.examples, example_network)()
    n.export_to_csv_folder(tmp_path / "network")
    n2 = pypsa.Network(tmp_path / "network")
    assert n.equals(n2, log_mode="strict")


requires_excel = pytest.mark.skipif(
    not excel_installed, reason="openpyxl not installed"
)


@pytest.mark.parametrize("fmt", ["csv", pytest.param("xlsx", marks=requires_excel)])
def test_reexport_drops_removed_components(ac_dc_network, tmp_path, fmt):
    n = ac_dc_network.copy()
    fn = tmp_path / ("network.xlsx" if fmt == "xlsx" else "network")

    def export():
        if fmt == "xlsx":
            n.export_to_excel(fn)
        else:
            n.export_to_csv_folder(fn)

    export()
    n.remove("Generator", n.c.generators.static.index)
    export()

    assert pypsa.Network(fn).generators.empty


@pytest.mark.parametrize(
    ("importer", "path", "error", "match"),
    [
        (
            pypsa.Network.import_from_csv_folder,
            "missing",
            FileNotFoundError,
            "does not exist",
        ),
        pytest.param(
            pypsa.Network.import_from_excel,
            "missing.xlsx",
            FileNotFoundError,
            "does not exist",
            marks=requires_excel,
        ),
        (
            pypsa.Network.import_from_netcdf,
            "ftp://example.com/n.nc",
            ValueError,
            "Invalid URL",
        ),
    ],
)
def test_import_invalid_path_raises(importer, path, error, match):
    with pypsa.option_context("general.allow_network_requests", True):
        with pytest.raises(error, match=match):
            importer(pypsa.Network(), path)


@requires_excel
def test_excel_from_url(ac_dc_network, tmp_path, monkeypatch):
    import shutil

    local = tmp_path / "network.xlsx"
    ac_dc_network.export_to_excel(local)
    monkeypatch.setattr(
        pypsa.network.io, "urlretrieve", lambda url, fn: shutil.copy(local, fn)
    )

    with pypsa.option_context("general.allow_network_requests", True):
        n = pypsa.Network("https://example.com/network.xlsx")

    assert n.c.generators.static.index.equals(ac_dc_network.c.generators.static.index)


def test_failed_url_retrieval_raises(monkeypatch):
    def fail(url, fn):
        raise OSError("unreachable")

    monkeypatch.setattr(pypsa.network.io, "urlretrieve", fail)
    with pypsa.option_context("general.allow_network_requests", True):
        with pytest.raises(ValueError, match="Failed to retrieve.*unreachable"):
            pypsa.Network("https://example.com/unreachable.nc")


@pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Test requires Python 3.12 or higher"
)
@pytest.mark.skipif(
    Version(pd.__version__) >= Version("3.1"),
    reason="pandapower does not yet support pandas>=3.1",
)
@pytest.mark.parametrize("use_pandapower_index", [True, False])
@pytest.mark.parametrize("extra_line_data", [True, False])
def test_import_from_pandapower_network(
    pandapower_custom_network,
    pandapower_cigre_network,
    extra_line_data,
    use_pandapower_index,
):
    nets = [pandapower_custom_network, pandapower_cigre_network]
    for net in nets:
        n = pypsa.Network()
        n.import_from_pandapower_net(
            net,
            use_pandapower_index=use_pandapower_index,
            extra_line_data=extra_line_data,
        )
        assert len(n.c.buses.static) == len(net.bus)
        assert len(n.c.generators.static) == (
            len(net.gen) + len(net.sgen) + len(net.ext_grid)
        )
        assert len(n.loads) == len(net.load)
        assert len(n.c.transformers.static) == len(net.trafo)
        assert len(n.c.shunt_impedances.static) == len(net.shunt)


def test_io_time_dependent_efficiencies(tmpdir):
    n = pypsa.Network()
    s = [1, 0.95, 0.99]
    n.snapshots = range(len(s))
    n.add("Bus", "bus")
    n.add("Generator", "gen", bus="bus", efficiency=s)
    n.add("Store", "sto", bus="bus", standing_loss=s)
    n.add(
        "StorageUnit",
        "su",
        bus="bus",
        efficiency_store=s,
        efficiency_dispatch=s,
        standing_loss=s,
    )

    fn = tmpdir / "network-time-eff.nc"
    n.export_to_netcdf(fn)
    m = pypsa.Network(fn)

    assert not m.c.stores.dynamic.standing_loss.empty
    assert not m.c.storage_units.dynamic.standing_loss.empty
    assert not m.c.generators.dynamic.efficiency.empty
    assert not m.c.storage_units.dynamic.efficiency_store.empty
    assert not m.c.storage_units.dynamic.efficiency_dispatch.empty

    equal(m.c.stores.dynamic.standing_loss, n.c.stores.dynamic.standing_loss)
    equal(
        m.c.storage_units.dynamic.standing_loss, n.c.storage_units.dynamic.standing_loss
    )
    equal(m.c.generators.dynamic.efficiency, n.c.generators.dynamic.efficiency)
    equal(
        m.c.storage_units.dynamic.efficiency_store,
        n.c.storage_units.dynamic.efficiency_store,
    )
    equal(
        m.c.storage_units.dynamic.efficiency_dispatch,
        n.c.storage_units.dynamic.efficiency_dispatch,
    )


def test_sort_attrs():
    """Ensure _sort_attrs preserves attribute order semantics."""
    from pypsa.network.io import _sort_attrs

    axis_labels = pd.Index(["c", "a", "b", "d"])
    attrs_list = ["a", "b", "c"]
    ordered = _sort_attrs(axis_labels, attrs_list)
    assert list(ordered) == ["a", "b", "c", "d"]

    # Ignore attributes that are not present on the axis
    attrs_list = ["a", "x", "b", "y"]
    ordered = _sort_attrs(axis_labels, attrs_list)
    assert list(ordered) == ["a", "b", "c", "d"]

    # Missing attrs_list should leave order untouched
    ordered = _sort_attrs(axis_labels, [])
    assert ordered.equals(axis_labels)

    # Empty axis behaves like a no-op
    empty_axis = pd.Index([])
    ordered = _sort_attrs(empty_axis, ["a", "b"])
    assert ordered.equals(empty_axis)

    # Works with non-unique Index types (e.g. MultiIndex)
    axis_labels = pd.MultiIndex.from_product([["a", "b"], ["x", "y"]])
    attrs_list = pd.MultiIndex.from_product([["b", "a"], ["y"]])
    ordered = _sort_attrs(axis_labels, attrs_list)
    assert list(ordered) == [
        ("b", "y"),
        ("a", "y"),
        ("a", "x"),
        ("b", "x"),
    ]


def test_version_warning(caplog, tmp_path):
    # Assert no info logged with "version"
    n = pypsa.examples.ac_dc_meshed()
    assert "Importing network from PyPSA version" not in caplog.text

    n._pypsa_version = "0.10.0"
    fn = tmp_path / "test.nc"
    n.export_to_netcdf(fn)
    pypsa.Network(fn)
    assert "Importing network from PyPSA version v0.10.0" in caplog.text


def test_netcdf_omit_mirrored_p1_roundtrip(tmp_path):
    n = pypsa.Network(snapshots=[0, 1, 2])
    n.add("Bus", ["a", "b", "c"], v_nom=[110.0, 110.0, 20.0])
    n.add("Generator", "g", bus="a", p_nom=100, marginal_cost=10)
    n.add("Load", "l", bus="c", p_set=[30, 40, 50])
    n.add("Line", "ab", bus0="a", bus1="b", x=0.1, s_nom=100)
    n.add("Transformer", "bc", bus0="b", bus1="c", x=0.1, s_nom=100)
    n.optimize()

    # Default keeps p1
    fn_default = tmp_path / "default.nc"
    ds_default = n.export_to_netcdf(fn_default)
    assert "lines_t_p1" in ds_default.data_vars
    assert "transformers_t_p1" in ds_default.data_vars
    assert "mirrored_p1" not in ds_default.attrs

    # omit_mirrored_p1=True drops mirrored p1 and restores it on import
    fn_omit = tmp_path / "omit.nc"
    ds_omit = n.export_to_netcdf(fn_omit, omit_mirrored_p1=True)
    assert "lines_t_p1" not in ds_omit.data_vars
    assert "transformers_t_p1" not in ds_omit.data_vars
    assert "lines_t_p1_i" not in ds_omit.coords
    assert "transformers_t_p1_i" not in ds_omit.coords
    assert set(ds_omit.attrs["mirrored_p1"]) >= set('["lines", "transformers"]')

    n_reloaded = pypsa.Network(fn_omit)
    pd.testing.assert_frame_equal(
        n_reloaded.c.lines.dynamic.p1, n.c.lines.dynamic.p1, check_column_type=False
    )
    pd.testing.assert_frame_equal(
        n_reloaded.c.transformers.dynamic.p1,
        n.c.transformers.dynamic.p1,
        check_column_type=False,
    )

    # Also works from an in-memory xarray.Dataset
    n_from_ds = pypsa.Network()
    n_from_ds.import_from_netcdf(ds_omit)
    pd.testing.assert_frame_equal(
        n_from_ds.c.lines.dynamic.p1, n.c.lines.dynamic.p1, check_column_type=False
    )


def test_netcdf_omit_mirrored_p1_keeps_lossy_flows(tmp_path):
    n = pypsa.Network(snapshots=[0, 1])
    n.add("Bus", ["a", "b"], v_nom=110.0)
    n.add("Generator", "g", bus="a", control="Slack", p_set=50)
    n.add("Load", "l", bus="b", p_set=[40, 50])
    n.add("Line", "ab", bus0="a", bus1="b", r=1.0, x=5.0, s_nom=100)
    n.pf()

    fn = tmp_path / "lossy.nc"
    ds = n.export_to_netcdf(fn, omit_mirrored_p1=True)
    assert "lines_t_p1" in ds.data_vars
    assert "mirrored_p1" not in ds.attrs

    n_reloaded = pypsa.Network(fn)
    pd.testing.assert_frame_equal(
        n_reloaded.c.lines.dynamic.p1, n.c.lines.dynamic.p1, check_column_type=False
    )
