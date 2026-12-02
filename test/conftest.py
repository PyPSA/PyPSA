# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import importlib
import importlib.util
import logging
import shutil
import sys
import tempfile
import warnings
from importlib.util import find_spec
from pathlib import Path

import geopandas as gpd
import linopy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from linopy import Constraint, Variable
from shapely.geometry import Polygon

import pypsa
from pypsa._linopy_compat import V1_ONLY
from pypsa.constants import DEFAULT_EPSG
from pypsa.version import __version_base__

EXAMPLE_NETWORKS = Path(__file__).parents[1] / "examples" / "networks"

# datarecord is an optional extra that is not installed on Python 3.11.
collect_ignore_glob = (
    ["test_io_datarecord*.py"] if importlib.util.find_spec("datarecord") is None else []
)


_EXAMPLE_CACHE: dict = {}


def _install_example_cache():
    """Serve the in-repo example networks to `pypsa.examples` instead of the web.

    Called from `pytest_configure` so module-level loads during collection
    (e.g. `test_docs.py`) are redirected too. Runs once per xdist worker.
    """
    root = Path(tempfile.mkdtemp(prefix="pypsa-examples-"))
    folder = root / f"v{__version_base__}"
    folder.mkdir()
    for name in (
        "ac-dc-meshed",
        "storage-hvdc",
        "scigrid-de",
        "model-energy",
        "stochastic-network",
    ):
        src = EXAMPLE_NETWORKS / name / f"{name}.nc"
        shutil.copy(src, folder / f"{name.replace('-', '_')}.nc")
    _EXAMPLE_CACHE["root"] = root
    _EXAMPLE_CACHE["original"] = pypsa.examples._cache_root
    pypsa.examples._cache_root = lambda: root


def pytest_unconfigure(config):
    if "root" in _EXAMPLE_CACHE:
        pypsa.examples._cache_root = _EXAMPLE_CACHE.pop("original")
        shutil.rmtree(_EXAMPLE_CACHE.pop("root"))


SPEC_MODULES = [
    "test_composites.py",
    "test_optimization_overrides.py",
    "test_optimization_spec.py",
    "test_optimization_spec_equivalence.py",
    "test_registries.py",
]
HAS_SPEC = find_spec("mathspec") is not None and hasattr(linopy.Model, "from_spec")
collect_ignore = [] if HAS_SPEC else SPEC_MODULES


@pytest.fixture(scope="module")
def spec_formulation():
    """Build models with the experimental spec formulation."""
    with pypsa.option_context("params.optimize.formulation", "spec"):
        yield


def built_rows(
    item: Variable | Constraint, values: xr.DataArray | None = None
) -> xr.DataArray:
    """Return `values`, by default the labels of `item`, on the rows the model builds."""
    values = item.labels if values is None else values
    return values.where(item.labels != -1, drop=True)


def stored_entries(n: pypsa.Network, kind: str) -> dict:
    """Return the entries `n` stores for the registry `kind`, to write past its checks."""
    return n._registries.setdefault(kind, {})


@pytest.fixture(autouse=True)
def reset_future_warnings():
    """Let the once-per-process future flag warnings fire again in every test."""
    from pypsa import _future

    _future._warned.clear()


@pytest.fixture
def restore_options_module():
    """Re-import `_options` after each test and rebind pypsa's references.

    Opt-in for tests that reload the module (env var tests), which would
    otherwise leak their state. The session-wide options set in
    `pytest_configure` (`--new-components-api`, `--linopy-sparse`) are carried
    over.
    """
    components_api = pypsa.options.future.components_api
    model_kwargs = pypsa.options.params.optimize.model_kwargs
    yield
    from pypsa import _options

    importlib.reload(_options)
    _options.options.future.components_api = components_api
    _options.options.params.optimize.model_kwargs = model_kwargs

    pypsa.options = _options.options
    pypsa.get_option = _options.options.get_option
    pypsa.set_option = _options.options.set_option
    pypsa.reset_option = _options.options.reset_option
    pypsa.option_context = _options.option_context
    for mod_name, mod in sys.modules.items():
        if mod_name.startswith("pypsa.") and hasattr(mod, "options"):
            mod.options = _options.options


@pytest.fixture
def no_warnings():
    """Fail if any Python warning or logging warning is emitted."""
    allowed = {"does not exist, creating it"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("default", category=ResourceWarning)
        # numpy>=2.5 deprecations not yet handled by netCDF4 and matplotlib
        warnings.filterwarnings(
            "ignore",
            "Setting the shape on a NumPy array has been deprecated",
            DeprecationWarning,
        )
        warnings.filterwarnings(
            "ignore",
            "The 'generic' unit for NumPy timedelta is deprecated",
            DeprecationWarning,
        )
        handler = logging.Handler()
        handler.setLevel(logging.WARNING)
        handler.emit = lambda record: (
            None
            if any(s in record.getMessage() for s in allowed)
            else (_ for _ in ()).throw(
                AssertionError(f"Unexpected log warning: {record.getMessage()}")
            )
        )
        logging.root.addHandler(handler)
        yield
        logging.root.removeHandler(handler)


@pytest.fixture(autouse=True)
def _set_test_options():
    """Ensure test-specific options are set before each test."""
    pypsa.options.debug.runtime_verification = True
    # Unset future flags keep the current behaviour without warning
    for name in pypsa.options.future._children:
        if pypsa.options.get_option(f"future.{name}") is None:
            pypsa.options.set_option(f"future.{name}", False)
    return


@pytest.fixture(autouse=True)
def close_matplotlib_figures():
    """Close all matplotlib figures before and after each test."""
    plt.close("all")
    yield
    plt.close("all")


def pytest_addoption(parser):
    """Add custom pytest command line options."""
    parser.addoption(
        "--new-components-api",
        action="store_true",
        default=False,
        help="Activate the new components API (options.future.components_api)",
    )
    parser.addoption(
        "--linopy-sparse",
        action="store_true",
        default=False,
        help="Build optimization models on linopy's sparse backend",
    )
    parser.addoption(
        "--test-docs",
        action="store_true",
        default=False,
        help="Run documentation tests (doctest tests)",
    )
    parser.addoption(
        "--fix-notebooks",
        action="store_true",
        default=False,
        help="Auto-fix notebook issues found during validation (self-healing mode)",
    )
    parser.addoption(
        "--run-plot-tests",
        action="store_true",
        default=False,
        help="Run the matplotlib image comparison tests (mpl_image_compare)",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run tests marked slow",
    )


def pytest_configure(config):
    """Configure pytest session with custom options."""
    _install_example_cache()
    if config.getoption("--new-components-api"):
        pypsa.options.future.components_api = True
    if config.getoption("--linopy-sparse"):
        if not V1_ONLY:
            linopy.options.set_value(semantics="v1")
        pypsa.options.params.optimize.model_kwargs = {"sparse": True}
        config.addinivalue_line(
            "filterwarnings", "default::linopy.constants.PerformanceWarning"
        )


def _skip_classic_layout_tests(items):
    """Skip the tests of the classic model layout when the spec formulation is the default."""
    if pypsa.options.params.optimize.formulation != "spec":
        return
    listed = Path(__file__).parent / "data" / "classic_layout_tests.txt"
    lines = listed.read_text().splitlines()
    ids = {line for line in lines if line and not line.startswith("#")}
    skip = pytest.mark.skip(reason="asserts the layout of the classic model")
    for item in items:
        if item.nodeid.removeprefix("test/").split("[")[0] in ids:
            item.add_marker(skip)


def pytest_collection_modifyitems(config, items):
    """Skip image comparison tests and slow tests unless their options are given."""
    _skip_classic_layout_tests(items)
    skip_plots = pytest.mark.skip(
        reason="Need --run-plot-tests option to run plot image tests"
    )
    skip_slow = pytest.mark.skip(reason="Need --run-slow option to run slow tests")
    for item in items:
        if "mpl_image_compare" in item.keywords and not config.getoption(
            "--run-plot-tests"
        ):
            item.add_marker(skip_plots)
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(skip_slow)


COMPONENT_NAMES = [
    "sub_networks",
    "buses",
    "carriers",
    "global_constraints",
    "lines",
    "line_types",
    "transformers",
    "transformer_types",
    "links",
    "loads",
    "generators",
    "storage_units",
    "stores",
    "shunt_impedances",
    "shapes",
]


@pytest.fixture(params=COMPONENT_NAMES)
def component_name(request):
    return request.param


# Example Networks


@pytest.fixture
def ac_dc_network():
    return pypsa.examples.ac_dc_meshed()


@pytest.fixture
def storage_hvdc_network():
    return pypsa.examples.storage_hvdc()


@pytest.fixture
def scigrid_de_network():
    return pypsa.examples.scigrid_de()


@pytest.fixture
def model_energy_network():
    return pypsa.examples.model_energy()


@pytest.fixture
def stochastic_network():
    return pypsa.examples.stochastic_network()


# AC-DC-Meshed types


@pytest.fixture
def ac_dc_solved():
    n = pypsa.examples.ac_dc_meshed()
    n.optimize()
    n.model.solver_model = None
    return n


@pytest.fixture
def ac_dc_periods(ac_dc_network):
    n = ac_dc_network
    n.snapshots = pd.MultiIndex.from_product([[2013], n.snapshots])
    n.investment_periods = [2013]
    gens_i = n.c.generators.static.index
    rng = np.random.default_rng()  # Create a random number generator
    n.c.generators.dynamic.p[gens_i] = rng.random(size=(len(n.snapshots), len(gens_i)))
    return n


@pytest.fixture
def ac_dc_stochastic():
    n = pypsa.examples.ac_dc_meshed()
    n.set_scenarios({"low": 0.3, "high": 0.7})
    return n


AC_DC_MESHED_TYPES = [
    "ac_dc_network",
    "ac_dc_solved",
    "ac_dc_periods",
    "ac_dc_stochastic",
]


@pytest.fixture(params=AC_DC_MESHED_TYPES)
def ac_dc_types(request):
    return request.getfixturevalue(request.param)


# AC-DC-Meshed results


@pytest.fixture
def ac_dc_network_r():
    csv_folder = Path(__file__).parent / "data" / "ac-dc-meshed" / "results-lopf"
    return pypsa.Network(csv_folder)


@pytest.fixture
def ac_dc_stochastic_r(ac_dc_network_r):
    n = ac_dc_network_r.copy()
    n.set_scenarios({"low": 0.3, "high": 0.7})
    return n


@pytest.fixture
def ac_dc_shapes(ac_dc_network):
    n = ac_dc_network

    # Create bounding boxes around points
    def create_bbox(x, y, delta=0.1):
        return Polygon(
            [
                (x - delta, y - delta),
                (x - delta, y + delta),
                (x + delta, y + delta),
                (x + delta, y - delta),
            ]
        )

    bboxes = n.c.buses.static.apply(lambda row: create_bbox(row["x"], row["y"]), axis=1)

    # Convert to GeoSeries
    geo_series = gpd.GeoSeries(bboxes, crs=DEFAULT_EPSG)

    # Shape names must not clash with the load names, which are also bus names
    shape_names = "shape " + geo_series.index
    n.add(
        "Shape",
        name=shape_names,
        geometry=geo_series.set_axis(shape_names),
        idx=geo_series.index,
        component="Bus",
    )

    return n


# Other network fixtures


@pytest.fixture
def scipy_network():
    n = pypsa.examples.scigrid_de()
    n.c.generators.static.control = "PV"
    g = n.c.generators.static[n.c.generators.static.bus == "492"]
    n.c.generators.static.loc[g.index, "control"] = "PQ"
    n.calculate_dependent_values()
    n.determine_network_topology()
    return n


@pytest.fixture
def network_only_component_names():
    n = pypsa.Network()
    n.add("Bus", "bus1", x=0, y=0)
    n.add("Bus", "bus2", x=1, y=0)
    n.add("Bus", "bus3", x=0, y=1)
    # Add components with no extra data
    n.add("Carrier", "carrier1")
    n.add("Carrier", "carrier2")
    return n


# Other fixture collections
UNSOLVED_NETWORKS = [
    "ac_dc_network",
    "scigrid_de_network",
    "storage_hvdc_network",
    "model_energy_network",
    "stochastic_network",
    "network_only_component_names",
]

SOLVED_NETWORKS = [
    "ac_dc_solved",
]


@pytest.fixture(params=UNSOLVED_NETWORKS)
def networks(request):
    return request.getfixturevalue(request.param)


@pytest.fixture(params=UNSOLVED_NETWORKS + SOLVED_NETWORKS)
def networks_including_solved(request):
    return request.getfixturevalue(request.param)


# Network collections


@pytest.fixture(scope="module")
def multiport_process_network():
    n = pypsa.Network()
    n.set_snapshots([0, 1, 2])
    for c in ["AC", "H2", "heat", "electrolyser"]:
        n.add("Carrier", c)
    n.add("Bus", "elec", carrier="AC")
    n.add("Bus", "h2", carrier="H2")
    n.add("Bus", "heat", carrier="heat")
    n.add("Generator", "gen", bus="elec", carrier="AC", p_nom=200, marginal_cost=10)
    n.add(
        "Process",
        "electrolyser",
        bus0="elec",
        bus1="h2",
        bus2="heat",
        carrier="electrolyser",
        rate0=-1,
        rate1=0.7,
        rate2=0.2,
        p_nom=100,
    )
    n.add("Load", "h2_load", bus="h2", carrier="H2", p_set=50)

    def _df(data):
        df = pd.DataFrame(data, index=n.snapshots)
        df.columns.name = "name"
        return df

    p = _df({"electrolyser": [80.0, 60.0, 70.0]})
    n.c.processes.dynamic["p"] = p
    n.c.processes.dynamic["p0"] = p.copy()
    n.c.processes.dynamic["p1"] = -p * 0.7
    n.c.processes.dynamic["p2"] = -p * 0.2
    n.c.generators.dynamic["p"] = _df({"gen": [130.0, 110.0, 120.0]})
    n.c.loads.dynamic["p"] = _df({"h2_load": [50.0, 50.0, 50.0]})
    n.c.buses.dynamic["marginal_price"] = _df(
        {
            "elec": [50.0, 40.0, 45.0],
            "h2": [100.0, 90.0, 95.0],
            "heat": [30.0, 25.0, 28.0],
        }
    )
    return n


@pytest.fixture
def network_collection(ac_dc_network_r):
    return pypsa.NetworkCollection(
        [ac_dc_network_r],
        index=pd.MultiIndex.from_tuples([("a", 2030)], names=["scenario", "year"]),
    )


# Pandapower networks
@pytest.fixture(scope="module")
def pandapower_custom_network():
    pp = pytest.importorskip("pandapower", reason="pandapower not installed")
    net = pp.create_empty_network()
    bus1 = pp.create_bus(net, vn_kv=20.0, name="Bus 1")
    bus2 = pp.create_bus(net, vn_kv=0.4, name="Bus 2")
    bus3 = pp.create_bus(net, vn_kv=0.4, name="Bus 3")
    # create bus elements
    pp.create_ext_grid(net, bus=bus1, vm_pu=1.02, name="Grid Connection")
    pp.create_load(net, bus=bus3, p_mw=0.100, q_mvar=0.05, name="Load")
    pp.create_shunt(net, bus=bus3, p_mw=0.02, q_mvar=0.05, name="Shunt")
    # create branch elements
    pp.create_transformer(
        net, hv_bus=bus1, lv_bus=bus2, std_type="0.4 MVA 20/0.4 kV", name="Trafo"
    )
    pp.create_line(
        net,
        from_bus=bus2,
        to_bus=bus3,
        length_km=0.1,
        std_type="NAYY 4x50 SE",
        name="Line",
    )
    return net


@pytest.fixture(scope="module")
def pandapower_cigre_network():
    try:
        import pandapower.networks as pn
    except ImportError:
        pytest.skip("pandapower not installed")
    return pn.create_cigre_network_mv(with_der="all")


# Complex stochastic network


@pytest.fixture
def stochastic_benchmark_network():
    """
    Create a network for benchmarking stochastic problems.
    This optimization problem is also uploaded to the pypsa examples repository
    with stochastic problem solved in two ways: out-of-the-box using PyPSA
    functionality and hardcoded using linopy.
    """
    # Configuration
    GAS_PRICE = 40  # Default scenario
    FREQ = "3h"
    LOAD_MW = 1
    TS_URL = "https://data.pypsa.org/tests/pypsa/time-series-lecture-2.csv"

    # Technology specs
    TECH = {
        "solar": {"profile": "solar", "inv": 1e6, "m_cost": 0.01},
        "wind": {"profile": "onwind", "inv": 2e6, "m_cost": 0.02},
        "gas": {"inv": 7e5, "eff": 0.6},
        "lignite": {"inv": 1.3e6, "eff": 0.4, "m_cost": 130},
    }
    FOM, DR, LIFE = 3.0, 0.03, 25

    for cfg in TECH.values():
        cfg["fixed_cost"] = (pypsa.costs.annuity(DR, LIFE) + FOM / 100) * cfg["inv"]

    # Load time series data from URL - same as in the original script
    ts = pd.read_csv(TS_URL, index_col=0, parse_dates=True).resample(FREQ).asfreq()

    n = pypsa.Network()
    n.set_snapshots(ts.index)
    n.snapshot_weightings = pd.Series(int(FREQ[:-1]), index=ts.index)

    n.add("Bus", "DE")
    n.add("Load", "DE_load", bus="DE", p_set=LOAD_MW)

    for tech in ["solar", "wind"]:
        cfg = TECH[tech]
        n.add(
            "Generator",
            tech,
            bus="DE",
            p_nom_extendable=True,
            p_max_pu=ts[cfg["profile"]],
            capital_cost=cfg["fixed_cost"],
            marginal_cost=cfg["m_cost"],
        )

    for tech in ["gas", "lignite"]:
        cfg = TECH[tech]
        mc = (GAS_PRICE / cfg["eff"]) if tech == "gas" else cfg["m_cost"]
        n.add(
            "Generator",
            tech,
            bus="DE",
            p_nom_extendable=True,
            efficiency=cfg["eff"],
            capital_cost=cfg["fixed_cost"],
            marginal_cost=mc,
        )
    # Set up scenarios
    n.set_scenarios({"low": 0.4, "medium": 0.3, "high": 0.3})

    return n


@pytest.fixture(scope="class")
def piecewise_network() -> pypsa.Network:
    n = pypsa.Network()
    n.snapshots = [0, 1]
    n.add("Bus", ["bus0", "bus1"])
    n.add(
        "Generator",
        "gen0",
        bus="bus0",
        p_nom=25,
        marginal_cost={0.0: 0.0, 0.5: 0.6, 1.0: 0.5},
    )
    n.add(
        "Generator",
        "gen1",
        bus="bus1",
        p_nom_extendable=True,
        p_nom_max=1,
        marginal_cost=0.6,
        capital_cost=100,
    )
    n.add(
        "Link",
        "link",
        bus0="bus0",
        bus1="bus1",
        p_nom=30,
        efficiency={0.0: 0.0, 0.5: 0.6, 1.0: 0.7},
        capital_cost=100,
    )
    n.add(
        "StorageUnit",
        "storage0",
        bus="bus0",
        p_nom_extendable=True,
        p_nom_max=2,
        max_hours=4,
        capital_cost=10,
    )
    n.add(
        "StorageUnit",
        "storage1",
        bus="bus1",
        p_nom_extendable=True,
        p_nom_max=20,
        max_hours=4,
        capital_cost={0.0: 0.0, 10: 10, 20: 15},
    )
    n.add("Load", "load", bus="bus1", p_set=[10, 20])
    return n
