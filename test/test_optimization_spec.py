# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import re
from pathlib import Path

import mathspec
import pandas as pd
import pytest
import xarray as xr
import yaml
from linopy import Model

import pypsa
from pypsa.optimization.spec.docs import marker, pages
from pypsa.optimization.spec.layers import SPEC, _rendered, spec
from pypsa.optimization.spec.render import (
    PLACEHOLDERS,
    WORD,
    _merge,
    load,
    renamed,
    renamer,
    render,
    select_formulated,
    snake,
    spec_files,
)
from pypsa.optimization.spec.sources import (
    _SOURCES,
    SpecSources,
    _providers,
    source,
)


def test_every_declared_trait_has_one_file():
    declared = {t for c in pypsa.Network().components.values() for t in c._traits}
    stated = {path.name.removesuffix(".yaml") for path in (SPEC / "traits").iterdir()}
    assert declared == stated


def test_every_trait_serves_more_than_one_component():
    traits = (path.stem for path in (SPEC / "traits").iterdir())
    assert all(len(select_formulated(pypsa.Network(), t)) > 1 for t in traits)


def _generic(c: pypsa.components.Components) -> dict[tuple[str, str], str]:
    data = load(SPEC / "components" / f"{snake(c.name)}.yaml", lambda n: n)[0]
    unit = re.compile(rf"\b{snake(c.name)}\b")

    def generic(text: str) -> str:
        return unit.sub("UNIT", text.replace(c.list_name, "COMPONENT"))

    return {
        (section, generic(k)): generic(
            yaml.safe_dump(
                {f: v for f, v in entry.items() if f != "description"}
                if isinstance(entry, dict)
                else entry
            )
        )
        for section, body in data.items()
        if section not in {"given", "dimensions", "mappings", "macros"}
        for k, entry in body.items()
    }


KNOWN_ALIKE: dict[tuple[str, str, tuple[str, ...]], str] = {
    ("expressions", "COMPONENT_injection", ("Generator", "Store")): (
        "the shared traits oneport and dispatch also serve Load, StorageUnit, "
        "Link and Process, whose injections differ"
    ),
}


def test_no_entry_is_stated_alike_in_two_component_files():
    stated: dict[tuple[str, str, str], list[str]] = {}
    for c in select_formulated(pypsa.Network()):
        for key, body in _generic(c).items():
            stated.setdefault((*key, body), []).append(c.name)
    alike = {
        (*key[:2], tuple(names)) for key, names in stated.items() if len(names) > 1
    }
    assert alike == KNOWN_ALIKE.keys()


@pytest.mark.parametrize(
    ("component", "name", "renamed"),
    [
        ("StorageUnit", "COMPONENT_NOM", "storage_units_p_nom"),
        ("Store", "COMPONENT_LEVEL_initial", "stores_e_initial"),
        ("Link", "COMPONENT_port_UNIT", "links_port_link"),
        ("Line", "COMPONENT_NOM_lower", "lines_s_nom_lower"),
        ("Store", "COMPONENT_has_unit_years", "stores_has_unit_years"),
        ("Generator", "snapshot_period", "snapshot_period"),
    ],
)
def test_a_placeholder_takes_the_value_of_the_component(component, name, renamed):
    assert renamer(pypsa.Network().components[component])(name) == renamed


def test_a_placeholder_without_value_fails():
    with pytest.raises(KeyError, match="POWER"):
        renamer(pypsa.Network().components["Line"])("COMPONENT_POWER")


def test_no_placeholder_is_a_mathspec_keyword():
    assert PLACEHOLDERS.isdisjoint({"AND", "OR", "NOT"})


@pytest.fixture
def bare_spec(tmp_path: Path) -> Path:
    for folder in ("traits", "components"):
        (tmp_path / folder).mkdir()
    for _, files in spec_files():
        for path in ["system.yaml", *files.values()]:
            (tmp_path / path).write_text("{}")
    return tmp_path


@pytest.mark.parametrize(
    "path", ["system.yaml", "traits/ramping.yaml", "components/load.yaml"]
)
def test_a_spec_without_a_file_it_needs_fails(bare_spec, path):
    (bare_spec / path).unlink()
    with pytest.raises(FileNotFoundError, match=f"has no {path}"):
        render(bare_spec)


def test_a_trait_description_takes_the_names_of_the_component(bare_spec):
    (bare_spec / "traits" / "multiport.yaml").write_text(
        "dimensions:\n  UNIT_port: {}\nparameters:\n  COMPONENT_COEF_x:\n"
        "    dims: [UNIT_port]\n    description: the `COEF` of a `UNIT` port\n"
    )
    spec = render(bare_spec)[0]
    assert spec.parameters["links_efficiency_x"].description == (
        "the `efficiency` of a `link` port"
    )
    assert spec.parameters["processes_rate_x"].description == (
        "the `rate` of a `process` port"
    )


@pytest.mark.parametrize(
    ("trait", "component"),
    [(t, c.name) for c in select_formulated(pypsa.Network()) for t in c._traits],
)
def test_a_trait_is_a_spec_of_its_own(trait, component):
    c = pypsa.Network().components[component]
    rename = renamer(c)
    fragment = load(SPEC / "traits" / f"{trait}.yaml", rename)[0]
    spec = mathspec.rename(fragment, rename)
    assert snake(c.name) in spec.dimensions
    rendered = mathspec.to_spec(renamed(fragment, rename))
    assert rendered.to_dict() == renamed(spec.to_dict(), rename), (
        "the render renames a trait as mathspec.rename does, descriptions included"
    )


@pytest.mark.parametrize("luc", [False, True])
@pytest.mark.parametrize("section", ["variables", "constraints"])
def test_a_key_is_in_snake_case(section, luc):
    keys = getattr(_rendered(luc)[0], section)
    snake_case = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")
    assert [k for k in keys if not snake_case.fullmatch(k)] == []


def test_the_built_model_names_its_entries_by_their_spec_keys(ac_dc_network):
    s = ac_dc_network.optimize.spec()
    m = ac_dc_network.optimize.create_model()
    curves = tuple(f"{k}_" for k in s.piecewise)
    assert set(m.variables) - {"objective_constant"} <= set(s.variables)
    assert {k for k in m.constraints if not k.startswith(curves)} <= set(s.constraints)


@pytest.mark.parametrize(
    ("section", "rule", "error"),
    [
        ("constraints", "none", None),
        ("constraints", "largest", "rules \\['largest'\\]"),
        ("variables", "objective", None),
        ("variables", "cycle", "rules \\['cycle'\\] in `variables`"),
        ("piecewise", "objective", None),
        ("piecewise", "carrier", "rules \\['carrier'\\] in `piecewise`"),
    ],
)
def test_an_entry_states_its_scaling_rule_apart_from_the_spec(
    tmp_path, section, rule, error
):
    path = tmp_path / "fragment.yaml"
    path.write_text(f"{section}:\n  COMPONENT_x:\n    scaling: {rule}\n    dims: []\n")
    rename = renamer(pypsa.Network().components["Generator"])
    if error:
        with pytest.raises(ValueError, match=error):
            load(path, rename)
        return
    data, scalings = load(path, rename)
    assert scalings == {(section, "generators_x"): rule}
    assert data[section]["COMPONENT_x"] == {"dims": []}


SHARED = {
    "dimensions": {"bus": {"description": "nodes"}},
    "parameters": {"p": {}},
    "macros": {"m": {"args": ["x"], "template": "2 * x"}},
}


def test_a_merge_drops_given_and_keeps_a_shared_entry_stated_alike():
    spec = {k: dict(v) for k, v in SHARED.items()}
    fragment = {
        "dimensions": {"bus": {}},
        "macros": {"m": {"args": ["x"], "template": "2 * x"}},
        "given": {"parameters": {"q": {}}},
    }
    _merge(spec, fragment, "f")
    assert spec == SHARED


@pytest.mark.parametrize(
    ("fragment", "section"),
    [
        ({"dimensions": {"bus": {"dtype": "int"}}}, "dimensions"),
        ({"parameters": {"p": {}}}, "parameters"),
        ({"macros": {"m": {"args": ["x"], "template": "3 * x"}}}, "macros"),
    ],
)
def test_a_merge_refuses_an_entry_stated_twice(fragment, section):
    with pytest.raises(ValueError, match=f"f declares \\['\\w+'\\] in `{section}`"):
        _merge({k: dict(v) for k, v in SHARED.items()}, fragment, "f")


@pytest.mark.parametrize("key", ["snapshot.period", "COMPONENT_active"])
def test_a_source_key_takes_one_derivation(key):
    with pytest.raises(ValueError, match="already"):
        source(key)(lambda s, name: None)


def test_a_source_name_takes_one_derivation(monkeypatch):
    monkeypatch.setitem(_SOURCES, "generators_active", lambda s, name: None)
    with pytest.raises(ValueError, match="generators_active has two derivations"):
        _providers(select_formulated(pypsa.Network()), {"generators_active"})


def test_a_subclass_extends_the_source_registry(ac_dc_network):
    class Extended(SpecSources):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            extra = {"COMPONENT_tag": lambda s, name, c: s.filled(name, 2.0)}
            self._providers = _providers(
                self.units.values(), self._keys, _SOURCES | extra
            )

    n = ac_dc_network
    s = mathspec.override(
        spec(), [{"parameters": {"generators_tag": {"dims": ["generator"]}}}]
    )
    assert (Extended(n, s, n.snapshots, n.snapshots)["generators_tag"] == 2.0).all()
    with pytest.raises(NotImplementedError):
        SpecSources(n, s, n.snapshots, n.snapshots)["generators_tag"]


@pytest.mark.parametrize(
    ("name", "error", "match"),
    [
        (
            "stores_e_nom_maxx",
            NotImplementedError,
            "Store has no attribute 'e_nom_maxx'",
        ),
        ("stores_marginal_cost_storage", ValueError, "varies by snapshot"),
    ],
)
def test_a_parameter_of_a_component_without_units_is_checked(
    ac_dc_network, name, error, match
):
    n = ac_dc_network
    assert n.c.stores.static.empty
    s = mathspec.override(spec(), [{"parameters": {name: {"dims": ["store"]}}}])
    with pytest.raises(error, match=match):
        SpecSources(n, s, n.snapshots, n.snapshots)[name]


@pytest.mark.parametrize("runtime_verification", [False, True])
def test_a_parameter_without_the_dim_of_its_units_is_refused(
    ac_dc_network, runtime_verification
):
    n = ac_dc_network
    s = mathspec.override(spec(), [{"parameters": {"generators_weight": {"dims": []}}}])
    sources = SpecSources(n, s, n.snapshots, n.snapshots)
    verification = pypsa.option_context(
        "debug.runtime_verification", runtime_verification
    )
    with verification, pytest.raises(ValueError, match="are not declared"):
        sources["generators_weight"]


def test_ports_of_links_and_processes_share_one_dim():
    n = pypsa.Network(snapshots=range(2))
    n.add("Bus", ["a", "b", "c"])
    n.add("Generator", "g", bus="a", p_nom=100, marginal_cost=1)
    n.add("Load", "l", bus="b", p_set=10)
    curve = {0.0: 0.0, 1.0: 0.5}
    n.add("Link", "link", bus0="a", bus1="b", bus2="c", p_nom=50, efficiency2=curve)
    n.add("Process", "proc", bus0="a", bus1="b", rate0=-1, rate1=curve, p_nom=50)
    m = n.optimize.create_model()
    link, proc = (m.variables[f"{c}_p_piecewise"] for c in ("links", "processes"))
    assert list(link.indexes["port"]) == list(proc.indexes["port"]) == [0, 1, 2]
    live = {
        c: (v.labels != -1).any(["scenario", "snapshot"]).to_series()
        for c, v in [("Link", link), ("Process", proc)]
    }
    assert live["Link"][live["Link"]].index.tolist() == [("link", 2)]
    assert live["Process"][live["Process"]].index.tolist() == [("proc", 1)]


def _two_periods() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.snapshots = pd.MultiIndex.from_product([[2020, 2030], n.snapshots[:5]])
    n.investment_periods = [2020, 2030]
    return n


def _stochastic() -> pypsa.Network:
    n = pypsa.examples.ac_dc_meshed()
    n.set_scenarios({"low": 0.3, "high": 0.7})
    return n


NETWORKS = {
    "ac_dc": pypsa.examples.ac_dc_meshed,
    "stochastic": _stochastic,
    "two_periods": _two_periods,
}


@pytest.fixture(
    scope="module",
    params=[(name, scaling) for name in NETWORKS for scaling in (1.0, 1e-3)],
    ids=lambda param: f"{param[0]}-{param[1]}",
)
def solved(request: pytest.FixtureRequest) -> pypsa.Network:
    name, objective_scaling = request.param
    n = NETWORKS[name]()
    n.optimize(
        multi_investment_periods=n.has_investment_periods,
        include_expressions=True,
        objective_scaling=objective_scaling,
    )
    return n


@pytest.fixture
def ac_dc_two_periods() -> pypsa.Network:
    return _two_periods()


def _pandas(da: xr.DataArray, n: pypsa.Network) -> pd.Series | pd.DataFrame:
    if not n.has_scenarios:
        da = da.squeeze("scenario", drop=True)
    units = [d for d in ("scenario", "name") if d in da.dims]
    if "snapshot" not in da.dims:
        return da.transpose(*units).to_series()
    if len(units) > 1:
        da = da.stack(column=units)
    return da.transpose("snapshot", ...).to_pandas().set_axis(n.snapshots)


@pytest.mark.parametrize(
    ("name", "read"),
    [
        ("generators_p_nom_effective", lambda n: n.c.generators.static.p_nom_opt),
        ("lines_s_monitored", lambda n: n.c.lines.dynamic.p0),
    ],
)
def test_an_expression_reads_the_solution(solved, name, read):
    expected = read(solved)
    result = _pandas(solved.model.expressions[name].solution, solved)
    assert_equal = (
        pd.testing.assert_frame_equal
        if expected.ndim == 2
        else pd.testing.assert_series_equal
    )
    assert_equal(result, expected, check_names=False)


def test_the_total_cost_is_the_objective(solved):
    cost = solved.model.expressions["total_cost"].solution.item()
    assert cost == pytest.approx(solved.objective + solved.objective_constant)


@pytest.mark.parametrize(
    ("name", "variable"),
    [("lines_s_monitored", "lines_s"), ("generators_running_cost", "generators_p")],
)
def test_an_expression_takes_the_dims_of_its_variable(solved, name, variable):
    expr, var = solved.model.expressions[name], solved.model.variables[variable]
    assert expr.coord_dims == var.dims
    xr.testing.assert_equal(expr.coords.to_dataset(), var.coords.to_dataset())


def test_an_override_adds_an_expression_with_a_variable_term(ac_dc_network):
    dims = ["scenario", "snapshot", "generator"]
    added = {
        "generators_twice_p": {"dims": dims, "expression": "2 * generators_p"},
        "generators_twice_p_max_pu": {
            "dims": dims,
            "expression": "2 * generators_p_max_pu",
        },
        "generators_price": {
            "dims": dims,
            "expression": "at(dual(buses_nodal_balance), by=generator[bus])",
        },
    }
    n = ac_dc_network
    n.optimize(include_expressions=True, overrides=[{"expressions": added}])
    built = n.model.expressions
    assert {"generators_twice_p_max_pu", "generators_price"}.isdisjoint(built)
    result = _pandas(built["generators_twice_p"].solution, n)
    pd.testing.assert_frame_equal(
        result, 2 * n.c.generators.dynamic.p, check_names=False
    )


NAMED = {
    "expressions": {
        "generators_links_p_nom": {
            "dims": ["scenario", "generator", "link"],
            "expression": "generators_p_nom_effective + links_p_nom_effective",
        },
        "all_p_nom": {"dims": ["generator"], "expression": "generators_p_nom"},
    },
    "constraints": {
        "generators_bus_p_nom": {
            "dims": ["bus"],
            "expression": "sum(generators_p_nom, over=generator, by=generator[bus]) <= 1e6",
        },
        "country_p_nom": {
            "dims": ["country"],
            "expression": "sum(generators_p_nom, over=generator, by=generator[country]) <= 1e6",
        },
    },
}


@pytest.fixture(scope="module")
def named() -> Model:
    n = pypsa.examples.ac_dc_meshed()
    n.groups.add("country", ["UK", "DE", "NO"])
    return n.optimize.create_model(include_expressions=True, overrides=[NAMED])


@pytest.mark.parametrize(
    ("section", "name", "dims"),
    [
        ("variables", "generators_p", ("name", "scenario", "snapshot")),
        ("expressions", "buses_injection", ("name", "scenario", "snapshot")),
        ("expressions", "generators_injection", ("bus", "scenario", "snapshot")),
        ("expressions", "global_constraints_total", ("name", "scenario")),
        ("expressions", "generators_primary_energy", ("global_constraint", "scenario")),
        ("expressions", "generators_links_p_nom", ("name", "link", "scenario")),
        ("expressions", "all_p_nom", ("generator",)),
        ("constraints", "buses_nodal_balance", ("name", "scenario", "snapshot")),
        ("constraints", "global_constraints_upper", ("name", "scenario")),
        ("constraints", "generators_bus_p_nom", ("bus",)),
        ("constraints", "country_p_nom", ("name",)),
    ],
)
def test_the_table_an_entry_opens_with_names_its_dim_name(named, section, name, dims):
    assert getattr(named, section)[name].coord_dims == dims


def test_an_expression_over_period_and_snapshot_keeps_its_periods(ac_dc_two_periods):
    dims = ["scenario", "snapshot", "period", "generator"]
    body = "generators_p * period_weighting_objective"
    added = {"generators_p_by_period": {"dims": dims, "expression": body}}
    m = ac_dc_two_periods.optimize.create_model(
        multi_investment_periods=True,
        include_expressions=True,
        overrides=[{"expressions": added}],
    )
    period = m.expressions["generators_p_by_period"].coords["period"]
    assert period.dims == ("period",)
    assert period.values.tolist() == [2020, 2030]


PAGES = [
    "index.md",
    *(
        f"traits/{path.name.removesuffix('.yaml')}.md"
        for path in (SPEC / "traits").iterdir()
    ),
    *(f"components/{snake(c.name)}.md" for c in select_formulated(pypsa.Network())),
]
LEGEND_ROW = re.compile(
    r"^\| \$(.+?)\$ \| `(\w+)` \|[^|]*\| (parameter|variable|definition) \|", re.M
)
LONG_SYMBOLS: frozenset[str] = frozenset()


@pytest.mark.parametrize("page", PAGES)
def test_every_trait_and_component_gets_a_page_without_placeholders(page):
    assert not PLACEHOLDERS & set(WORD.findall(pages()[page]))


@pytest.mark.parametrize("page", PAGES)
def test_every_legend_entry_has_a_short_symbol(page):
    rows = LEGEND_ROW.findall(pages()[page])
    assert rows
    long = {name for symbol, name, _ in rows if "\\_" in symbol}
    assert not long - LONG_SYMBOLS


def test_the_symbol_table_gives_each_dimension_its_own_index():
    table = yaml.safe_load((SPEC / "symbols.yaml").read_text())
    indices = [entry["index"] for entry in table["dimensions"].values()]
    assert len(indices) == len(set(indices))
    assert not set(indices) & set(table["names"].values())


GUIDE = Path(__file__).parents[1] / "docs" / "user-guide" / "optimization"
BACKGROUND = '!!! note "Background"'
MARKER = re.compile(r"<!-- md:(spec[\w-]*)(.*?) -->")


def _loose_math(text: str) -> list[str]:
    """Return the lines with display math outside a `Background` note."""
    loose: list[str] = []
    depth: int | None = None
    for line in text.splitlines():
        indent = len(line) - len(line.lstrip())
        if line.strip() and depth is not None and indent <= depth:
            depth = None
        if depth is None and line.strip() == BACKGROUND:
            depth = indent
        elif depth is None and "$$" in line:
            loose.append(line.strip())
    return loose


@pytest.mark.parametrize("page", sorted(p.name for p in GUIDE.glob("*.md")))
def test_a_guide_page_states_the_model_math_only_through_the_spec(page):
    text = (GUIDE / page).read_text()
    assert not _loose_math(text)
    for kind, args in MARKER.findall(text):
        assert marker(kind, args, f"user-guide/optimization/{page}")


@pytest.mark.parametrize(
    ("kind", "args"),
    [
        ("spec", " generators_nonexistent"),
        ("spec-legend", ""),
        ("spec-tabel", " generators_p"),
    ],
)
def test_a_marker_naming_no_entry_fails(kind, args):
    with pytest.raises(ValueError, match="spec has no|No marker"):
        marker(kind, args, "user-guide/optimization/index.md")
