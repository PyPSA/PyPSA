# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import warnings

import pytest
from conftest import HAS_SPEC, stored_entries

import pypsa
from pypsa.optimization.spec import build

SWITCH = "formulation='spec'"


@pytest.fixture(autouse=True)
def classic():
    with pypsa.option_context("params.optimize.formulation", "classic"):
        yield


@pytest.fixture
def n() -> pypsa.Network:
    n = pypsa.Network(snapshots=range(2))
    n.add("Bus", "bus")
    n.add("Generator", "gas", bus="bus", p_nom=10, marginal_cost=50)
    n.add("Load", "load", bus="bus", p_set=5)
    return n


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"overrides": [{"constraints": {"Generator_fix_p_upper": None}}]},
            "overrides",
        ),
        ({"include_expressions": True}, "include_expressions"),
    ],
)
def test_classic_refuses_spec_arguments(n, kwargs, match):
    with pytest.raises(ValueError, match=rf"`{match}`.*{SWITCH}"):
        n.optimize(**kwargs)


@pytest.mark.parametrize(
    ("kind", "match"),
    [("overrides", "stored overrides"), ("composites", "composite types")],
)
def test_classic_refuses_registries(n, kind, match):
    stored_entries(n, kind)["entry"] = {}
    with pytest.raises(ValueError, match=rf"{match} \['entry'\].*{SWITCH}"):
        n.optimize.create_model()


def test_classic_refuses_spec_method(n):
    with pytest.raises(ValueError, match=rf"n.optimize.spec\(\).*{SWITCH}"):
        n.optimize.spec()


def test_unknown_formulation_raises(n):
    with pytest.raises(ValueError, match="Unknown formulation 'other'"):
        n.optimize.create_model(formulation="other")


def test_spec_without_extra_raises(n, monkeypatch):
    monkeypatch.setattr(build.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"pypsa\[spec\]"):
        n.optimize.create_model(formulation="spec")


def test_classic_is_default(n):
    assert pypsa.options._get_node("params.optimize.formulation")._default == "classic"
    m = n.optimize.create_model()
    assert m.variables["Generator-p"].dims == ("snapshot", "name")


@pytest.mark.skipif(not HAS_SPEC, reason="needs the spec extra")
@pytest.mark.parametrize("via_option", [False, True])
def test_spec_warns_once(n, via_option):
    build._warn_experimental.cache_clear()
    with pypsa.option_context(
        "params.optimize.formulation", "spec" if via_option else "classic"
    ):
        kwargs = {} if via_option else {"formulation": "spec"}
        with pytest.warns(build.ExperimentalWarning, match="before PyPSA 2.0"):
            m = n.optimize.create_model(**kwargs)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            n.optimize.create_model(**kwargs)
    assert not [w for w in record if w.category is build.ExperimentalWarning]
    assert m.variables["Generator-p"].dims == ("name", "scenario", "snapshot")
