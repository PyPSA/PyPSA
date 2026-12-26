# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import importlib

import pytest


def test_deprecation_details_are_plain_text():
    """Deprecation messages reach users as warnings, so they carry no doc markup."""
    import ast
    from pathlib import Path

    root = Path(__file__).parent.parent / "pypsa"
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if func != "deprecated":
                continue
            for kw in node.keywords:
                if kw.arg == "details" and isinstance(kw.value, ast.Constant):
                    details = kw.value.value
                    where = f"{path.name}:{node.lineno}"
                    assert "<!--" not in details, where
                    assert "!!!" not in details, where
                    assert details.count("`") % 2 == 0, where


@pytest.mark.parametrize(
    "access", ["from pypsa.optimization.{} import {}", "pypsa.optimization.{}.{}"]
)
@pytest.mark.parametrize(
    ("module", "name", "hint"),
    [
        ("constraints", "define_nodal_balance_constraints", "buses_nodal_balance"),
        ("constraints", "DEG2RAD", "no replacement"),
        ("constraints", "lookup", "n.optimize.spec"),
        ("optimize", "lookup", "n.optimize.spec"),
        ("constraints", "ENERGY_LIMITS", "no replacement"),
        ("variables", "define_nominal_variables", "generators_p_nom"),
        ("global_constraints", "define_growth_limit", "carriers_growth_limit"),
        ("piecewise", "define_piecewise", "piecewise_options"),
        ("optimize", "define_objective", "total_cost"),
    ],
)
def test_removed_optimization_names(module, name, hint, access):
    namespace = {"pypsa": __import__(f"pypsa.optimization.{module}")}
    with pytest.raises(ImportError, match=rf"(?s)removed in PyPSA 2\.0.*{hint}"):
        exec(access.format(module, name), namespace)


@pytest.mark.parametrize("module", ["constraints", "variables", "piecewise"])
def test_unknown_optimization_name_raises_attribute_error(module):
    module = importlib.import_module(f"pypsa.optimization.{module}")
    assert not hasattr(module, "no_such_name")
