# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Tests for piecewise linear cost curves in the optimisation objective."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

import pypsa


class TestPiecewiseCostsDefine:
    @pytest.fixture
    def convex_marginal_cost_network(self) -> pypsa.Network:
        n = pypsa.Network()
        n.add("Bus", "bus0")
        n.add(
            "Generator",
            "gen",
            bus="bus0",
            p_nom=100,
            marginal_cost=pd.DataFrame(
                {"p_pu": [0.0, 0.5, 1.0], "marginal_cost": [0.0, 1.0, 4.0]}
            ),
        )
        n.add("Load", "load", bus="bus0", p_set=50)
        return n

    @pytest.fixture
    def convex_capital_cost_network(self) -> pypsa.Network:
        n = pypsa.Network()
        n.add("Bus", "bus0")
        n.add(
            "Generator",
            "gen",
            bus="bus0",
            p_nom_extendable=True,
            p_nom_max=100,
            capital_cost=pd.DataFrame(
                {"p_nom": [0.0, 50.0, 100.0], "capital_cost": [0.0, 2.0, 4.0]}
            ),
        )
        n.add("Load", "load", bus="bus0", p_set=50)
        return n

    @pytest.fixture
    def concave_marginal_cost_network(self) -> pypsa.Network:
        n = pypsa.Network()
        n.add("Bus", "bus0")
        n.add(
            "Generator",
            "gen",
            bus="bus0",
            p_nom=100,
            marginal_cost=pd.DataFrame(
                {"p_pu": [0.0, 0.5, 1.0], "marginal_cost": [0.0, 4.0, 1.0]}
            ),
        )
        n.add("Load", "load", bus="bus0", p_set=50)
        return n

    @pytest.mark.parametrize(
        ("fixture_name", "formulation_name", "piecewise_options", "expected_convexity"),
        [
            (
                "convex_marginal_cost_network",
                "Generator-marginal_cost_piecewise",
                None,
                "convex",
            ),
            (
                "convex_capital_cost_network",
                "Generator-capital_cost_piecewise",
                [
                    {
                        "component": "Generator",
                        "attribute": "capital_cost",
                        "sign": ">=",
                        "method": "lp",
                    }
                ],
                "convex",
            ),
            (
                "concave_marginal_cost_network",
                "Generator-marginal_cost_piecewise",
                [
                    {
                        "component": "Generator",
                        "attribute": "marginal_cost",
                        "sign": "<=",
                        "method": "lp",
                    }
                ],
                "concave",
            ),
        ],
    )
    def test_piecewise_lp_formulation_method_and_convexity(
        self,
        request: pytest.FixtureRequest,
        fixture_name: str,
        formulation_name: str,
        piecewise_options: list[dict[str, Any]] | None,
        expected_convexity: str,
    ) -> None:
        n = request.getfixturevalue(fixture_name)

        model = n.optimize.create_model(
            include_objective_constant=False, piecewise_options=piecewise_options or []
        )
        formulation = model._piecewise_formulations[formulation_name]
        assert formulation.method == "lp"
        assert formulation.convexity == expected_convexity

    def test_piecewise_unsorted_rows_get_sorted(self) -> None:
        """Shuffled segment rows must produce the same dispatch as sorted rows."""
        sorted_costs = pd.DataFrame(
            {"p_pu": [0.0, 0.5, 1.0], "marginal_cost": [0.0, 20.0, 40.0]}
        )
        shuffled_costs = sorted_costs.iloc[[2, 0, 1]].reset_index(drop=True)

        results = []
        for costs in (sorted_costs, shuffled_costs):
            n = pypsa.Network()
            n.add("Bus", "bus0")
            n.add("Generator", "gen", bus="bus0", p_nom=100, marginal_cost=costs)
            n.add("Load", "load", bus="bus0", p_set=50)
            n.optimize()
            results.append((n.objective, n.c.generators.dynamic.p["gen"].iloc[0]))

        assert results[0] == pytest.approx(results[1], rel=1e-6)

    def test_piecewise_ragged_trailing_nan_across_components(self) -> None:
        """Two generators with different breakpoint counts share one segment frame."""
        nan = float("nan")
        segments = pd.DataFrame(
            [
                [0.0, 10.0, 0.0, 5.0],
                [0.5, 20.0, 1.0, 25.0],
                [1.0, 40.0, nan, nan],
            ],
            columns=pd.MultiIndex.from_tuples(
                [
                    ("gen0", "p_pu"),
                    ("gen0", "marginal_cost"),
                    ("gen1", "p_pu"),
                    ("gen1", "marginal_cost"),
                ],
                names=["name", "attribute"],
            ),
        )

        n = pypsa.Network()
        n.add("Bus", "bus0")
        n.add(
            "Generator",
            ["gen0", "gen1"],
            bus="bus0",
            p_nom=100,
            marginal_cost=segments,
        )
        n.add("Load", "load", bus="bus0", p_set=80)
        n.optimize()

        assert n.c.generators.dynamic.p["gen0"].iloc[0] + n.c.generators.dynamic.p[
            "gen1"
        ].iloc[0] == (pytest.approx(80.0, rel=1e-3))


class TestPiecewiseCostsResults:
    def test_piecewise_marginal_cost(self) -> None:
        """gen1 runs at 50 MW (where its marginal cost then becomes more expensive than gen0); gen0 covers 30 MW."""
        n = pypsa.Network()
        n.add("Bus", "bus0")
        n.add("Generator", "gen0", bus="bus0", p_nom=100, marginal_cost=50)
        n.add(
            "Generator",
            "gen1",
            bus="bus0",
            p_nom=100,
            marginal_cost={0.0: 0.0, 0.1: 60.0, 0.5: 35.0, 1.0: 100.0},
        )
        n.add("Load", "load", bus="bus0", p_set=80)
        n.optimize()
        assert n.c.generators.dynamic.p.squeeze().equals(
            pd.Series({"gen0": 30.0, "gen1": 50})
        )
        # expected: gen1 overall marginal cost is (0.1 * 60 + 0.4 * 35) / 0.5 = 40
        assert n.c.generators.dynamic.marginal_cost_piecewise_opt.squeeze().equals(
            pd.Series({"gen0": 0.0, "gen1": 40.0})
        )

    def test_piecewise_capital_cost(self) -> None:
        """Network with piecewise capital cost (diseconomies of scale = convex total cost).

        gen1 is cheaper than gen0 (1.8 EUR/MW) until 50MW capacity, where the marginal capital cost rate increases to 2.0 EUR/MW.
        """
        n = pypsa.Network()
        n.add("Bus", "bus0")
        n.add(
            "Generator",
            "gen0",
            bus="bus0",
            p_nom_extendable=True,
            p_nom_max=100,
            capital_cost=1.8,
        )
        n.add(
            "Generator",
            "gen1",
            bus="bus0",
            p_nom_extendable=True,
            p_nom_max=100,
            capital_cost=pd.DataFrame(
                {"p_nom": [0.0, 10, 50, 100.0], "capital_cost": [0.0, 1, 1.5, 2.0]}
            ),
        )
        n.add("Load", "load", bus="bus0", p_set=150)
        n.optimize()

        assert n.c.generators.static.p_nom_opt.equals(
            pd.Series({"gen0": 100.0, "gen1": 50})
        )
        # expected: gen1 overall capital cost is (0.1 * 1 + 0.4 * 1.5) / 0.5 = 1.4
        assert n.c.generators.static.capital_cost_piecewise_opt.equals(
            pd.Series({"gen0": 0.0, "gen1": 1.4})
        )

    def test_storage_unit_piecewise_marginal_cost(self) -> None:
        """StorageUnit piecewise marginal cost applies to the dispatch variable."""
        n = pypsa.Network()
        n.set_snapshots(range(2))
        n.add("Bus", "bus0")
        n.add("Generator", "gen0", bus="bus0", p_nom=100, marginal_cost=50)
        n.add(
            "StorageUnit",
            "su0",
            bus="bus0",
            p_nom=100,
            max_hours=1,
            state_of_charge_initial=75,
            marginal_cost={0.0: 0.0, 0.5: 3.0, 1.0: 10.0},
        )
        n.add("Load", "load", bus="bus0", p_set=50)
        n.optimize()

        mc = n.c.storage_units.dynamic.marginal_cost_piecewise_opt["su0"]
        p = n.c.storage_units.dynamic.p["su0"]
        assert n.objective == pytest.approx((mc * p).sum() + (25 * 50), rel=1e-6)

    def test_store_piecewise_marginal_cost_applies_to_dispatch(self) -> None:
        """Store piecewise marginal cost prices dispatch ``p``, not the storage level."""
        n = pypsa.Network()
        n.set_snapshots(range(2))
        n.add("Bus", "bus0")
        n.add("Generator", "gen0", bus="bus0", p_nom=100, marginal_cost=50)
        n.add(
            "Store",
            "store0",
            bus="bus0",
            e_nom=100,
            e_initial=75,
            marginal_cost={0.0: 0.0, 0.5: 3.0, 1.0: 10.0},
        )
        n.add("Load", "load", bus="bus0", p_set=50)
        n.optimize()
        mc = n.c.stores.dynamic.marginal_cost_piecewise_opt["store0"]
        p = n.c.stores.dynamic.p["store0"]
        assert n.objective == pytest.approx((mc * p).sum() + (25 * 50), rel=1e-6)

    def test_multi_invest_piecewise_capital_cost(self) -> None:
        """A constant-slope piecewise capital cost matches its linear equivalent."""

        def build(piecewise: bool) -> pypsa.Network:
            n = pypsa.Network(snapshots=range(2))
            n.investment_periods = [2020, 2030]
            n.add("Bus", "bus0")
            capital_cost: Any = {0.0: 2.0, 100.0: 2.0} if piecewise else 2.0
            n.add(
                "Generator",
                "gen0",
                bus="bus0",
                p_nom_extendable=True,
                p_nom_max=100,
                build_year=2020,
                lifetime=30,
                capital_cost=capital_cost,
                marginal_cost=1,
            )
            n.add("Load", "load", bus="bus0", p_set=50)
            n.optimize(multi_investment_periods=True)
            return n

        n_pw = build(piecewise=True)
        n_lin = build(piecewise=False)
        assert n_pw.objective == pytest.approx(n_lin.objective)
        assert n_pw.c.generators.static.p_nom_opt.item() == pytest.approx(
            n_lin.c.generators.static.p_nom_opt.item()
        )

    @pytest.mark.parametrize(
        ("attr", "value", "committable"),
        [
            ("marginal_cost", 10.0, False),
            ("marginal_cost", 10.0, True),
            ("efficiency", 0.5, False),
        ],
    )
    def test_multi_invest_piecewise_per_snapshot(
        self, attr: str, value: float, committable: bool
    ) -> None:
        """A constant-slope per-snapshot curve matches its linear equivalent (#2116)."""

        def build(piecewise: bool) -> pypsa.Network:
            n = pypsa.Network()
            n.set_snapshots(pd.MultiIndex.from_product([[2030, 2040], [0, 1]]))
            n.investment_periods = [2030, 2040]
            n.add("Bus", "bus0")
            n.add("Carrier", "gas", co2_emissions=1.0)
            n.add("Generator", "backup", bus="bus0", p_nom=200, marginal_cost=100)
            curve: Any = {0.0: 0.0, 1.0: value} if piecewise else value
            n.add(
                "Generator",
                "gen0",
                bus="bus0",
                carrier="gas",
                p_nom=100,
                p_min_pu=0.2 if committable else 0.0,
                committable=committable,
                **{"marginal_cost": 1.0, attr: curve},
            )
            n.add(
                "GlobalConstraint",
                "co2_limit",
                sense="<=",
                carrier_attribute="co2_emissions",
                constant=200,
            )
            n.add("Load", "load", bus="bus0", p_set=[50, 60, 70, 80])
            n.optimize(multi_investment_periods=True)
            return n

        n_pw = build(piecewise=True)
        n_lin = build(piecewise=False)
        assert n_pw.objective == pytest.approx(n_lin.objective)


# TODO: update to a non-zero starting x point on the piecewise curve once we handle non-zero intercepts on cumulative curves
class TestPiecewiseCostsStatus:
    @pytest.fixture
    def base_network(self):
        n = pypsa.Network()
        n.add("Bus", "bus0")
        n.add("Load", "load", bus="bus0", p_set=80)
        return n

    def test_piecewise_marginal_cost_considers_status(self, base_network):
        """Piecewise marginal cost considers the binary unit commitment status of the component."""
        n = base_network
        n.add("Generator", "gen0", bus="bus0", p_nom=100, marginal_cost=50)
        n.add(
            "Generator",
            "gen-committable",
            bus="bus0",
            p_nom=100,
            # effectively setting a p_min_pu of 0.1 which shouldn't be binding because the generator is committable and can be turned off
            marginal_cost={0.0: 60, 0.5: 75, 1.0: 100.0},
            committable=True,
        )
        n.optimize()
        assert (n.c.generators.dynamic.p["gen-committable"] == 0).all()

    def test_piecewise_marginal_cost_considers_status_two_piecewise_costs(
        self, base_network
    ):
        """Piecewise marginal cost considers the binary unit commitment status of the component when there is a mix of committable and non-committable piecewise generators."""
        n = base_network
        n.add("Generator", "gen0", bus="bus0", p_nom=100, marginal_cost=50)
        n.add(
            "Generator",
            "gen1",
            bus="bus0",
            p_nom=100,
            marginal_cost={0.0: 60.0, 0.1: 60.0, 0.5: 35.0, 1.0: 100.0},
        )
        n.add(
            "Generator",
            "gen-committable",
            bus="bus0",
            p_nom=100,
            marginal_cost={0.0: 60, 0.5: 75, 1.0: 100.0},
            committable=True,
        )
        n.optimize()
        assert (n.c.generators.dynamic.p["gen-committable"] == 0).all()

    def test_piecewise_marginal_cost_considers_status_two_committable_generators(
        self, base_network
    ):
        """Piecewise marginal cost considers the binary unit commitment status of the component when there is a mix of committable and non-committable piecewise generators."""
        n = base_network
        n.add(
            "Generator",
            "gen0",
            bus="bus0",
            p_nom=100,
            marginal_cost=50,
            committable=True,
        )
        n.add(
            "Generator",
            "gen-committable",
            bus="bus0",
            p_nom=100,
            marginal_cost={0.0: 60, 0.5: 75, 1.0: 100.0},
            committable=True,
        )
        n.optimize()
        assert (n.c.generators.dynamic.p["gen-committable"] == 0).all()


class TestPiecewiseCostsErrors:
    def test_piecewise_capital_cost_with_overnight_cost_raises(self) -> None:
        """Defining overnight_cost next to a piecewise capital_cost curve is ambiguous."""
        n = pypsa.Network(snapshots=range(2))
        n.add("Bus", "bus0")
        n.add(
            "Generator",
            "gen0",
            bus="bus0",
            p_nom_extendable=True,
            p_nom_max=100,
            capital_cost={0.0: 2.0, 100.0: 2.0},
            overnight_cost=1000,
            lifetime=20,
        )
        n.add("Load", "load", bus="bus0", p_set=50)
        with pytest.raises(ValueError, match="overnight_cost"):
            n.optimize.create_model(include_objective_constant=False)


class TestSignedRunningCosts:
    @pytest.fixture
    def link_network(self) -> pypsa.Network:
        n = pypsa.Network(snapshots=range(3))
        n.add("Bus", ["b0", "b1"])
        n.add("Generator", "cheap", bus="b0", p_nom=100, marginal_cost=0)
        n.add("Generator", "local", bus="b1", p_nom=100, marginal_cost=5)
        n.add("Load", "load", bus="b1", p_set=10)
        return n

    @pytest.mark.parametrize("committable", [False, True])
    @pytest.mark.parametrize("start", [-1, 0])
    def test_forward_dispatch(self, link_network, committable, start):
        n = link_network
        curve = {-1: 0, 0: 1, 1: 4} if start < 0 else {0: 0, 1: 4}
        n.add(
            "Link",
            "link",
            bus0="b0",
            bus1="b1",
            p_nom=60,
            p_min_pu=-1,
            committable=committable,
            marginal_cost=curve,
        )

        assert n.optimize() == ("ok", "optimal")
        assert n.objective == pytest.approx(120)
        assert n.links_t.p0["link"].tolist() == pytest.approx([10] * 3)
        assert n.generators_t.p["local"].tolist() == pytest.approx([0] * 3)
        if committable:
            assert n.links_t.status["link"].tolist() == pytest.approx([1] * 3)
        assert n.statistics.opex().sum() == pytest.approx(120)

    @pytest.mark.parametrize("committable", [False, True])
    def test_idle_after_dispatch(self, link_network, committable):
        n = link_network
        n.add(
            "Link",
            "link",
            bus0="b0",
            bus1="b1",
            p_nom=60,
            p_min_pu=-1,
            committable=committable,
            stand_by_cost=2 if committable else 0,
            marginal_cost={-1: 0, 0: 1, 1: 4},
        )

        def force_on(n, snapshots):
            if committable:
                n.model.add_constraints(n.model["Link-status"] == 1)

        assert n.optimize(extra_functionality=force_on) == ("ok", "optimal")
        assert (n.links_t.marginal_cost_piecewise_opt["link"] > 0).all()

        n.loads_t.p_set["load"] = 0
        assert n.optimize(extra_functionality=force_on) == ("ok", "optimal")
        assert n.links_t.p0["link"].tolist() == pytest.approx([0] * 3)
        assert n.model[
            "Link-marginal_cost_piecewise"
        ].solution.values.ravel() == pytest.approx([0] * 3)
        assert n.links_t.marginal_cost_piecewise_opt["link"].tolist() == pytest.approx(
            [0] * 3
        )
        if committable:
            assert n.links_t.status["link"].tolist() == pytest.approx([1] * 3)
        stand_by = 6 if committable else 0
        assert n.objective == pytest.approx(stand_by)
        assert n.statistics.opex().sum() == pytest.approx(stand_by)

    def test_mixed_ragged_signed_dispatch(self):
        n = pypsa.Network(snapshots=range(3))
        n.snapshot_weightings["objective"] = [2, 1, 3]
        curves = {
            "interior": ({-1: 0, -0.5: 1, 0.5: 3, 1: 4}, [-10, 0, 10], [-30, 0, 30]),
            "explicit": ({-1: 0, 0: 1, 1: 4}, [-10, 0, 10], [-10, 0, 40]),
            "positive": ({0: 0, 1: 2}, [10, 0, 10], [20, 0, 20]),
        }
        for name, (curve, dispatch, _) in curves.items():
            n.add("Bus", [f"{name}-a", f"{name}-b"])
            for end in ("a", "b"):
                n.add("Generator", f"{name}-{end}", bus=f"{name}-{end}", p_nom=100)
            n.add(
                "Load",
                f"{name}-a",
                bus=f"{name}-a",
                p_set=[max(-p, 0) for p in dispatch],
            )
            n.add(
                "Load",
                f"{name}-b",
                bus=f"{name}-b",
                p_set=[max(p, 0) for p in dispatch],
            )
            bounds = [p / 60 for p in dispatch]
            n.add(
                "Link",
                name,
                bus0=f"{name}-a",
                bus1=f"{name}-b",
                p_nom=60,
                p_min_pu=bounds,
                p_max_pu=bounds,
                marginal_cost=curve,
            )

        assert n.optimize() == ("ok", "optimal")
        rates = n.links_t.marginal_cost_piecewise_opt
        costs = n.model["Link-marginal_cost_piecewise"].solution
        opex = n.statistics.opex(components="Link", groupby=False)
        for name, (_, dispatch, expected) in curves.items():
            assert n.links_t.p0[name].tolist() == pytest.approx(dispatch)
            assert costs.sel(name=name).values == pytest.approx(expected)
            assert rates[name].iloc[1] == 0
        assert opex.to_dict() == pytest.approx(
            {"interior": 30, "explicit": 100, "positive": 100}
        )
        assert n.objective == pytest.approx(230)

    def test_store_matches_scalar_cost(self):
        def solve(cost):
            n = pypsa.Network(snapshots=range(2))
            n.add("Bus", "b")
            n.add("Generator", "g", bus="b", p_nom=200, marginal_cost=[1, 50])
            n.add("Load", "load", bus="b", p_set=[0, 80])
            n.add("Store", "store", bus="b", e_nom=100, max_hours=4, marginal_cost=cost)
            assert n.optimize() == ("ok", "optimal")
            return n

        scalar = solve(1)
        signed = solve({-1: 0, 0: 1, 1: 1})
        assert signed.stores_t.p["store"].tolist() == pytest.approx([-25, 25])
        assert signed.stores_t.p["store"].tolist() == pytest.approx(
            scalar.stores_t.p["store"]
        )
        assert signed.objective == pytest.approx(scalar.objective)
        assert signed.statistics.opex().sum() == pytest.approx(
            scalar.statistics.opex().sum()
        )
        assert signed.model[
            "Store-marginal_cost_piecewise"
        ].solution.values.ravel() == pytest.approx([-25, 25])

    def test_extendable_link_rejected(self, link_network):
        with pytest.raises(ValueError, match="not supported for extendable"):
            link_network.add(
                "Link",
                "link",
                bus0="b0",
                bus1="b1",
                p_nom_extendable=True,
                marginal_cost={-1: 0, 0: 1, 1: 4},
            )
