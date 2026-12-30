# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

import zlib

import networkx as nx
import numpy as np
import pytest

import pypsa
from pypsa.network.graph import (
    _bfs_cycle_basis,
    _edge_set_to_cycle,
    bfs_refined_cycle_basis,
)


def _cycle_metrics(cycles_df):
    """Return structural statistics used in algorithm comparisons."""
    cycle_lengths = cycles_df.ne(0).sum(axis=0)
    return {
        "cycles": cycles_df.shape[1],
        "total_size": int(cycle_lengths.sum()),
        "max_cycle_length": int(cycle_lengths.max()) if len(cycle_lengths) else 0,
    }


@pytest.mark.parametrize("method", ["paton", "bfs-refined"])
def test_scigrid_de_cycle_basis_methods(scigrid_de_network, method) -> None:
    """Both cycle-basis methods yield a complete SciGRID-DE cycle basis."""
    cycles_df = scigrid_de_network.cycle_matrix(cycle_basis_method=method)
    metrics = _cycle_metrics(cycles_df)

    expected_rank = (
        len(scigrid_de_network.c.lines.static)
        + len(scigrid_de_network.c.transformers.static)
        - len(scigrid_de_network.c.buses.static)
        + 1
    )
    assert metrics["cycles"] == expected_rank
    assert metrics["total_size"] >= 2 * expected_rank
    assert metrics["max_cycle_length"] >= 2
    assert np.linalg.matrix_rank(cycles_df.to_numpy()) == expected_rank


@pytest.mark.parametrize("method", ["bfs", "mcb"])
def test_cycle_basis_method_rejects_unknown(method) -> None:
    """An unknown cycle-basis method is rejected when the basis is built."""
    n = pypsa.Network()
    for i in range(3):
        n.add("Bus", f"bus{i}", v_nom=220)
    for i in range(3):
        n.add("Line", f"line{i}", bus0=f"bus{i}", bus1=f"bus{(i + 1) % 3}", x=0.1)
    with pytest.raises(ValueError, match="cycle_basis_method must be one of"):
        n.cycle_matrix(cycle_basis_method=method)


def _gf2_rank(masks) -> int:
    """Rank over GF(2) of edge-membership bitmasks."""
    pivots: dict[int, int] = {}
    rank = 0
    for mask in masks:
        while mask:
            bit = mask.bit_length() - 1
            if bit in pivots:
                mask ^= pivots[bit]
            else:
                pivots[bit] = mask
                rank += 1
                break
    return rank


def _assert_valid_basis(graph: nx.Graph, basis: list[list]) -> None:
    """Assert ``basis`` is a set of independent simple cycles spanning the cycle space."""
    edge_index = {frozenset(edge): i for i, edge in enumerate(graph.edges())}
    dimension = (
        graph.number_of_edges()
        - graph.number_of_nodes()
        + nx.number_connected_components(graph)
    )
    assert len(basis) == dimension
    masks = []
    for cycle in basis:
        assert len(set(cycle)) == len(cycle)  # simple cycle: distinct nodes
        mask = 0
        for i in range(len(cycle)):
            edge = frozenset((cycle[i], cycle[(i + 1) % len(cycle)]))
            assert edge in edge_index  # edge exists in the graph
            mask |= 1 << edge_index[edge]
        assert bin(mask).count("1") == len(cycle)  # no repeated edges
        masks.append(mask)
    assert _gf2_rank(masks) == dimension  # independent and spanning


_CYCLE_TEST_GRAPHS = {
    "triangle": nx.cycle_graph(3),
    "grid": nx.grid_2d_graph(4, 4),
    "complete": nx.complete_graph(6),
    "petersen": nx.petersen_graph(),
    "disconnected": nx.disjoint_union(nx.cycle_graph(4), nx.complete_graph(4)),
    # a component smaller than half the graph makes networkx subgraph views
    # iterate their nodes in set order
    "unbalanced": nx.disjoint_union(nx.grid_2d_graph(4, 4), nx.complete_graph(4)),
    # refinement visits candidate cycles in a hash-dependent order unless sorted
    "small_world": nx.connected_watts_strogatz_graph(40, 4, 0.3, seed=26),
}


@pytest.mark.parametrize(
    "graph", _CYCLE_TEST_GRAPHS.values(), ids=_CYCLE_TEST_GRAPHS.keys()
)
@pytest.mark.parametrize("basis_fn", [_bfs_cycle_basis, bfs_refined_cycle_basis])
def test_cycle_basis_functions_valid(graph, basis_fn) -> None:
    """Cycle-basis functions return independent simple cycles spanning the cycle space."""
    _assert_valid_basis(graph, basis_fn(graph))


class _SaltedNode:
    """Graph node whose hash, and thus its set iteration order, depends on `salt`.

    The hash avoids `hash(str)`, so the test does not depend on `PYTHONHASHSEED`.
    """

    def __init__(self, name: str, salt: int) -> None:
        self.name, self.salt = name, salt

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _SaltedNode) and self.name == other.name

    def __hash__(self) -> int:
        return zlib.crc32(f"{self.name}/{self.salt}".encode())


@pytest.mark.parametrize(
    "graph", _CYCLE_TEST_GRAPHS.values(), ids=_CYCLE_TEST_GRAPHS.keys()
)
@pytest.mark.parametrize("basis_fn", [_bfs_cycle_basis, bfs_refined_cycle_basis])
def test_cycle_basis_independent_of_hash_order(graph, basis_fn) -> None:
    """The basis, including each cycle's start and direction, follows the node order only.

    Bus names are strings, whose hashes change with `PYTHONHASHSEED`, and a basis
    that followed set order would flip KVL constraint signs between runs.
    """
    bases = set()
    for salt in range(10):
        salted = nx.relabel_nodes(
            graph, {node: _SaltedNode(str(node), salt) for node in graph}
        )
        bases.add(repr([[node.name for node in cycle] for cycle in basis_fn(salted)]))
    assert len(bases) == 1


def test_bfs_refinement_shortens_basis() -> None:
    """Refinement keeps each basis no longer, is deterministic, and shortens some."""
    improved = False
    for graph in _CYCLE_TEST_GRAPHS.values():
        coarse = sum(map(len, _bfs_cycle_basis(graph)))
        refined = bfs_refined_cycle_basis(graph)
        assert sum(map(len, refined)) <= coarse
        assert bfs_refined_cycle_basis(graph) == refined  # deterministic
        improved |= sum(map(len, refined)) < coarse
    assert improved  # refinement is not a no-op


@pytest.mark.parametrize(
    ("edges", "is_cycle"),
    [
        ([(0, 1), (1, 2), (2, 0)], True),  # triangle
        ([(0, 1), (1, 2), (2, 3), (3, 0)], True),  # square
        ([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)], False),  # two cycles
        ([(0, 1), (1, 2)], False),  # open path
    ],
)
def test_edge_set_to_cycle(edges, is_cycle) -> None:
    """A single simple cycle is recovered; disjoint or open edge sets are rejected."""
    nodes = sorted({node for edge in edges for node in edge})
    rank = {node: node for node in nodes}
    result = _edge_set_to_cycle({frozenset(edge) for edge in edges}, rank)
    assert (result is not None) == is_cycle
    if result is not None:
        assert result == nodes  # starts at the lowest rank, towards the lower neighbour


def test_simple_cycle() -> None:
    """Test the cycles function in a simple network with a known cycle."""
    # Create a test network with a cycle
    n = pypsa.Network()

    # Add buses
    for i in range(3):
        n.add("Bus", f"bus{i}", v_nom=220)

    # Add a cycle of lines
    n.add("Line", "line0-1", bus0="bus0", bus1="bus1", x=0.1, s_nom=100)
    n.add("Line", "line1-2", bus0="bus1", bus1="bus2", x=0.1, s_nom=100)
    n.add("Line", "line2-0", bus0="bus2", bus1="bus0", x=0.1, s_nom=100)

    # Get the cycles
    cycles_df = n.cycle_matrix()

    # A simple network with one cycle should have one column in the cycles matrix
    assert cycles_df.shape[1] == 1, f"Expected 1 cycle, got {cycles_df.shape[1]}"

    # The values in the cycles matrix should be either 1, -1, or 0
    assert set(np.unique(cycles_df.values)).issubset({0, 1, -1}), (
        "Unexpected values in cycles matrix"
    )

    # All rows should have a non-zero value, as all lines are part of the cycle
    assert (cycles_df.abs().sum(axis=1) > 0).all(), (
        "Some lines are not part of any cycle"
    )

    # For each cycle, we need to account for the carrier when checking the sum
    column_sums = cycles_df.sum()
    # Check that the values are consistent
    assert isinstance(column_sums.iloc[0], int | float), "Column sum should be numeric"


def test_multiple_cycles() -> None:
    """Test the cycles function in a network with multiple cycles."""
    n = pypsa.Network()

    # Create a network with two cycles sharing an edge
    # 0 -- 1 -- 2
    # |    |    |
    # 3 -- 4 -- 5

    # Add buses
    for i in range(6):
        n.add("Bus", f"bus{i}", v_nom=220)

    # Add lines to form two cycles
    # First cycle: 0-1-4-3-0
    n.add("Line", "line0-1", bus0="bus0", bus1="bus1", x=0.1, s_nom=100)
    n.add("Line", "line1-4", bus0="bus1", bus1="bus4", x=0.1, s_nom=100)
    n.add("Line", "line4-3", bus0="bus4", bus1="bus3", x=0.1, s_nom=100)
    n.add("Line", "line3-0", bus0="bus3", bus1="bus0", x=0.1, s_nom=100)

    # Second cycle: 1-2-5-4-1
    n.add("Line", "line1-2", bus0="bus1", bus1="bus2", x=0.1, s_nom=100)
    n.add("Line", "line2-5", bus0="bus2", bus1="bus5", x=0.1, s_nom=100)
    n.add("Line", "line5-4", bus0="bus5", bus1="bus4", x=0.1, s_nom=100)
    # line1-4 already added

    # Get the cycles
    cycles_df = n.cycle_matrix()

    # Network should have 2 independent cycles
    assert cycles_df.shape[1] == 2, f"Expected 2 cycles, got {cycles_df.shape[1]}"

    # Each edge should appear in at least one cycle
    assert (cycles_df.abs().sum(axis=1) > 0).all(), (
        "Some lines are not part of any cycle"
    )

    # The shared edge (1-4) should appear in both cycles
    line1_4_idx = ("Line", "line1-4")
    if line1_4_idx in cycles_df.index:
        assert (cycles_df.loc[line1_4_idx].abs() > 0).all(), (
            "Shared line should be part of both cycles"
        )

    # For each cycle, check the numeric value without requiring it to be zero
    for col in cycles_df.columns:
        cycle_sum = cycles_df[col].sum()
        assert isinstance(cycle_sum, int | float), f"Column {col} sum should be numeric"


def test_no_cycles() -> None:
    """Test the cycles function in a network with no cycles (tree structure)."""
    n = pypsa.Network()

    # Add buses in a tree structure
    for i in range(4):
        n.add("Bus", f"bus{i}", v_nom=220)

    # Add lines in a tree (no cycles)
    n.add("Line", "line0-1", bus0="bus0", bus1="bus1", x=0.1, s_nom=100)
    n.add("Line", "line0-2", bus0="bus0", bus1="bus2", x=0.1, s_nom=100)
    n.add("Line", "line0-3", bus0="bus0", bus1="bus3", x=0.1, s_nom=100)

    # Get the cycles
    cycles_df = n.cycle_matrix()

    # Should be an empty DataFrame with no cycles
    assert cycles_df.empty or cycles_df.shape[1] == 0, (
        "Network with tree structure should have no cycles"
    )


def test_multiple_subnetworks() -> None:
    """Test the cycles function in a network with multiple subnetworks."""
    n = pypsa.Network()

    # First subnetwork with a cycle
    for i in range(3):
        n.add("Bus", f"sub1_bus{i}", v_nom=220)

    n.add("Line", "sub1_line0-1", bus0="sub1_bus0", bus1="sub1_bus1", x=0.1, s_nom=100)
    n.add("Line", "sub1_line1-2", bus0="sub1_bus1", bus1="sub1_bus2", x=0.1, s_nom=100)
    n.add("Line", "sub1_line2-0", bus0="sub1_bus2", bus1="sub1_bus0", x=0.1, s_nom=100)

    # Second subnetwork with a cycle
    for i in range(3):
        n.add("Bus", f"sub2_bus{i}", v_nom=220)

    n.add("Line", "sub2_line0-1", bus0="sub2_bus0", bus1="sub2_bus1", x=0.1, s_nom=100)
    n.add("Line", "sub2_line1-2", bus0="sub2_bus1", bus1="sub2_bus2", x=0.1, s_nom=100)
    n.add("Line", "sub2_line2-0", bus0="sub2_bus2", bus1="sub2_bus0", x=0.1, s_nom=100)

    # Get the cycles
    cycles_df = n.cycle_matrix()

    # Should have 2 cycles (one from each subnetwork)
    assert cycles_df.shape[1] == 2, f"Expected 2 cycles, got {cycles_df.shape[1]}"

    # Each subnetwork's lines should participate in exactly one cycle
    sub1_lines = [("Line", f"sub1_line{i}-{(i + 1) % 3}") for i in range(3)]
    sub2_lines = [("Line", f"sub2_line{i}-{(i + 1) % 3}") for i in range(3)]

    # Check that each line in subnetwork 1 participates in one cycle
    for line in sub1_lines:
        if line in cycles_df.index:
            non_zero_count = (cycles_df.loc[line].abs() > 0).sum()
            assert non_zero_count == 1, (
                f"Line {line} should participate in exactly 1 cycle"
            )

    # Check that each line in subnetwork 2 participates in one cycle
    for line in sub2_lines:
        if line in cycles_df.index:
            non_zero_count = (cycles_df.loc[line].abs() > 0).sum()
            assert non_zero_count == 1, (
                f"Line {line} should participate in exactly 1 cycle"
            )


def test_mixed_branch_types() -> None:
    """Test the cycles function with different branch component types."""
    n = pypsa.Network()

    # Add buses
    for i in range(3):
        n.add("Bus", f"bus{i}", v_nom=220)

    # Add a cycle with a mix of lines and transformers
    n.add("Line", "line0-1", bus0="bus0", bus1="bus1", x=0.1, s_nom=100)
    n.add("Transformer", "transformer1-2", bus0="bus1", bus1="bus2", x=0.1, s_nom=100)
    n.add("Line", "line2-0", bus0="bus2", bus1="bus0", x=0.1, s_nom=100)

    # Get the cycles
    cycles_df = n.cycle_matrix()

    # Should have 1 cycle
    assert cycles_df.shape[1] == 1, f"Expected 1 cycle, got {cycles_df.shape[1]}"

    # Both lines and transformer should participate in the cycle
    components_in_cycles = {
        idx[0] for idx in cycles_df.index if (cycles_df.loc[idx].abs() > 0).any()
    }
    assert "Line" in components_in_cycles, "Lines should be part of cycle"
    assert "Transformer" in components_in_cycles, "Transformer should be part of cycle"


def test_investment_periods() -> None:
    """Test the cycles function with investment periods."""
    n = pypsa.Network()

    # Set investment periods
    n.set_investment_periods([2020, 2030, 2040])

    # Add buses
    for i in range(4):
        n.add("Bus", f"bus{i}", v_nom=220)

    # Add a cycle with lines built in different periods
    n.add(
        "Line",
        "line0-1",
        bus0="bus0",
        bus1="bus1",
        x=0.1,
        s_nom=100,
        build_year=2020,
        lifetime=40,
    )  # Available in all periods

    n.add(
        "Line",
        "line1-2",
        bus0="bus1",
        bus1="bus2",
        x=0.1,
        s_nom=100,
        build_year=2020,
        lifetime=40,
    )  # Available in all periods

    n.add(
        "Line",
        "line2-3",
        bus0="bus2",
        bus1="bus3",
        x=0.1,
        s_nom=100,
        build_year=2030,
        lifetime=20,
    )  # Available in 2030 and 2040

    n.add(
        "Line",
        "line3-0",
        bus0="bus3",
        bus1="bus0",
        x=0.1,
        s_nom=100,
        build_year=2040,
        lifetime=10,
    )  # Available only in 2040

    # Test for 2020: should have no complete cycles
    cycles_2020 = n.cycle_matrix(investment_period=2020)
    assert cycles_2020.empty or cycles_2020.shape[1] == 0, (
        "Should have no cycles in 2020"
    )

    # Test for 2030: should have no complete cycles
    cycles_2030 = n.cycle_matrix(investment_period=2030)
    assert cycles_2030.empty or cycles_2030.shape[1] == 0, (
        "Should have no cycles in 2030"
    )

    # Test for 2040: should have one complete cycle
    cycles_2040 = n.cycle_matrix(investment_period=2040)
    assert cycles_2040.shape[1] == 1, (
        f"Expected 1 cycle in 2040, got {cycles_2040.shape[1]}"
    )

    # Test without investment period: should include all branches
    cycles_all = n.cycle_matrix()
    assert cycles_all.shape[1] == 1, (
        f"Expected 1 cycle with all branches, got {cycles_all.shape[1]}"
    )


def test_inactive_branch_excluded_from_cycles(ac_dc_network) -> None:
    """An inactive line spans no cycle, so its cycle is dropped."""
    n = ac_dc_network
    cycles = n.cycle_matrix().loc["Line"]

    assert (cycles.loc["5"] != 0).any()
    assert cycles.shape[1] == 2

    n.c.lines.static.loc["5", "active"] = False
    cycles = n.cycle_matrix().loc["Line"]

    assert (cycles.loc["5"] == 0).all()
    assert cycles.shape[1] == 1  # only the cycle of lines 2, 3, 4 remains


def test_weighted_cycles() -> None:
    """Test the apply_weights parameter in the cycles function."""
    # Create a test network with a cycle
    n = pypsa.Network()

    # Add buses
    for i in range(3):
        n.add("Bus", f"bus{i}", v_nom=220, carrier="AC")

    # Add a cycle of lines with different reactance values
    n.add("Line", "line0-1", bus0="bus0", bus1="bus1", x=0.1, r=0.01, s_nom=100)
    n.add("Line", "line1-2", bus0="bus1", bus1="bus2", x=0.2, r=0.02, s_nom=100)
    n.add("Line", "line2-0", bus0="bus2", bus1="bus0", x=0.3, r=0.03, s_nom=100)

    # Calculate the network topology and dependent values
    n.determine_network_topology()
    n.calculate_dependent_values()

    # Get the unweighted cycles
    cycles_unweighted = n.cycle_matrix(apply_weights=False)

    # Get the weighted cycles
    cycles_weighted = n.cycle_matrix(apply_weights=True)

    # Both should have the same structure
    assert cycles_unweighted.shape == cycles_weighted.shape
    assert (np.sign(cycles_unweighted) == np.sign(cycles_weighted)).all().all()

    # But the weighted version should have weights applied
    for line in ["line0-1", "line1-2", "line2-0"]:
        line_idx = ("Line", line)
        if not (cycles_weighted.loc[line_idx] == 0).all():
            # For AC networks, weight should be the per-unit effective reactance
            x_value = n.c.lines.static.at[line, "x_pu_eff"]
            # Find the column where this line has a non-zero value
            col = cycles_weighted.columns[(cycles_weighted.loc[line_idx] != 0).values][
                0
            ]

            # Unweighted value should be either 1 or -1
            unweighted_val = cycles_unweighted.loc[line_idx, col]

            # Weighted value should be x_value * unweighted_val
            weighted_val = cycles_weighted.loc[line_idx, col]
            assert np.isclose(weighted_val, x_value * unweighted_val)


def test_weighted_cycles_dc_network() -> None:
    """Test the apply_weights parameter with DC network."""
    n = pypsa.Network()

    # Add buses with DC carrier
    for i in range(3):
        n.add("Bus", f"bus{i}", v_nom=400, carrier="DC")

    # Add DC links with resistance values
    n.add("Line", "line0-1", bus0="bus0", bus1="bus1", x=0.0, r=0.01, s_nom=100)
    n.add("Line", "line1-2", bus0="bus1", bus1="bus2", x=0.0, r=0.02, s_nom=100)
    n.add("Line", "line2-0", bus0="bus2", bus1="bus0", x=0.0, r=0.03, s_nom=100)

    # Calculate the network topology
    n.determine_network_topology()
    n.calculate_dependent_values()

    # Get the unweighted and weighted cycles
    cycles_unweighted = n.cycle_matrix(apply_weights=False)
    cycles_weighted = n.cycle_matrix(apply_weights=True)

    # Both should have the same structure
    assert cycles_unweighted.shape == cycles_weighted.shape
    assert (np.sign(cycles_unweighted) == np.sign(cycles_weighted)).all().all()

    # For DC networks, weights should be resistance
    for line in ["line0-1", "line1-2", "line2-0"]:
        line_idx = ("Line", line)
        if not (cycles_weighted.loc[line_idx] == 0).all():
            # Find the column where this line has a non-zero value
            col = cycles_weighted.columns[(cycles_weighted.loc[line_idx] != 0).values][
                0
            ]

            # Unweighted value should be either 1 or -1
            unweighted_val = cycles_unweighted.loc[line_idx, col]

            # For DC, weighted value should be r_value * unweighted_val
            r_value = n.c.lines.static.at[line, "r_pu_eff"]
            weighted_val = cycles_weighted.loc[line_idx, col]
            assert np.isclose(weighted_val, r_value * unweighted_val)


@pytest.mark.parametrize(("carrier", "attr"), [("AC", "x"), ("DC", "r")])
def test_weighted_cycles_infinite_impedance_outside_cycle(
    carrier: str, attr: str
) -> None:
    n = pypsa.Network()
    n.add("Bus", ["a", "b", "c", "d"], carrier=carrier)
    n.add(
        "Line",
        ["ab", "bc", "ca", "cd"],
        bus0=["a", "b", "c", "c"],
        bus1=["b", "c", "a", "d"],
        s_nom=100,
    )
    n.c.lines.static[attr] = [0.1, 0.1, 0.1, np.inf]

    cycles = n.cycle_matrix(apply_weights=True)

    assert (cycles.loc[("Line", "cd")] == 0).all()
    assert (cycles.drop(("Line", "cd")) != 0).all().all()


@pytest.mark.parametrize(("carrier", "attr"), [("AC", "x"), ("DC", "r")])
def test_infinite_impedance_branch_excluded_from_cycles(
    carrier: str, attr: str
) -> None:
    other = "r" if attr == "x" else "x"
    n = pypsa.Network()
    n.add("Bus", ["a", "b", "c"], carrier=carrier)
    n.add(
        "Line",
        ["ab", "bc", "ca"],
        bus0=["a", "b", "c"],
        bus1=["b", "c", "a"],
        s_nom=100,
    )
    n.c.lines.static[attr] = [0.1, 0.1, np.inf]
    n.c.lines.static[other] = 0.01

    assert n.cycle_matrix(apply_weights=True).empty


def test_dc_sub_network_with_infinite_resistance_solves() -> None:
    n = pypsa.Network()
    n.add("Bus", ["a", "b", "c"], carrier="DC")
    n.add("Generator", "gen", bus="a", p_nom=100, marginal_cost=1)
    n.add("Load", "load", bus="c", p_set=60)
    n.add(
        "Line",
        ["ab", "bc", "ca"],
        bus0=["a", "b", "c"],
        bus1=["b", "c", "a"],
        r=[0.1, 0.1, np.inf],
        x=0.01,
        s_nom=100,
    )

    status, condition = n.optimize()

    assert (status, condition) == ("ok", "optimal")
    assert n.c.generators.dynamic.p.at["now", "gen"] == pytest.approx(60)


@pytest.mark.parametrize("extendable", [False, True])
def test_transformer_without_capacity_in_cycle_solves(extendable):
    """A transformer with `s_nom=0` has an infinite per-unit impedance."""
    n = pypsa.Network()
    n.add("Bus", ["a", "b"], v_nom=[110, 380])
    n.add("Generator", "gen", bus="a", p_nom=100, marginal_cost=1)
    n.add("Load", "load", bus="b", p_set=60)
    n.add("Transformer", "t0", bus0="a", bus1="b", x=0.1, s_nom=100)
    n.add(
        "Transformer",
        "t1",
        bus0="a",
        bus1="b",
        x=0.1,
        s_nom=0,
        s_nom_extendable=extendable,
        capital_cost=1,
    )

    assert n.optimize() == ("ok", "optimal")
    assert n.c.transformers.dynamic.p0.loc["now"].sum() == pytest.approx(60)
