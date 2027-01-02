# SPDX-License-Identifier: MIT
"""Exercise the analytical solution and check that corrupted results are detected."""

# Keep the offline suite runnable with the standard library alone.
# ruff: noqa: PT009, PT027
from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path
from typing import TYPE_CHECKING

import family
import longer
import ramp_audit as audit
import ramp_report as report
import stitch
import vertices

if TYPE_CHECKING:
    from collections.abc import Callable

DATA = Path(os.environ.get("ROLLING_ARCHIVE", Path(__file__).resolve().parent / "data"))


class ExactTests(unittest.TestCase):
    """Compare the dispatch formulas with exact vertex solutions."""

    def test_active_set_requires_full_rank(self) -> None:
        """Skip singular bases and solve independent equations exactly."""
        self.assertIsNone(vertices.basis([([1, 2], 3), ([2, 4], 6)]))
        x = vertices.basis([([0, 3], 1), ([5, 0], 2)])
        self.assertEqual(x, (F(2, 5), F(1, 3)))

    def test_non_unique_minimum(self) -> None:
        """Reject a flat objective with multiple optimal vertices."""
        with self.assertRaises(ValueError):
            vertices.minimum(1, [([-1], 0), ([1], 1)], [0])

    def test_infeasible_minimum(self) -> None:
        """Return no vertex for incompatible bounds."""
        self.assertIsNone(vertices.minimum(1, [([-1], -1), ([1], 0)], [1]))

    def test_boundary_in_both_directions(self) -> None:
        """Check reachability at and just below each ramp limit."""
        for side in ["up", "down"]:
            at_limit = family.expected(side, F(1, 4), F(1, 2), "plan")
            below = family.expected(side, F(1, 4), F(499, 1000), "plan")
            self.assertEqual(len(at_limit[0]), 2)
            self.assertEqual(len(below[0]), 1)
            self.assertIsNone(below[1])
            vertices.check((side, F(1, 4), F(499, 1000)))

    def test_exclude_degenerate_region(self) -> None:
        """Reject parameters outside the analytical domain."""
        for a, d in [(0.3, 0.8), (-0.25, 0.5), (0.2, -0.1)]:
            with self.assertRaises(ValueError):
                family.expected("down", a, d, "plan")

    def test_mirror_change_is_involutive(self) -> None:
        """Recover the original schedule after two direction changes."""
        down, _ = family.expected("down", 0.25, 0.25, "full")
        up, _ = family.expected("up", 0.25, 0.25, "full")
        self.assertEqual(family.transform("up", down), up)
        self.assertEqual(family.transform("up", up), down)

    def test_weighted_schedule_matches_load(self) -> None:
        """Balance each snapshot in the longer schedules."""
        for case in longer.cases():
            expected, _ = longer.schedule(case)
            load, _, _, _ = longer.inputs(case)
            self.assertEqual([sum(row) for row in expected], load)


class FiniteGridTests(unittest.TestCase):
    """Exercise the joins between overlapping dispatch windows."""

    def test_all_optimal_choices(self) -> None:
        """Check the number and feasibility of all window transitions."""
        rows = stitch.check()
        self.assertEqual(sum(r["experiments"] for r in rows.values()), 70)
        self.assertEqual(sum(r["transitions"] for r in rows.values()), 711)
        for row in rows.values():
            self.assertEqual([row["empty"], row["outside"]], [0, 0])

    def test_ties_allow_alternative_schedule(self) -> None:
        """Count optimal continuations that change the starting plan."""
        row = stitch.trace(list(stitch.grids())[1])
        self.assertEqual(row["plans"], 5)
        self.assertEqual(row["ties"], 90)
        self.assertEqual(row["changed"], 522)

    def test_disconnected_control(self) -> None:
        """Detect unreachable tails when the boundary constraint is absent."""
        missing = stitch.trace(next(stitch.grids()), connect=False)
        self.assertGreater(missing["empty"], 0)
        self.assertGreater(missing["outside"], 0)

    def test_directional_incoming_limits(self) -> None:
        """Apply the directional limit at the incoming time step."""
        grid = list(stitch.grids())[-1]
        self.assertTrue(grid.edge(1, (1, 0, 1), (0, 2, 0)))
        self.assertFalse(grid.edge(1, (0, 2, 0), (0, 1, 1)))
        self.assertTrue(grid.edge(2, (0, 2, 0), (0, 1, 1)))


class EvidenceTests(unittest.TestCase):
    """Check the audit against valid and corrupted solver records."""

    example: audit.Record
    overlap: audit.Record

    @classmethod
    def setUpClass(cls) -> None:
        """Load one short and one overlapping dispatch example."""
        cls.example = audit.read(DATA, "family", "1")[0]
        cls.overlap = audit.read(DATA, "overlap", "1")[2]

    def reject(
        self, change: Callable[[audit.Record], object], overlap: bool = False
    ) -> None:
        """Require the audit to reject a corrupted copy of the chosen case."""
        row = copy.deepcopy(self.overlap if overlap else self.example)
        case = tuple(row["case"])
        change(row)
        with self.assertRaises((ValueError, AssertionError)):
            audit.check_case(row, case, "overlap" if overlap else "family")

    def test_unmodified_examples_pass(self) -> None:
        """Accept both original solver records."""
        audit.check_case(self.example, ("down", 0, 0.25), "family")
        audit.check_case(self.overlap, ("down", 2, 1, 3), "overlap")

    def test_reject_an_extra_pre_solve(self) -> None:
        """Require exactly one planning solve."""
        self.reject(lambda row: row["bridge"].update(pre_solves=2))

    def test_reject_failed_snapshot_as_solved(self) -> None:
        """Reject dispatch values for an infeasible window."""
        self.reject(lambda row: row["plan"]["p"].append([1, 0, 0]))

    def test_reject_unexplained_failure(self) -> None:
        """Match the failed window to the predicted ramp deficit."""
        self.reject(lambda row: row["plan"].update(failed_window=[0, 0]))

    def test_reject_missing_edge(self) -> None:
        """Require a constraint for every planned join."""
        self.reject(lambda row: row["edges"].pop(), True)

    def test_reject_committed_prefix_as_window_end(self) -> None:
        """Use the full window endpoint when checking an overlap."""
        self.reject(lambda row: row["edges"][0].update(last=0, next=1), True)

    def test_reject_wrong_side_of_ramp(self) -> None:
        """Check the direction of the ramp inequality."""
        self.reject(lambda row: row["edges"][0].update(upper=-0.25), True)

    def test_reject_skipped_overlap(self) -> None:
        """Detect a gap in the recorded sequence of windows."""
        self.reject(lambda row: row["bridge"]["windows"].pop(1), True)

    def test_reject_last_window_objective_as_cost(self) -> None:
        """Recompute cost across the committed schedule."""
        self.reject(lambda row: row["bridge"].update(cost=2.0), True)

    def test_reject_reordered_generators(self) -> None:
        """Detect a dispatch with swapped generator outputs."""
        self.reject(lambda row: row["bound"]["p"][0].reverse())

    def test_reject_non_finite_results(self) -> None:
        """Reject non-finite and boolean costs."""
        for num in [float("nan"), float("inf"), -float("inf"), True]:

            def set_cost(row: audit.Record, cost: float = num) -> None:
                row["bridge"]["cost"] = cost

            with self.subTest(value=num):
                self.reject(set_cost)

    def test_report_inputs(self) -> None:
        """Match the report dimensions to the archived dispatches."""
        rows = report.payload(DATA)
        self.assertEqual(len(rows["family"]), 32)
        self.assertEqual(len(rows["overlap"]), 38)
        for r in rows["overlap"]:
            self.assertEqual(len(r["weights"]), len(r["bridge"]["p"]))
            self.assertEqual(len(r["demand"]), r["case"][-1])
            self.assertGreater(r["rate"], 0)

    def test_second_environment_matches(self) -> None:
        """Require equal solver records in both environments."""
        for group in ("family", "overlap"):
            if (DATA / f"{group}-2.jsonl").is_file():
                self.assertEqual(
                    audit.read(DATA, group, "1"), audit.read(DATA, group, "2")
                )
            else:
                self.fail(f"Second environment missing for {group}")

    def test_embedded_json_cannot_end_script(self) -> None:
        """Escape closing tags embedded in a report value."""
        text = "</script><p>text"
        html = report.render({"test": text})
        self.assertNotIn(text, html)
        self.assertIn(r"\u003c/script>", html)

    def test_reject_wrong_revision(self) -> None:
        """Reject an archive from a different implementation."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "family-1.jsonl"
            src.write_text(json.dumps({**audit.metadata("1"), "target": "other"}))
            with self.assertRaises(ValueError):
                audit.read(Path(tmp), "family", "1")


if __name__ == "__main__":
    unittest.main()
