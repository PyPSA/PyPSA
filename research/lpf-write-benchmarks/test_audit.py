# SPDX-License-Identifier: MIT
"""Offline checks. Run python -m unittest test_audit without installing PyPSA."""

# Keep the offline suite runnable with the standard library alone.
# ruff: noqa: PT009, PT027
from __future__ import annotations

import itertools
import json
import os
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import audit
import controls
import example_files
import review

if TYPE_CHECKING:
    from collections.abc import Callable

    Transform = Callable[[review.Record, list[review.Record]], object]

DATA = Path(os.environ.get("LPF_ARCHIVE", Path(__file__).resolve().parent / "data"))


class AuditTests(unittest.TestCase):
    """Check the recorded experiments and reject damaged copies."""

    def setUp(self) -> None:
        """Isolate each test from the archived measurements."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def copy(self, key: str) -> Path:
        """Copy one series into the temporary directory."""
        filename = key + ".jsonl"
        path = self.root / filename
        shutil.copyfile(DATA / filename, path)
        return path

    def change(self, key: str, transform: Transform) -> Path:
        """Mutate the header or records of a local copy."""
        path = self.copy(key)
        header, records = review.load(path)
        transform(header, records)
        with path.open("w") as out:
            for obj in [header, *records]:
                out.write(json.dumps(obj, separators=(",", ":")) + "\n")
        return path

    def matrix_bad(self, transform: Transform) -> None:
        """Require the matrix audit to detect an altered candidate."""
        self.copy("master-306-current-128-base")
        self.change("master-306-current-128-alt", transform)
        with self.assertRaises((AssertionError, ValueError)):
            audit.matrix(self.root, "alt", "306", "current")

    def timing_bad(self, transform: Transform) -> None:
        """Require the timing audit to detect an altered measurement."""
        key = "alone-306-periods-8"
        self.change(key, transform)
        with self.assertRaises((AssertionError, ValueError)):
            audit.benchmark(self.root, key)

    def test_matrix_and_timing_totals(self) -> None:
        """Check coverage of the paired results and the timing series."""
        stats = audit.matrix(DATA, "alt", "306", "current")
        self.assertEqual(stats["cells"], 626_964)
        self.assertEqual(stats["frames"], 1706)
        self.assertEqual(stats["missing_cells"], 184)
        self.assertEqual(stats["cases"], 217)
        times = audit.benchmark(DATA, "alone-306-periods-8")
        self.assertEqual(sum(x["pairs"] for x in times), 64)

    def test_reject_different_example(self) -> None:
        """Reject example networks with different file contents."""
        for name in example_files.EXPECTED:
            (self.root / f"{name}.nc").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs from the archived"):
            example_files.verify(self.root)

    def test_archived_test_groups(self) -> None:
        """Reconcile the recorded pytest groups, environments and pass counts."""
        source = Path(__file__).resolve().with_name("targeted-tests.json")
        report = json.loads(source.read_bytes())
        sets = {key: set(items) for key, items in report["tests"].items()}
        self.assertEqual(sets["order"] | sets["related"], sets["all"])
        self.assertLess(sets["new"], sets["all"])
        self.assertEqual(len(sets["all"]), 55)
        self.assertEqual(len(sets["order"]), 8)
        self.assertEqual(len(report["results"]), 13)
        signatures = set()
        for r in report["results"]:
            self.assertEqual(r["passed"], len(sets[r["group"]]))
            self.assertIn(r["stack"], audit.VERSIONS)
            self.assertIn(r["variant"], audit.TRACE_NAMES)
            signatures.add((r["variant"], r["stack"], r["group"], tuple(r["flags"])))
        self.assertEqual(len(signatures), 13)
        self.assertEqual(sum(r["passed"] for r in report["results"]), 517)

    def test_reject_wrong_digest(self) -> None:
        """Detect a single changed bus injection fingerprint."""

        def break_result(_: review.Record, records: list[review.Record]) -> None:
            records[0]["frames"]["Bus.p"]["digest"] = "a" * 64

        self.matrix_bad(break_result)

    def test_reject_unexplained_missing_values(self) -> None:
        """Reject unexpected gaps in bus injections."""
        self.matrix_bad(
            lambda _, rows: rows[0]["expected_missing"].update({"Bus.p": 1})
        )

    def test_reject_wrong_assignment_kind(self) -> None:
        """Require an array assignment for the array variant."""
        self.matrix_bad(lambda _, rows: rows[0]["assignments"][0].update(kind="frame"))

    def test_reject_missing_selection(self) -> None:
        """Detect a missing assignment trace."""
        self.matrix_bad(lambda _, rows: rows[0].update(assignments=[]))

    def test_reject_dropped_case(self) -> None:
        """Require a candidate result for every baseline case."""
        self.matrix_bad(lambda _, rows: rows.pop())

    def test_reject_permuted_cases(self) -> None:
        """Check that paired records appear in the same order."""
        self.matrix_bad(lambda _, rows: rows.reverse())

    def test_reject_source_mismatch(self) -> None:
        """Reject an unknown power flow source digest."""
        self.matrix_bad(
            lambda meta, _: meta["stack"].update(power_flow_sha256="0" * 64)
        )

    def test_reject_wrong_option(self) -> None:
        """Require the declared pandas option for this comparison."""
        self.matrix_bad(lambda meta, _: meta.update(future=True))

    def test_reject_changed_environment(self) -> None:
        """Detect a mismatched baseline pandas version."""
        self.timing_bad(
            lambda meta, _: meta["environments"]["base"].update(pandas="3.0.5")
        )

    def test_reject_unbalanced_order(self) -> None:
        """Require alternating worker order within a series."""
        self.timing_bad(lambda _, rows: rows[8].update(first="candidate"))

    def test_reject_missing_frame(self) -> None:
        """Detect a missing line flow result."""
        self.timing_bad(lambda _, rows: rows[0]["frames"].pop("Line.p1"))

    def test_reject_truncated_frame(self) -> None:
        """Check the load table dimensions against the network."""
        self.timing_bad(
            lambda _, rows: rows[0]["frames"]["Load.p"].update(shape=[1, 2])
        )

    def test_reject_missing_trial(self) -> None:
        """Reject a timing series with a missing pair."""
        self.timing_bad(lambda _, rows: rows.pop(8))

    def test_reject_timed_profile(self) -> None:
        """Keep instrumented profiles out of the timing sample."""
        self.timing_bad(lambda _, rows: rows[0].update(ns={"base": 10, "candidate": 2}))

    def test_reject_zero_or_fractional_duration(self) -> None:
        """Require positive integer nanoseconds and exclude booleans."""
        for duration in [0, 0.1, -8, True]:

            def set_duration(
                _: review.Record, rows: list[review.Record], value: float = duration
            ) -> None:
                rows[8]["ns"]["candidate"] = value

            with self.subTest(duration=duration):
                self.timing_bad(set_duration)

    def test_reject_changed_profile(self) -> None:
        """Check the recorded number of pandas column writes."""
        for key in audit.TRACE_NAMES.values():
            self.copy("diag-" + key)
        self.change("diag-alone", lambda _, rows: rows[1]["calls"].update({"Bus.p": 5}))
        with self.assertRaises(AssertionError):
            audit.profiles(self.root)

    def test_permutations_are_balanced(self) -> None:
        """Exercise every worker order equally for each network."""
        for case in controls.CASES:
            seen = Counter(
                tuple(order)
                for _, network, order in controls.schedule(controls.TRIALS)
                if network == case
            )
            expected = dict.fromkeys(
                itertools.permutations(controls.KEYS), controls.TRIALS // 6
            )
            self.assertEqual(seen, expected)
        for count in [0, 1, 11]:
            with self.assertRaises(ValueError):
                list(controls.schedule(count))

    def test_reject_control_out_of_order(self) -> None:
        """Detect an unexpected order within a control triplet."""
        key = "controls-306"
        self.change(key, lambda _, rows: rows[4]["order"].reverse())
        with self.assertRaises(AssertionError):
            audit.repeated(self.root)

    def test_reject_shortened_control(self) -> None:
        """Require every scheduled control triplet."""
        self.change("controls-306", lambda _, rows: rows.pop())
        with self.assertRaises(ValueError):
            audit.repeated(self.root)


if __name__ == "__main__":
    unittest.main()
