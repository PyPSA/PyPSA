# SPDX-License-Identifier: MIT
"""Offline checks. Run python -m unittest test_audit without installing PyPSA."""

from __future__ import annotations

import itertools
import json
import os
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import audit
import controls
import example_files
import review

DATA = Path(os.environ.get("LPF_ARCHIVE", Path(__file__).resolve().parent / "data"))


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def copy(self, key):
        filename = key + ".jsonl"
        path = self.root / filename
        shutil.copyfile(DATA / filename, path)
        return path

    def change(self, key, transform):
        path = self.copy(key)
        header, records = review.load(path)
        transform(header, records)
        with path.open("w") as out:
            for obj in [header, *records]:
                out.write(json.dumps(obj, separators=(",", ":")) + "\n")
        return path

    def matrix_bad(self, transform):
        self.copy("master-306-current-128-base")
        self.change("master-306-current-128-alt", transform)
        with self.assertRaises((AssertionError, ValueError)):
            audit.matrix(self.root, "alt", "306", "current")

    def timing_bad(self, transform):
        key = "alone-306-periods-8"
        self.change(key, transform)
        with self.assertRaises((AssertionError, ValueError)):
            audit.benchmark(self.root, key)

    def test_matrix_and_timing_totals(self):
        stats = audit.matrix(DATA, "alt", "306", "current")
        self.assertEqual(stats["cells"], 626_964)
        self.assertEqual(stats["frames"], 1706)
        self.assertEqual(stats["missing_cells"], 184)
        self.assertEqual(stats["cases"], 217)
        times = audit.benchmark(DATA, "alone-306-periods-8")
        self.assertEqual(sum(x["pairs"] for x in times), 64)

    def test_reject_different_example(self):
        for name in example_files.EXPECTED:
            (self.root / f"{name}.nc").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs from the archived"):
            example_files.verify(self.root)

    def test_archived_test_groups(self):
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

    def test_reject_wrong_digest(self):
        def break_result(_, records):
            records[0]["frames"]["Bus.p"]["digest"] = "a" * 64

        self.matrix_bad(break_result)

    def test_reject_unexplained_missing_values(self):
        self.matrix_bad(
            lambda _, rows: rows[0]["expected_missing"].update({"Bus.p": 1})
        )

    def test_reject_wrong_assignment_kind(self):
        self.matrix_bad(lambda _, rows: rows[0]["assignments"][0].update(kind="frame"))

    def test_reject_missing_selection(self):
        self.matrix_bad(lambda _, rows: rows[0].update(assignments=[]))

    def test_reject_dropped_case(self):
        self.matrix_bad(lambda _, rows: rows.pop())

    def test_reject_permuted_cases(self):
        self.matrix_bad(lambda _, rows: rows.reverse())

    def test_reject_source_mismatch(self):
        self.matrix_bad(
            lambda meta, _: meta["stack"].update(power_flow_sha256="0" * 64)
        )

    def test_reject_wrong_option(self):
        self.matrix_bad(lambda meta, _: meta.update(future=True))

    def test_reject_changed_environment(self):
        self.timing_bad(
            lambda meta, _: meta["environments"]["base"].update(pandas="3.0.5")
        )

    def test_reject_unbalanced_order(self):
        self.timing_bad(lambda _, rows: rows[8].update(first="candidate"))

    def test_reject_missing_frame(self):
        self.timing_bad(lambda _, rows: rows[0]["frames"].pop("Line.p1"))

    def test_reject_truncated_frame(self):
        self.timing_bad(
            lambda _, rows: rows[0]["frames"]["Load.p"].update(shape=[1, 2])
        )

    def test_reject_missing_trial(self):
        self.timing_bad(lambda _, rows: rows.pop(8))

    def test_reject_timed_profile(self):
        self.timing_bad(lambda _, rows: rows[0].update(ns={"base": 10, "candidate": 2}))

    def test_reject_zero_or_fractional_duration(self):
        for duration in [0, 0.1, -8, True]:
            with self.subTest(duration=duration):
                self.timing_bad(
                    lambda _, rows: rows[8]["ns"].update(candidate=duration)
                )

    def test_reject_changed_profile(self):
        for key in audit.TRACE_NAMES.values():
            self.copy("diag-" + key)
        self.change("diag-alone", lambda _, rows: rows[1]["calls"].update({"Bus.p": 5}))
        with self.assertRaises(AssertionError):
            audit.profiles(self.root)

    def test_permutations_are_balanced(self):
        for case in controls.CASES:
            seen = Counter(
                tuple(order)
                for _, network, order in controls.schedule(controls.TRIALS)
                if network == case
            )
            expected = {
                seq: controls.TRIALS // 6
                for seq in itertools.permutations(controls.KEYS)
            }
            self.assertEqual(seen, expected)
        for count in [0, 1, 11]:
            with self.assertRaises(ValueError):
                list(controls.schedule(count))

    def test_reject_control_out_of_order(self):
        key = "controls-306"
        self.change(key, lambda _, rows: rows[4]["order"].reverse())
        with self.assertRaises(AssertionError):
            audit.repeated(self.root)

    def test_reject_shortened_control(self):
        self.change("controls-306", lambda _, rows: rows.pop())
        with self.assertRaises(ValueError):
            audit.repeated(self.root)


if __name__ == "__main__":
    unittest.main()
