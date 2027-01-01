#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Check the combined mutation score."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "mutation_score.py"
ALL = ["a", "b", "c", "d", "e", "f"]


class MutationScoreTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        # 3 of the 5 mutants that compile are caught: 60 percent.
        self.part(0, {"a": "CaughtMutant", "c": "MissedMutant", "e": "CaughtMutant"})
        self.part(1, {"b": "Timeout", "d": "Unviable", "f": "CaughtMutant"})

    def part(
        self,
        number: int,
        results: dict[str, str],
        listed: list[str] = ALL,
        baseline: str = "Success",
    ) -> None:
        folder = self.root / f"part-{number}"
        (folder / "mutants.out").mkdir(parents=True, exist_ok=True)
        (folder / "versions.txt").write_text("rustc 1\n")
        (folder / "all-mutants.json").write_text(
            json.dumps([{"name": name} for name in listed])
        )
        outcomes: list[dict[str, object]] = [
            {"scenario": "Baseline", "summary": baseline}
        ]
        outcomes += [
            {"scenario": {"Mutant": {"name": name}}, "summary": summary}
            for name, summary in results.items()
        ]
        (folder / "mutants.out/outcomes.json").write_text(
            json.dumps({"outcomes": outcomes})
        )

    def run_script(self, minimum: int = 60) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(self.root), "--minimum", str(minimum)],
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_red(self, message: str) -> None:
        result = self.run_script(minimum=0)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(message, result.stderr)

    def test_score_counts_all_parts(self) -> None:
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            "Mutation score: 60.00% (caught=3, missed=1, timeout=1, unviable=1, total=6)\n",
        )

    def test_score_below_the_minimum_is_red(self) -> None:
        result = self.run_script(minimum=61)
        self.assertEqual(result.returncode, 1)
        self.assertIn("below the minimum of 61%", result.stderr)

    def test_missing_part_is_red(self) -> None:
        shutil.rmtree(self.root / "part-1")
        self.assert_red("3 of 6 mutants not tested, the first is b")

    def test_no_part_is_red(self) -> None:
        self.root = self.root / "empty"
        self.assert_red("Incomplete mutation run")
        self.root.mkdir()
        self.assert_red("no list of mutants")

    def test_stopped_part_is_red(self) -> None:
        self.part(1, {"b": "Timeout", "d": "Unviable"})
        self.assert_red("1 of 6 mutants not tested, the first is f")

    def test_part_without_results_is_red(self) -> None:
        (self.root / "part-1/mutants.out/outcomes.json").unlink()
        self.assert_red("part-1")

    def test_failed_tests_without_a_mutant_are_red(self) -> None:
        self.part(1, {}, baseline="Failure")
        self.assert_red("results of the tests without a mutant: ['Failure']")

    def test_two_results_without_a_mutant_are_red(self) -> None:
        path = self.root / "part-1/mutants.out/outcomes.json"
        text = path.read_text()
        for first in ("Failure", None, "Success"):
            data = json.loads(text)
            data["outcomes"].insert(0, {"scenario": "Baseline", "summary": first})
            path.write_text(json.dumps(data))
            self.assert_red(
                f"results of the tests without a mutant: [{first!r}, 'Success']"
            )

    def test_minimum_outside_0_to_100_is_refused(self) -> None:
        self.assertEqual(self.run_script(minimum=-1).returncode, 2)
        self.assertEqual(self.run_script(minimum=101).returncode, 2)

    def test_different_versions_are_red(self) -> None:
        (self.root / "part-1/versions.txt").write_text("rustc 2\n")
        self.assert_red("part-1: its tools have other versions")

    def test_different_lists_are_red(self) -> None:
        self.part(
            1, {"b": "Timeout", "d": "Unviable", "f": "CaughtMutant"}, listed=ALL[1:]
        )
        self.assert_red("part-1: its list of mutants differs")

    def test_mutant_in_two_parts_is_red(self) -> None:
        self.part(1, dict.fromkeys(["a", "b", "d", "f"], "CaughtMutant"))
        self.assert_red("part-1: tested before: a")

    def test_mutant_outside_the_list_is_red(self) -> None:
        self.part(1, dict.fromkeys(["b", "d", "f", "g"], "CaughtMutant"))
        self.assert_red("not in the list: g")

    def test_unknown_result_is_red(self) -> None:
        self.part(1, {"b": "Timeout", "d": "Failure", "f": "CaughtMutant"})
        self.assert_red("result Failure: d")

    def test_no_mutant_that_compiles_is_red(self) -> None:
        self.part(0, dict.fromkeys(["a", "c", "e"], "Unviable"))
        self.part(1, dict.fromkeys(["b", "d", "f"], "Unviable"))
        self.assert_red("no mutant compiles")


if __name__ == "__main__":
    unittest.main()
