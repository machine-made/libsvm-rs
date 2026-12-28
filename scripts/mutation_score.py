#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Combine the parts of a mutation test into one score.

Each folder in the input folder belongs to one part. It holds `all-mutants.json`,
the list of all mutants of the source, and `mutants.out/outcomes.json`, the results
of the part. The parts together must test each mutant of the list exactly once.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

RESULTS = {
    "CaughtMutant": "caught",
    "MissedMutant": "missed",
    "Timeout": "timeout",
    "Unviable": "unviable",
}


class IncompleteRunError(Exception):
    """The parts do not make one complete run."""


def read_part(folder: Path) -> tuple[list[str], dict[str, str]]:
    """Return the names of all mutants, and the result of each mutant of this part."""
    listed = [mutant["name"] for mutant in json.loads((folder / "all-mutants.json").read_text())]
    baseline = None
    results: dict[str, str] = {}
    for outcome in json.loads((folder / "mutants.out/outcomes.json").read_text())["outcomes"]:
        scenario, summary = outcome["scenario"], outcome["summary"]
        if scenario == "Baseline":
            if baseline is not None:
                raise IncompleteRunError("the tests without a mutant have two results")
            baseline = summary
            continue
        name = scenario["Mutant"]["name"]
        if name in results:
            raise IncompleteRunError(f"tested twice: {name}")
        if summary not in RESULTS:
            raise IncompleteRunError(f"result {summary}: {name}")
        results[name] = RESULTS[summary]
    if baseline != "Success":
        raise IncompleteRunError(f"the tests without a mutant ended with {baseline}")
    return listed, results


def combine(root: Path) -> Counter[str]:
    """Count the results of all parts, and check that no mutant is absent."""
    expected: list[str] | None = None
    results: dict[str, str] = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        try:
            listed, part = read_part(folder)
        except (OSError, ValueError, KeyError, TypeError, IncompleteRunError) as error:
            raise IncompleteRunError(f"{folder.name}: {error!r}") from error
        if expected is None:
            expected = listed
        if listed != expected:
            raise IncompleteRunError(f"{folder.name}: its list of mutants differs")
        if twice := results.keys() & part.keys():
            raise IncompleteRunError(f"{folder.name}: tested before: {min(twice)}")
        results |= part
    if not expected:
        raise IncompleteRunError("no list of mutants")
    if len(set(expected)) != len(expected):
        raise IncompleteRunError("two mutants have the same name")
    if unknown := results.keys() - set(expected):
        raise IncompleteRunError(f"not in the list: {min(unknown)}")
    if absent := [name for name in expected if name not in results]:
        raise IncompleteRunError(
            f"{len(absent)} of {len(expected)} mutants not tested, the first is {absent[0]}"
        )
    return Counter(results.values())


def main() -> int:
    """Print the score. Return 1 for an incomplete run or a score below the minimum."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder with one folder for each part")
    parser.add_argument(
        "--minimum",
        type=int,
        choices=range(101),
        metavar="PERCENT",
        required=True,
        help="lowest score, 0 to 100",
    )
    args = parser.parse_args()
    try:
        count = combine(args.folder)
    except (OSError, IncompleteRunError) as error:
        print(f"Incomplete mutation run: {error}", file=sys.stderr)
        return 1
    tested = count["caught"] + count["missed"] + count["timeout"]
    if tested == 0:
        print("Incomplete mutation run: no mutant compiles", file=sys.stderr)
        return 1
    print(
        f"Mutation score: {100 * count['caught'] / tested:.2f}% (caught={count['caught']}, "
        f"missed={count['missed']}, timeout={count['timeout']}, "
        f"unviable={count['unviable']}, total={count.total()})"
    )
    if 100 * count["caught"] < args.minimum * tested:
        print(f"The score is below the minimum of {args.minimum}%", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
