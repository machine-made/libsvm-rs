#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Compare the text of the Rust tools with the text of the C tools, byte for byte.

The parity suite reads models in memory, so it cannot see an error of the text
writers. This script runs svm-scale, svm-train and svm-predict on random data,
with values of many magnitudes and values that end in zeros, and compares
both outputs, exit status, model files, scaling files and prediction files.

    make -C vendor/libsvm
    cargo build --release --locked --workspace
    python3 scripts/compare_tool_bytes.py --cases 200 --seed 1
"""

from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
C_DIR = ROOT / "vendor/libsvm"
# The tools run in a temporary directory, so a relative target directory must not stay relative.
RUST_DIR = (
    Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve() / "release"
)
# The step that writes each output file.
WRITER = {"params": "scale -s", "model": "train", "predictions": "predict"}


def feature_value(rng: random.Random, magnitude: int) -> str:
    """Return a value as text; many end in zeros or sit next to a power of ten."""
    kind = rng.randrange(4)
    if kind == 0:
        return str(rng.randint(1, 99) * 10 ** max(magnitude, 0))
    if kind == 1:
        return repr(10.0**magnitude * (1 - 10.0 ** -rng.randint(6, 15)))
    if kind == 2:
        return repr(rng.uniform(-1, 1) * 10.0**magnitude)
    return repr(round(rng.uniform(-9, 9), rng.randint(0, 8)))


def write_data(rng: random.Random, path: Path, svm_type: int, kernel: int) -> None:
    """Write 12 to 40 random sparse rows, with every class present."""
    # Large values stop the solver from converging with the linear and polynomial kernels.
    magnitude = rng.randint(-6, 0 if kernel < 2 else 9)
    width = rng.randint(1, 8)
    classes = rng.sample(range(-5, 100), rng.randint(1 if svm_type == 0 else 2, 4))
    lines = []
    for row in range(rng.randint(12, 40)):
        if svm_type >= 3:
            label = feature_value(rng, min(magnitude, 0))
        else:
            label = str(classes[row % len(classes)])
        features = [
            f"{index}:{feature_value(rng, magnitude)}"
            for index in range(1, width + 1)
            if rng.random() < 0.8
        ]
        lines.append(" ".join([label, *features]))
    path.write_text("\n".join(lines) + "\n")


def run(args: list[str], cwd: Path) -> tuple[int, bytes, bytes] | None:
    """Return the exit status and both outputs, or None when the tool ran past the time limit.

    The wording of a fatal error may differ, so its standard error counts as empty.
    """
    try:
        done = subprocess.run(
            args, cwd=cwd, capture_output=True, timeout=5, check=False
        )
    except subprocess.TimeoutExpired:
        return None
    return done.returncode, done.stdout, b"" if done.returncode else done.stderr


def without_known_differences(c_text: bytes) -> tuple[bytes, int]:
    """Rewrite the places where the Rust tools give a defined value on purpose.

    C divides by zero for the squared correlation of constant values. C also returns probability
    0 for a normal row whose decision value equals the highest density mark, and 0.999 above it.
    No other normal row gets 0: below the mark, C returns 0.001 or a multiple of 0.1. The second
    result is the number of these rows.
    """
    c_text = re.sub(
        rb"(?m)(correlation coefficient = )-?(?:nan|inf)\b", rb"\g<1>0", c_text
    )
    if c_text.startswith(b"label normal outlier\n"):
        return re.subn(rb"(?m)^1 0 1$", b"1 0.999 0.001", c_text)
    return c_text, 0


def without_nan_sign(text: bytes) -> bytes:
    """Drop the sign of NaN: IEEE 754 leaves it open, so it depends on the compiler."""
    return text.replace(b"-nan", b"nan")


def run_case(seed: int) -> tuple[list[str], bool, int]:
    """Run one case; return what differs, whether every step finished, and the rewritten rows."""
    rng = random.Random(seed)
    svm_type = rng.randrange(5)
    kernel = rng.randrange(4)
    probability = str(int(rng.random() < 0.3))
    gamma = repr(10.0 ** rng.uniform(-9, 1))
    train = ["-s", str(svm_type), "-t", str(kernel), "-g", gamma]
    train += [
        "-c",
        repr(10.0 ** rng.uniform(-2, 1)),
        "-n",
        repr(rng.uniform(0.05, 0.4)),
    ]
    train += [
        "-r",
        repr(rng.uniform(-1, 1)),
        "-b",
        probability,
        "-d",
        str(rng.randint(1, 4)),
    ]
    if rng.random() < 0.3:
        train += ["-q"]
    if rng.random() < 0.2:
        train += ["-h", "0"]
    if rng.random() < 0.2:
        # Class 777 is never in the data, so both tools warn.
        train += ["-w777", "2"]
    scale = ["-l", repr(rng.uniform(-3, 0)), "-u", repr(rng.uniform(0.5, 1000))]
    if rng.random() < 0.3:
        scale += ["-y", "0", repr(rng.uniform(1, 9))]

    problems: list[str] = []
    rewritten = 0
    with tempfile.TemporaryDirectory() as name:
        base = Path(name)
        outputs = {}
        for side, directory, suffix in (("c", C_DIR, ""), ("rust", RUST_DIR, "-rs")):
            work = base / side
            work.mkdir()
            write_data(random.Random(seed), work / "data", svm_type, kernel)
            tool = {
                t: str(directory / f"{t}{suffix}")
                for t in ("svm-scale", "svm-train", "svm-predict")
            }
            steps = {
                "scale -s": run(
                    [tool["svm-scale"], *scale, "-s", "params", "data"], work
                ),
                "scale -r": run([tool["svm-scale"], "-r", "params", "data"], work),
                "train": run([tool["svm-train"], *train, "data", "model"], work),
                "cross-validation": run(
                    [tool["svm-train"], *train, "-v", "3", "data"], work
                ),
            }
            # Both predictors read the C model, so an error of one writer stays in one step.
            model = base / "c" / "model"
            # The Rust loader refuses a model of NaN or infinity on purpose; C predicts from it.
            if model.exists() and not re.search(rb"nan|inf", model.read_bytes()):
                steps["predict"] = run(
                    [
                        tool["svm-predict"],
                        "-b",
                        probability,
                        "data",
                        str(model),
                        "predictions",
                    ],
                    work,
                )
            # A failed C step leaves an empty file that the Rust tool does not create.
            files = {
                p.name: p.read_bytes()
                for p in work.iterdir()
                if p.name in ("params", "model", "predictions") and p.stat().st_size
            }
            outputs[side] = {**steps, **files}
        late = {
            step
            for steps in outputs.values()
            for step, result in steps.items()
            if result is None
        }
        for key in sorted(outputs["c"].keys() | outputs["rust"].keys()):
            # A late step says nothing, but the other steps of the case still count.
            if WRITER.get(key, key) in late:
                continue
            c, rust = outputs["c"].get(key), outputs["rust"].get(key)
            if isinstance(c, bytes):
                expected, rows = without_known_differences(c)
                rewritten += rows
                c = without_nan_sign(expected)
                rust = without_nan_sign(rust) if isinstance(rust, bytes) else None
            elif c is not None:
                c = (c[0], without_nan_sign(without_known_differences(c[1])[0]), c[2])
            if c != rust:
                problems.append(
                    f"seed {seed} {key}: train {' '.join(train)}\n  C    {c!r:.300}\n  Rust {rust!r:.300}"
                )
    return problems, not late, rewritten


def main() -> int:
    """Run the cases and return nonzero when any byte differs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1, help="seed of the first case")
    parser.add_argument("--show", type=int, default=10, help="differences to print")
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be 1 or more")
    for path in (C_DIR / "svm-train", RUST_DIR / "svm-train-rs"):
        if not path.exists():
            sys.exit(f"{path} is missing; build both tool sets first, as --help shows")
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(run_case, range(args.seed, args.seed + args.cases)))
    failed = [problems for problems, _, _ in results if problems]
    for problem in [p for problems in failed for p in problems][: args.show]:
        print(problem)
    identical = sum(complete and not problems for problems, complete, _ in results)
    unfinished = sum(not complete and not problems for problems, complete, _ in results)
    print(
        f"tool bytes: {identical} of {args.cases} cases identical, {len(failed)} different, "
        f"{unfinished} not compared in full because a solver ran past 5 seconds"
    )
    rewritten = sum(rows for _, _, rows in results)
    print(
        f"tool bytes: read 0.999 for the one-class probability 0 of C in {rewritten} rows, on purpose"
    )
    # A run that compared little must not pass.
    return bool(failed) or identical < args.cases * 0.9


if __name__ == "__main__":
    raise SystemExit(main())
