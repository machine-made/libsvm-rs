#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Time svm-train and svm-predict of several builds against C LIBSVM, one program at a time.

Every run is a new process on one fixed core, so prediction never profits from an earlier
training. All builds predict with the model file of the C tool. Every build must write the same
model and the same predictions as C, or the script stops. samples.json holds every single run.

    python3 speed_memory.py --launcher L --core N --out DIR --tool c=DIR --tool main=DIR ...

Each DIR holds `train` and `predict`. The first tool is the one that the others are divided by.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

Sample = dict[str, float | int | str]
Samples = dict[str, list[Sample]]

SEED = 20261225
KERNELS = {"linear": "0", "rbf": "2"}
# Name: features, share of filled cells, class counts.
FILLS = {
    "dense": (16, 1.0, (3, 6, 10)),
    "80% filled": (20, 0.8, (3, 10)),
    "5% filled": (1000, 0.05, (3, 10)),
}
TICK = os.sysconf("SC_CLK_TCK")


def write_set(
    path: Path, classes: int, rows: int, features: int, share: float, seed: int
) -> None:
    """Write rows of a Gaussian mixture with overlapping classes. `share` of the cells is filled."""
    centres = random.Random(SEED + classes)
    means = [[centres.gauss(0.0, 1.0) for _ in range(features)] for _ in range(classes)]
    rng = random.Random(seed)
    with path.open("w") as out:
        for i in range(rows):
            mean = means[i % classes]
            cells = [
                f"{j + 1}:{mean[j] + rng.gauss(0.0, 2.0):.6g}"
                for j in range(features)
                if share == 1.0 or rng.random() < share
            ]
            out.write(f"{i % classes} {' '.join(cells)}\n")


def busy_seconds() -> float:
    """Return the time that all cores together were busy."""
    fields = [
        int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
    ]
    return (sum(fields) - fields[3] - fields[4]) / TICK


class Runner:
    def __init__(self, launcher: str, core: int) -> None:
        self.launcher, self.core = launcher, str(core)
        self.env = dict(
            os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", LC_ALL="C"
        )

    def run(self, cmd: list[str | Path]) -> Sample:
        start = datetime.now(UTC).isoformat(timespec="milliseconds")
        before = busy_seconds()
        done = subprocess.run(
            [self.launcher, self.core, *map(str, cmd)],
            env=self.env,
            check=False,
            stdout=subprocess.PIPE,
            text=True,
        )
        others = busy_seconds() - before
        if done.returncode != 0:
            sys.exit(f"STOP: exit code {done.returncode}: {' '.join(map(str, cmd))}")
        wall, cpu, peak, switches = done.stdout.split()
        return {
            "start": start,
            "wall_s": float(wall),
            "cpu_s": float(cpu),
            "peak_kib": int(peak),
            "forced_switches": int(switches),
            # Share of one core that other programs used. The counter has steps of 10 ms.
            "other_load": round(max(0.0, others - float(cpu)) / float(wall), 2),
        }


def median(samples: list[Sample], key: str) -> float:
    return statistics.median(float(s[key]) for s in samples)


def ratio(runs: list[Sample], ref: list[Sample], key: str = "wall_s") -> float:
    return median(runs, key) / median(ref, key)


def line(name: str, op: str, samples: Samples, base: str) -> str:
    """One table line: ratios of medians, each half on its own, the best run, memory and load."""
    cells = [f"{name:<34}{op:<9}"]
    for tool, runs in samples.items():
        if tool == base:
            cells.append(
                f"{median(runs, 'wall_s') * 1e3:9.1f} ms{median(runs, 'peak_kib') / 1024:7.2f} MiB"
            )
            continue
        ref = samples[base]
        half = len(ref) // 2
        best = min(float(s["wall_s"]) for s in runs) / min(
            float(s["wall_s"]) for s in ref
        )
        cells.append(
            f" | {ratio(runs, ref):.3f} ({ratio(runs[:half], ref[:half]):.3f} {ratio(runs[half:], ref[half:]):.3f})"
            f" {best:.3f} {ratio(runs, ref, 'cpu_s'):.3f} {ratio(runs, ref, 'peak_kib'):.3f}"
        )
    worst = max(float(s["other_load"]) for runs in samples.values() for s in runs)
    cells.append(f" | {worst:.2f}")
    return "".join(cells)


def measure(
    runner: Runner,
    args: argparse.Namespace,
    work: Path,
    title: str,
    kernel: str,
    shape: tuple[int, int, float],
    result: dict[str, object],
) -> tuple[Samples, Samples]:
    """Train and predict one problem with every tool. Return every single run of both.

    `result` gets the sizes and each run at once, so that a failure loses none of them.
    """
    tools, base = args.tools, args.base
    classes, features, share = shape
    data, test = work / "train.txt", work / "test.txt"

    def train(name: str) -> list[str | Path]:
        model = work / f"{name}.model"
        return [
            tools[name] / "train",
            "-q",
            "-s",
            "0",
            "-t",
            KERNELS[kernel],
            data,
            model,
        ]

    def predict(name: str) -> list[str | Path]:
        return [
            tools[name] / "predict",
            "-q",
            test,
            work / f"{base}.model",
            work / f"{name}.out",
        ]

    def sized(path: Path, seed: int, command: list[str | Path], target: float) -> int:
        """Double the rows until the base tool needs `target` seconds. Return the rows."""
        rows = min(500, args.max_rows)
        while True:
            write_set(path, classes, rows, features, share, seed)
            if float(runner.run(command)["wall_s"]) >= target or rows >= args.max_rows:
                return rows
            rows = min(2 * rows, args.max_rows)

    def timed(op: str, command: Callable[[str], list[str | Path]]) -> Samples:
        for name in tools:
            runner.run(command(name))
        samples: Samples = {name: [] for name in tools}
        result[op] = samples
        for i in range(args.runs):
            for name in args.orders[i % len(args.orders)]:
                samples[name].append(runner.run(command(name)))
        return samples

    def same(kind: str, suffix: str) -> None:
        want = (work / f"{base}.{suffix}").read_bytes()
        for name in tools:
            if (work / f"{name}.{suffix}").read_bytes() != want:
                sys.exit(f"STOP: {title}: {name} writes {kind} that differ from {base}")

    result.update(features=features, filled=share, same_results_as_base=False)
    result["train_rows"] = sized(data, SEED, train(base), args.train_seconds)
    train_runs = timed("train", train)
    same("model files", "model")
    result["test_rows"] = sized(test, SEED + 1, predict(base), args.predict_seconds)
    predict_runs = timed("predict", predict)
    same("predictions", "out")
    result["same_results_as_base"] = True
    return train_runs, predict_runs


def orders(tools: list[str], runs: int) -> list[tuple[str, ...]]:
    """Return the order of the tools for each run: all orders in turn if they are few."""
    rng = random.Random(SEED)
    if math.factorial(len(tools)) <= max(runs, 24):
        every = list(itertools.permutations(tools))
        rng.shuffle(every)
        return every
    return [tuple(rng.sample(tools, len(tools))) for _ in range(runs)]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--launcher", required=True)
    ap.add_argument("--core", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tool", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--runs", type=int, default=24)
    ap.add_argument("--train-seconds", type=float, default=1.0)
    ap.add_argument("--predict-seconds", type=float, default=0.5)
    ap.add_argument("--max-rows", type=int, default=32000)
    ap.add_argument(
        "--only", help="run only the problems whose name contains this text"
    )
    args = ap.parse_args()
    if args.runs < 2 or args.max_rows < 1:
        ap.error("--runs needs at least 2 and --max-rows at least 1")

    tools = {name: Path(path) for name, path in (t.split("=", 1) for t in args.tool)}
    args.tools, args.base = tools, next(iter(tools))
    args.orders = orders(list(tools), args.runs)
    runner = Runner(args.launcher, args.core)
    args.out.mkdir(parents=True, exist_ok=True)
    cpu = next(
        x.split(":")[1].strip()
        for x in Path("/proc/cpuinfo").read_text().splitlines()
        if "model name" in x
    )
    problems: dict[str, dict[str, object]] = {}
    report = {
        "cpu": cpu,
        "host_kernel": platform.release(),
        "core": args.core,
        "runs": args.runs,
        "tools": {n: str(p) for n, p in tools.items()},
        "problems": problems,
    }
    head = (
        f"{args.base}: median ms, median peak memory. Others, divided by {args.base}: median time (first half, "
        "second half), best time, CPU time, peak memory. Last: highest load by other programs, 1.00 = one core.\n"
        f"Columns: {' | '.join(tools)}\n"
    )
    table = args.out / "table.txt"
    table.write_text(head)
    print(head, end="", flush=True)

    for (fill, (features, share, counts)), kernel in itertools.product(
        FILLS.items(), KERNELS
    ):
        for classes in counts:
            title = f"{fill}, {kernel}, {classes} classes"
            if args.only and args.only not in title:
                continue
            with tempfile.TemporaryDirectory(prefix="speed-run-") as tmp:
                problems[title] = {}
                shape = (classes, features, share)
                try:
                    runs = measure(
                        runner, args, Path(tmp), title, kernel, shape, problems[title]
                    )
                finally:
                    text = json.dumps(report, indent=1) + "\n"
                    # A stop while it writes must not damage the runs so far, and another
                    # run into the same folder must not take this file.
                    unfinished = args.out / f"samples.json.{os.getpid()}.part"
                    unfinished.write_text(text)
                    unfinished.replace(args.out / "samples.json")
            for op, samples in zip(("train", "predict"), runs, strict=True):
                text = line(title, op, samples, args.base)
                print(text, flush=True)
                with table.open("a") as f:
                    f.write(text + "\n")
    if not problems:
        sys.exit("STOP: no problem was run")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
