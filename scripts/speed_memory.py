#!/usr/bin/env python3
"""Time train and predict, and measure peak memory, of the Rust tools against C LIBSVM.

Each set is a seeded multiclass Gaussian mixture, large enough for the C training
time to reach `--min-train-seconds`. Each program runs alone, on one thread, at
nice 19, in a rotating order: one warm-up run and `--runs` timed runs. A pair is
timed only if both programs write the same model text and the same predictions.

Usage:
    python3 scripts/speed_memory.py --out reference/speed_memory.json
    python3 scripts/speed_memory.py --out run2.json --compare reference/speed_memory.json
    python3 -I scripts/speed_memory.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASS_COUNTS = (3, 6, 10)
FEATURES = 16
SEED = 20261225
MAX_ROWS = 64000
SLOW_RATIO = 2.0
MEMORY_RATIO = 1.5
STABLE_BAND = 0.10
IDLE_LIMIT_MIB = 4.0


def write_set(path: Path, classes: int, rows: int, seed: int) -> None:
    """Write `rows` dense rows of a Gaussian mixture with overlapping classes."""
    centres = random.Random(SEED + classes)
    means = [[centres.gauss(0.0, 1.0) for _ in range(FEATURES)] for _ in range(classes)]
    rng = random.Random(seed)
    with path.open("w") as out:
        for i in range(rows):
            label = i % classes
            values = [m + rng.gauss(0.0, 2.0) for m in means[label]]
            cells = " ".join(f"{j + 1}:{v:.6g}" for j, v in enumerate(values))
            out.write(f"{label} {cells}\n")


LAUNCHER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/wait.h>

/* peakrss FILE CMD ARGS...: run CMD, write its peak resident memory (KiB) to FILE.
   The process that forks CMD is this small program, so the number is the child's own. */
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) { execv(argv[2], argv + 2); _exit(127); }
    int status;
    struct rusage ru;
    if (wait4(pid, &status, 0, &ru) < 0) return 2;
    FILE *f = fopen(argv[1], "w");
    if (!f) return 2;
    fprintf(f, "%ld\n", ru.ru_maxrss);
    fclose(f);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
"""

LAUNCHER: Path | None = None
RSS_FILE: Path | None = None


def build_launcher(work: Path) -> None:
    """Build the memory-measuring launcher into `work`."""
    global LAUNCHER, RSS_FILE
    src = work / "peakrss.c"
    src.write_text(LAUNCHER_C)
    LAUNCHER = work / "peakrss"
    RSS_FILE = work / "peakrss.out"
    subprocess.run(["gcc", "-O2", "-o", str(LAUNCHER), str(src)], check=True)


def run_timed(cmd: list[str], env: dict[str, str]) -> tuple[float, float]:
    """Run `cmd` through the launcher; return wall seconds and peak resident memory in MiB."""
    assert LAUNCHER is not None and RSS_FILE is not None, "call build_launcher first"
    start = time.perf_counter()
    proc = subprocess.run(
        [str(LAUNCHER), str(RSS_FILE), *cmd],
        env=env,
        stdout=subprocess.DEVNULL,
        preexec_fn=lambda: os.nice(19),
        check=False,
    )
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return elapsed, int(RSS_FILE.read_text()) / 1024.0


def measure(
    tasks: dict[str, list[str]], env: dict[str, str], warmup: int, runs: int
) -> dict[str, dict[str, float]]:
    """Time the commands in rotating order; return the medians per name."""
    names = list(tasks)
    for _ in range(warmup):
        for name in names:
            run_timed(tasks[name], env)
    times: dict[str, list[float]] = {n: [] for n in names}
    memory: dict[str, list[float]] = {n: [] for n in names}
    for i in range(runs):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            t, m = run_timed(tasks[name], env)
            times[name].append(t)
            memory[name].append(m)
    return {
        n: {
            "median_seconds": round(statistics.median(times[n]), 4),
            "median_peak_mib": round(statistics.median(memory[n]), 2),
        }
        for n in names
    }


class Tools:
    def __init__(self, c_train: Path, c_predict: Path, r_train: Path, r_predict: Path):
        self.c_train, self.c_predict = c_train, c_predict
        self.r_train, self.r_predict = r_train, r_predict
        self.env = dict(os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def train_cmd(self, tool: Path, data: Path, model: Path) -> list[str]:
        return [str(tool), "-q", "-s", "0", "-t", "2", str(data), str(model)]

    def predict_cmd(self, tool: Path, data: Path, model: Path, out: Path) -> list[str]:
        return [str(tool), "-q", str(data), str(model), str(out)]


def probe_rows(tools: Tools, work: Path, classes: int, minimum: float) -> int:
    """Double the row count until one C training run takes `minimum` seconds."""
    rows = 500
    while True:
        data = work / f"probe_{classes}.txt"
        write_set(data, classes, rows, SEED)
        seconds, _ = run_timed(tools.train_cmd(tools.c_train, data, work / "probe.model"), tools.env)
        if seconds >= minimum or rows >= MAX_ROWS:
            return rows
        rows *= 2


def bench_set(
    tools: Tools, work: Path, classes: int, rows: int, warmup: int, runs: int
) -> dict[str, object]:
    train = work / f"train_{classes}.txt"
    test = work / f"test_{classes}.txt"
    write_set(train, classes, rows, SEED)
    write_set(test, classes, rows, SEED + 1)
    models = {"c": work / "c.model", "rust": work / "rust.model"}
    train_tasks = {
        "c": tools.train_cmd(tools.c_train, train, models["c"]),
        "rust": tools.train_cmd(tools.r_train, train, models["rust"]),
    }
    for name, cmd in train_tasks.items():
        run_timed(cmd, tools.env)
    entry: dict[str, object] = {"classes": classes, "rows": rows, "features": FEATURES}
    if models["c"].read_bytes() != models["rust"].read_bytes():
        entry["skipped"] = "the two programs wrote different model text"
        return entry
    preds = {"c": work / "c.pred", "rust": work / "rust.pred"}
    predict_tasks = {
        "c": tools.predict_cmd(tools.c_predict, test, models["c"], preds["c"]),
        "rust": tools.predict_cmd(tools.r_predict, test, models["c"], preds["rust"]),
    }
    for cmd in predict_tasks.values():
        run_timed(cmd, tools.env)
    if preds["c"].read_bytes() != preds["rust"].read_bytes():
        entry["skipped"] = "the two programs wrote different predictions"
        return entry
    entry["model_bytes"] = models["c"].stat().st_size
    for op, tasks in (("train", train_tasks), ("predict", predict_tasks)):
        result = measure(tasks, tools.env, warmup, runs)
        result["time_ratio"] = round(
            result["rust"]["median_seconds"] / result["c"]["median_seconds"], 4
        )
        result["memory_ratio"] = round(
            result["rust"]["median_peak_mib"] / result["c"]["median_peak_mib"], 4
        )
        entry[op] = result
    return entry


def command_output(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.splitlines()[0]


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def follow_ups(sets: list[dict[str, object]]) -> list[str]:
    notes = []
    for s in sets:
        for op in ("train", "predict"):
            if op not in s:
                continue
            r = s[op]
            tag = f"{s['classes']} classes, {op}"
            if r["time_ratio"] > SLOW_RATIO:
                notes.append(f"{tag}: Rust {r['time_ratio']} times C time")
            if r["memory_ratio"] > MEMORY_RATIO:
                notes.append(f"{tag}: Rust {r['memory_ratio']} times C peak memory")
    return notes


def unstable(sets: list[dict[str, object]], previous: dict[str, object]) -> list[str]:
    old = {s["classes"]: s for s in previous["sets"]}
    notes = []
    for s in sets:
        o = old.get(s["classes"])
        for op in ("train", "predict"):
            if o is None or op not in s or op not in o:
                continue
            a, b = s[op]["time_ratio"], o[op]["time_ratio"]
            if abs(a - b) / b > STABLE_BAND:
                notes.append(f"{s['classes']} classes, {op}: ratio {a} against {b}")
    return notes


def self_test(tools: Tools, work: Path, runs: int) -> int:
    """Time the C programs against themselves; the ratio must lie in 0.97 to 1.03."""
    _, idle = run_timed(["/bin/true"], tools.env)
    print(f"self-test: /bin/true peak memory {idle:.2f} MiB")
    if idle >= IDLE_LIMIT_MIB:
        return 1
    same = Tools(tools.c_train, tools.c_predict, tools.c_train, tools.c_predict)
    rows = probe_rows(same, work, 3, 0.5)
    entry = bench_set(same, work, 3, rows, 1, runs)
    ratio = entry["train"]["time_ratio"]
    print(f"self-test: rows={rows} train ratio={ratio}")
    return 0 if 0.97 <= ratio <= 1.03 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, help="JSON file to write")
    ap.add_argument("--compare", type=Path, help="earlier JSON: reuse its sizes, list pairs that moved over 10 percent")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--min-train-seconds", type=float, default=1.0)
    ap.add_argument("--c-train", type=Path, default=ROOT / "vendor/libsvm/svm-train")
    ap.add_argument("--c-predict", type=Path, default=ROOT / "vendor/libsvm/svm-predict")
    ap.add_argument("--rust-train", type=Path, default=ROOT / "target/release/svm-train-rs")
    ap.add_argument("--rust-predict", type=Path, default=ROOT / "target/release/svm-predict-rs")
    args = ap.parse_args()
    tools = Tools(args.c_train, args.c_predict, args.rust_train, args.rust_predict)
    for tool in (args.c_train, args.c_predict, args.rust_train, args.rust_predict):
        if not tool.exists():
            sys.exit(f"missing program: {tool.name}")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        build_launcher(work)
        if args.self_test:
            return self_test(tools, work, args.runs)
        previous = json.loads(args.compare.read_text()) if args.compare else None
        sizes = {s["classes"]: s["rows"] for s in previous["sets"]} if previous else {}
        sets = []
        for classes in CLASS_COUNTS:
            rows = sizes.get(classes) or probe_rows(tools, work, classes, args.min_train_seconds)
            print(f"{classes} classes: {rows} rows", flush=True)
            sets.append(bench_set(tools, work, classes, rows, args.warmup, args.runs))

    report = {
        "cpu": cpu_model(),
        "rustc": command_output(["rustc", "--version"]),
        "gcc": command_output(["gcc", "--version"]),
        "kernel": "rbf (-t 2), C-SVC (-s 0), default cost, gamma and cache size",
        "method": f"{args.warmup} warm-up and {args.runs} timed runs, rotating order, one thread, nice 19; peak memory read by a small C launcher that forks each program",
        "sets": sets,
        "stage_b_follow_ups": follow_ups(sets),
    }
    if previous:
        report["moved_over_10_percent_against_first_run"] = unstable(sets, previous)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
