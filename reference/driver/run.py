#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Capture trained models before text rounding, with one RNG stream per process."""

import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_differential_suite as suite
import parity_compare as compare

CLASSES = (
    "header_floats",
    "sv_coef",
    "support_vector_values",
    "decision_values",
    "plain_predictions",
    "probabilities",
    "labels_counts",
)


def read_capture(path):
    doc = compare.load_document(path, "driver")
    if not isinstance(doc, dict) or set(doc) != set(CLASSES):
        raise ValueError(f"{path}: wrong driver output classes")
    for key, values in doc.items():
        if not isinstance(values, list):
            raise ValueError(f"{path}: {key} must be an array")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{path}: {key} must contain finite numbers")
            compare.reject_unless_f64(value, key, "driver")
    if not doc["plain_predictions"] or not doc["labels_counts"]:
        raise ValueError(f"{path}: empty model or predictions")
    return doc


def main():
    os.chdir(ROOT)
    subprocess.run(["bash", "reference/driver/build.sh"], check=True)
    work = ROOT / ".tmp/parity_driver"
    records = json.loads(Path("reference/differential_results.json").read_text())
    docs = {side: {key: {} for key in CLASSES} for side in ("c-O0", "c-O2", "rust")}
    cases = []
    omitted = []
    for rec in records["cases"]:
        if rec["status"] == "skip" or rec.get("folds"):
            omitted.append(
                {
                    "id": rec["id"],
                    "reason": rec.get("reason", "cross-validation CLI check"),
                }
            )
            continue
        if rec["status"] == "fail":
            raise ValueError(f"differential suite failed: {rec['id']}")
        data = ROOT / rec["dataset"]
        modes = [False, True] if rec["svm_type"] in (0, 1, 3, 4) else [False]
        for probability in modes:
            case = rec["id"] + (".prob" if probability else ".plain")
            args = [
                "-q",
                "-s",
                str(rec["svm_type"]),
                "-t",
                str(rec["kernel"]),
                *suite.extra_args_for(rec["profile"], rec["svm_type"], rec["kernel"]),
            ]
            if probability:
                args += ["-b", "1"]
            for side, doc in docs.items():
                output = work / f"{side}.json"
                output.unlink(missing_ok=True)
                subprocess.run(
                    [str(work / side), *args, str(data), str(output)],
                    env={**os.environ, "PARITY_DRIVER_DATA": str(data)},
                    check=True,
                )
                capture = read_capture(output)
                for key in CLASSES:
                    doc[key][case] = capture[key]
            cases.append(case)
            print(f"captured {case}", flush=True)
    for side, doc in docs.items():
        (work / f"{side}-export.json").write_text(
            json.dumps(doc, allow_nan=False) + "\n"
        )
    config = json.loads(Path("parity/tolerances.json").read_text())
    passed, fields = compare.measure(docs["c-O0"], docs["c-O2"], config)
    spread = {
        key: {
            "max_ulp": max(
                (f.max_ulp for f in fields if f.name.startswith(key + ".")), default=0
            ),
            "fields_failed": sum(
                not f.passed() for f in fields if f.name.startswith(key + ".")
            ),
        }
        for key in CLASSES
    }
    payload = {
        "platform": platform.platform(),
        "upstream": json.loads(Path("reference/libsvm_upstream_lock.json").read_text()),
        "builds": ["-O0 -ffp-contract=off", "-O2 -ffp-contract=off"],
        "precision": "%.17g (round-trip binary64)",
        "cases": cases,
        "omitted_suite_cases": omitted,
        "classes": spread,
        "pass": passed,
    }
    spread_path = (
        Path("reference/spread.json")
        if os.environ.get("DIFF_SCOPE", "full") == "full"
        else work / "spread-quick.json"
    )
    spread_path.write_text(json.dumps(payload, indent=2) + "\n")
    if not passed:
        raise SystemExit(
            "C optimization spread is nonzero; investigate before claiming parity"
        )


if __name__ == "__main__":
    main()
