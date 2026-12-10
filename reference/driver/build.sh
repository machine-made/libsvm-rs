#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail
cd "$(dirname "$0")/../.."
src=.tmp/reference_upstream/libsvm
out=.tmp/parity_driver
mkdir -p "$out"
# setup_reference_libsvm.sh must have verified the pinned checkout first.
python3 - "$src" <<'PY'
import json, subprocess, sys
from pathlib import Path
lock = json.loads(Path('reference/libsvm_upstream_lock.json').read_text())
head = subprocess.check_output(['git', '-C', sys.argv[1], 'rev-parse', 'HEAD'], text=True).strip()
subprocess.run(['git', '-C', sys.argv[1], 'diff', '--exit-code', 'HEAD', '--', 'svm.cpp', 'svm.h', 'svm-train.c'], check=True)
if head != lock['upstream_commit']:
    raise SystemExit('driver source differs from upstream lock')
PY
for level in 0 2; do
    c++ -std=c++11 -O"$level" -ffp-contract=off -I "$src" \
        reference/driver/capture.cpp "$src/svm.cpp" -o "$out/c-O$level"
done
cargo build --locked --release -p libsvm-rs
target_dir="$(cargo metadata --locked --no-deps --format-version 1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
release_dir="$target_dir/release"
# Reuse the Rust CLI parser without changing production source or Cargo files.
python3 - <<'PY'
from pathlib import Path
source = Path('bins/svm-train-rs/src/main.rs').read_text()
old = 'use libsvm_rs::io::{format_g, load_problem, save_model};'
assert source.count(old) == 1
module = Path('reference/driver/capture.rs').resolve()
source = source.replace(old, 'use libsvm_rs::io::{format_g, load_problem};\n'
                        f'#[path = "{module}"] mod capture;\nuse capture::save_model;')
Path('.tmp/parity_driver/train.rs').write_text(source)
PY
rustc --edition=2024 -O .tmp/parity_driver/train.rs \
    --extern "libsvm_rs=$release_dir/liblibsvm_rs.rlib" \
    -L "dependency=$release_dir/deps" -o "$out/rust"

rustc --edition=2024 --test reference/driver/capture.rs \
    --extern "libsvm_rs=$release_dir/liblibsvm_rs.rlib" \
    -L "dependency=$release_dir/deps" -o "$out/format-test"
"$out/format-test"
