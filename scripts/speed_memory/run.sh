#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Build C LIBSVM and each commit of libsvm-rs, then time them with speed_memory.py.
#
#   bash run.sh CLONE OUT CORE NAME=COMMIT [NAME=COMMIT ...] [-- options for speed_memory.py]
#
# CLONE is a git clone of libsvm-rs that has the commits. It is only read. OUT is a new directory.
# The script stops at the first failed build or run.
set -euo pipefail

[[ $# -ge 4 ]] || { sed -n '3,8p' "$0"; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
clone=$(cd "$1" && pwd); out=$2; core=$3; shift 3
[[ ! -e $out ]] || { echo "STOP: $out exists" >&2; exit 1; }
versions=()
while [[ $# -gt 0 && $1 != -- ]]; do versions+=("$1"); shift; done
[[ $# -eq 0 ]] || shift
[[ ${#versions[@]} -gt 0 ]] || { echo "STOP: name at least one commit" >&2; exit 2; }

mkdir -p "$out"; out=$(cd "$out" && pwd)
build=$(mktemp -d "${TMPDIR:-/tmp}/speed-build.XXXXXX")
trap 'rm -rf "$build"' EXIT
unset RUSTFLAGS CARGO_TARGET_DIR CARGO_BUILD_TARGET CFLAGS CXXFLAGS CXX
gcc -O2 -Wall -o "$build/launch" "$here/launch.c"

tools=()
for version in "${versions[@]}"; do
    name=${version%%=*}; commit=${version#*=}
    git clone -q --shared --no-checkout "$clone" "$build/src-$name"
    git -C "$build/src-$name" checkout -q --detach "$commit"
    if [[ ${#tools[@]} -eq 0 ]]; then
        # The C tools come from the vendored LIBSVM 3.37 with its own Makefile and flags.
        make -C "$build/src-$name/vendor/libsvm" clean >/dev/null
        make -C "$build/src-$name/vendor/libsvm" svm-train svm-predict >"$out/build-c.log" 2>&1
        mkdir "$build/c"
        cp "$build/src-$name/vendor/libsvm/svm-train" "$build/c/train"
        cp "$build/src-$name/vendor/libsvm/svm-predict" "$build/c/predict"
        tools+=(--tool "c=$build/c")
    fi
    (cd "$build/src-$name" && cargo build --release --locked -p svm-train-rs -p svm-predict-rs) >"$out/build-$name.log" 2>&1 \
        || { tail -20 "$out/build-$name.log" >&2; echo "STOP: build of $name failed" >&2; exit 1; }
    mkdir "$build/$name"
    cp "$build/src-$name/target/release/svm-train-rs" "$build/$name/train"
    cp "$build/src-$name/target/release/svm-predict-rs" "$build/$name/predict"
    tools+=(--tool "$name=$build/$name")
done
{
    date -u +%FT%TZ; rustc --version; g++ --version | head -1; printf '%s\n' "${versions[@]}"
    cat "/sys/devices/system/cpu/cpu$core/cpufreq/scaling_governor" 2>/dev/null || true
    cat "/sys/devices/system/cpu/cpu$core/topology/thread_siblings_list" 2>/dev/null || true
} >"$out/setup.txt"
python3 -I "$here/speed_memory.py" --launcher "$build/launch" --core "$core" --out "$out" "${tools[@]}" "$@" 2>&1 | tee "$out/run.log"
date -u +%FT%TZ >>"$out/setup.txt"
