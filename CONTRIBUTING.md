# SPDX-License-Identifier: BSD-3-Clause

# Contributing

## Pull requests

Send all changes as pull requests. Do not push to `main`.

## Gates

The list below is the CI gate list. Each pull request must pass these gates.
Run the same commands on your machine before you open the pull request.

```
# CI MSRV job
cargo +1.85.0 build --locked --all-features

python3 scripts/check_rules.py .
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings

# Build C reference tools
make -C vendor/libsvm

cargo test --locked --all-features
cargo test --locked --no-default-features
cargo test --locked --features rayon
cargo test --doc --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo deny --locked check

cargo build --release --locked -p svm-train-rs -p svm-predict-rs -p svm-scale-rs
bash scripts/compare_references.sh
python3 scripts/compare_tool_bytes.py --cases 200
```

Run quick parity with `DIFF_SCOPE=quick PARITY_REPORT=.tmp/parity_quick.json bash scripts/parity_ulp.sh`; the full run of every case is the command listed below.

## Heavy checks

Run `bash scripts/heavy_x3.sh fuzz` on x3 to check both parsers for 300 seconds each.
Fuzzing runs only when someone starts it; the script removes its nightly and cargo-fuzz even after failures.
Run `bash scripts/heavy_x3.sh bench` on x3 to measure Rust against C.
Both commands save logs under `heavy-logs/`; add `--dry-run` to preview the commands.
The Kani job runs on pull requests that change `crates/libsvm/src`.

## Port code

This project is a Rust port of LIBSVM. Before you add or change port code:

1. Freeze a reference from the original C code. The reference holds the
   inputs and the outputs of the original.
2. Show that the Rust code gives the same outputs as the original, with the
   tolerance stated for each output. Build the release tools, then run the
   parity script.

   ```
   cargo build --release --locked -p svm-train-rs -p svm-predict-rs
   bash scripts/compare_references.sh
   ```

3. For a change that can move a number, run this command from the
   repository root:

   ```
   bash scripts/parity_ulp.sh
   ```

   The command builds the C tools.
   The suite runs every configuration that it supports.
   The suite skips the 10 configurations that it lists as skipped.
   The command runs the C tool and the Rust tool on the same machine.
   The command compares probabilities at the precision that the tools print.
   The command compares support-vector rows at the precision that the tools print.
   The command writes `parity/parity_ulp.json`.
   The run takes a long time.

A pull request that has no frozen reference and no parity result is not
accepted.

## Licence

Your contribution is licensed under BSD-3-Clause, the licence of this project.
