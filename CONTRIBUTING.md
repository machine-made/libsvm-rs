# SPDX-License-Identifier: BSD-3-Clause

# Contributing

## Pull requests

Send all changes as pull requests. Do not push to `main`.

## Gates

Each pull request must pass these gates.
Run them on your machine before you open the pull request.
The `Check` job on GitHub runs the same `mise run check`.

```
mise run check
cargo +1.88.0 build --locked --all-features   # minimum Rust version
```

[mise](https://mise.jdx.dev) installs cargo-nextest and cargo-deny in the versions that `mise.toml` names, and `mise.toml` lists every command of the check.
It needs a C++ compiler, `make`, Python 3 and `objdump`, and it covers formatting, lints, tests, documentation, licences, the reference comparison and the quick parity run.
The full parity run of every case is the command listed below.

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
