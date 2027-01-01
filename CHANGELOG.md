# Changelog

## Unreleased

- Added `Debug` for `Kernel`, `Cache`, `SvcQ`, `OneClassQ` and `SvrQ`
- Added parallel training to the `rayon` feature: several threads compute one large kernel column. The model stays the same in every bit. A small column stays on one thread and does not start the global thread pool
- Added `predict_batch`, `predict_values_batch` and `predict_probability_batch`, which predict many rows in one call. They compute eight rows at a time and take less time than many calls for one row. Fewer than four rows, precomputed kernels and rows whose features are not in rising order still go one by one. The results stay the same in every bit. With the `rayon` feature, a large call uses several threads
- Added `try_svm_train`, `try_svm_cross_validation`, `try_predict`, `try_predict_values`, `try_predict_probability` and the three batch calls such as `try_predict_batch`. They return an error where the calls without `try_` panic. The results stay the same in every bit
- Added checks to `try_svm_train` that `check_parameter` does not make. It names a row whose features are not in rising order, and a missing column of a precomputed kernel. It also returns an error when nu-SVC finds a margin of zero, where `svm_train` gives a model of NaN
- Fixed `SvcQ` and `OneClassQ` returning zeros for a column after a caught panic in `get_q`. A length above the number of rows causes such a panic. The next call now computes the column again
- Fixed the memory limit of `Cache` after a request for a column longer than the whole limit; the limit grew, and the cache then kept too many columns. The limit now also covers the spare room of a column that grows
- Fixed the one-class probability when the decision value is not a number, which very large feature values can cause; it is now `0`, as in C. It was `0.999`, although the label says outlier
- Fixed deserializing a model with the `serde` feature when a kernel parameter that its kernel ignores has an odd value, such as a `degree` of -1 with a linear kernel; such a model trains, saves and loads as a model file, and it now deserializes too
- Improved the speed of training and prediction for dense data, because the kernel loops make fewer checks; results stay the same in every bit
- Improved the speed of `svm-predict-rs`, which now predicts with the new batch calls; cross-validation and probability training use them too
- Improved the memory use of loaded rows, which no longer keep spare room
- Changed the minimum Rust version from 1.85 to 1.101. From now on only the latest stable Rust is supported, so update Rust before you update this crate. With an older Rust, stay on 0.10.0
- Changed `svm_cross_validation` for a fold without training rows. It panics with the same message, but now before it draws random numbers. Calls after a caught panic therefore use other random numbers than before

## 0.10.0

- Added the crate contract, which records input rules, errors, determinism, features, and parity limits; a thread test compares training, prediction, and cross-validation bits
- Added `CONTRIBUTING.md`, which records the pull-request gates and the parity command
- Added full-precision model and prediction drivers for `scripts/parity_ulp.sh`; on Linux x86-64 against pinned C LIBSVM v337, all seven output classes matched across 392 models and 6,388,950 values at zero ULP, with zero C `-O0`/`-O2` spread; the report records per-class tolerances and capture precision.
- Added `scripts/compare_tool_bytes.py`, which runs the C tools and the Rust tools on random data and compares every output file byte for byte
- Added `set_message_handler`, which corresponds to `svm_set_print_string_function` of C LIBSVM and receives solver progress and warnings
- Fixed the model loader and the model writer, which now reject a precomputed-kernel sample serial number above `i32::MAX`; before, the loader accepted it and the writer silently wrote `2147483647`; C LIBSVM casts the serial to an `int` wherever it uses it; the errors of the loader, the writer and `check_parameter` name the value and the limit; `save_model` checks every serial before it creates the file, so a failed save no longer truncates an existing model file
- Fixed `load_model` rejecting a classifier that was trained on rows of a single class, which C LIBSVM loads; such a model now loads, and with `-b 1` it keeps its probability support
- Fixed `load_problem` reading a number that is too large, such as `1e999`, as infinity, which gave a model of NaN; it now returns an error that names the line, as `svm-train` does
- Fixed `check_parameter` and `SvmParameter::validate` accepting NaN; they now return an error that names the parameter or the row, also for an infinite feature, an infinite `gamma`, `coef0` or `p`, and a class label outside the `i32` range
- Fixed one-class training panicking, and `check_parameter` returning an error, when a problem has fewer labels than rows; one-class training ignores the labels, so both now accept any number of them
- Fixed `svm_one_class_probability` panicking when the number of labels differs from the number of rows; it never reads the labels
- Fixed the command-line tools stopping without a model, predictions or scaled data when they cannot write a message, for example to a closed pipe or a full disk; the message is lost, and the result is complete; `svm-train-rs -v` saves no file, so it ends with an error when it cannot print its result
- Fixed `svm-scale-rs` losing rows that it had already scaled when a later row could not be read
- Fixed numbers next to a power of ten in model files, scaling files and `format_g`, for example `9.9999999999999991e-05` and `1e+06`; the text is now the same as C `printf`
- Fixed `svm-scale-rs` writing rows without a label, or with a value replaced by zero, when it could not read the input; it now names a line that it cannot parse and stops before it writes data, and it also stops for a damaged `-r` file
- Fixed `svm-scale-rs` panicking when the reader of its output closes early, for example `svm-scale-rs data | head`
- Fixed `svm-train-rs` and `svm-predict-rs` refusing files above 64 MiB; the tools now read files of any size, as C does, and the library loaders keep their default limits
- Fixed `svm-predict-rs` writing its accuracy and error summary to standard error; it now writes to standard output, as C does, and `-q` still turns it off
- Fixed the header of one-class probability output in `svm-predict-rs`, which is now `label normal outlier`, as in C
- Fixed the solver progress of `svm-train-rs`, which now goes to standard output and has every line of `svm-train`, such as `nu = 0.431029`; progress marks appear while training runs; `-q` now keeps warnings on standard error, as in C
- Fixed `svm-predict-rs` ending with success when the disk became full during the last write of its output file; it now returns the error
- Improved the public API examples, which now compile and cover parameter building, model access, kernels, solvers, probability, and memory-backed I/O
- Improved training, prediction, probability, model I/O, cross-validation, utilities, and types: they lost their module-wide indexing and integer arithmetic exemptions, private code checks lengths before hot loops, and public signatures stay unchanged
- Improved the kernel, the cache, and the Q matrix: they lost their module-wide exemptions for indexing and for integer arithmetic, checked access replaced raw indexing in private code, and each remaining raw access kept one single-site exception that named the guarantee
- Improved the solver: it lost its module-wide exemptions for indexing and for integer arithmetic, private code checks vector lengths before hot loops and swaps, the remaining indexing exceptions name the bounds that protect each access, and a solve with more than 2^53 rows panics with a message that names the limit, so the free-row counts convert exactly to `f64`
- Improved the parity statement in the README and the guides, which now gives the measured result: no difference in any bit of the measured cases on Linux x86-64
- Changed the minimum Rust version from 1.80 to 1.85, because edition 2024 needs it
- Changed training, prediction, metric and model-getter functions to carry `#[must_use]`, so a caller that drops their result gets a warning
- Changed inputs that earlier versions tolerated to panic with a message; one case is regression training with more labels than instances; another is prediction with a hand-built model whose `n_sv` sums to less than its support vector count; the documented requirements do not change
- Changed the library to print nothing by itself; before, training wrote its progress to standard error; call `set_message_handler` to receive it
- Changed the repository settings to enable GitHub issues again; `NOTICE` points bug reports and ideas to the issue tracker, and `NOTICE` and `SECURITY.md` keep vulnerability reports on the private advisory form

## 0.9.4

- Fixed predictions with three or more classes when two classes tie for the most votes; `predict` and `svm-predict-rs` returned the last tied class, and now return the first, as C LIBSVM does
- Fixed the fold shuffle of a class with one member; it now draws one random value, as in C, which changes later stratified cross-validation folds for problems with such a class
- Fixed `save_model` and `save_model_to_writer` returning success when the last write failed, for example on a full disk, which left an incomplete model file; they now return the error

## 0.9.3

- Fixed saved models, `svm-scale-rs` output and `svm-predict-rs` output, which lost the trailing zeros of whole numbers; a support-vector value of `10000000` was saved as `1`, so a loaded model could predict other classes than the model in memory; the fault hit support-vector values from 10,000,000 to 99,999,999 that end in zero after rounding to 8 digits, 17-digit values (such as `rho` and the coefficients) of 1e16 and above, and 6-digit output from 100,000 to 999,999; train and save affected models again, because the files that an earlier version saved are wrong
- Changed `Cargo.lock` to pin `serde_json` and `serde` to versions without known advisories or yanked releases; `serde_json` is a development dependency only, and projects that depend on `libsvm-rs` resolve their own lockfile

## 0.9.2

- Fixed the WebAssembly example script, which now installs the `wasm-bindgen` command-line tool in the same version as the crate that the build resolves
- Changed the repository, homepage and docs links to point to github.com/machine-made/libsvm-rs; the code does not change
- Changed the package metadata and the `NOTICE` file to drop the personal email address; the `NOTICE` contact is now the vulnerability report form
- Changed the development dependencies `proptest` and `serde_json` to newer versions; the library code and its runtime dependencies do not change

## 0.9.1

- Added `crates/libsvm/LICENSE` and `crates/libsvm/NOTICE` to the published crate; the `libsvm-rs` package on crates.io now carries the BSD-3-Clause license and the LIBSVM copyright notice, and releases up to 0.9.0 carried them only in the GitHub repository
- Added a Disclaimer section to `README.md`, which states that the software comes "as is", without warranty, and that it is not validated for engineering design, certification, or safety-critical use
- Added `SECURITY.md`, which named the supported release and the GitHub private vulnerability-reporting link; GitHub issues are disabled for this repository
- Added four in-process SVR training benchmarks on `housing_scale` to `crates/libsvm/benches/svm_bench.rs`: `svr_epsilon_linear`, `svr_epsilon_rbf`, `svr_nu_linear`, and `svr_nu_rbf`
- Fixed the `predict.rs` test that compares Rust predictions with C `svm-predict` and returned early in CI, because CI never built the C tools; the Test and Code coverage jobs now build them first; library line coverage in CI now reads 93.24 % (was 92.73 %)
- Fixed the `MSRV (1.80.0)` CI job and the beta build column, which ran Rust 1.93.1 because `rust-toolchain.toml` overrode the toolchain that the job installed; they now call `cargo +1.80.0` and `cargo +beta`, and Rust 1.80.0 builds the workspace
- Fixed `Cargo.lock` to pin `crossbeam-epoch` 0.9.21 (was 0.9.18) for RUSTSEC-2026-0204, an invalid pointer dereference in `fmt::Pointer`; the crate comes in through the optional `rayon` feature; projects that depend on `libsvm-rs` resolve their own lockfile, and `cargo update -p crossbeam-epoch` moves them to the fixed version
- Fixed `Cargo.lock` to pin `anyhow` 1.0.104 (was 1.0.102) for RUSTSEC-2026-0190; `anyhow` is a development dependency only
- Improved the README numbers, which now match the committed reports: test count 202 (was "~124"), the performance table, coverage, and the parity tolerance (relative `1.5e-5` and absolute `1e-8`, instead of "~1e-8"); the README now states that the differential counts depend on the platform: 237/3/0/10 on macOS and 240/0/0/10 on Linux for the same code
- Changed `Solver` working-set selection, the gradient update, and `SvrQ::get_q` to index slices cut to the active length, so the compiler drops the per-element bounds checks; arithmetic, operation order, and iteration order did not change: 74 model files from the benchmark configurations stayed byte-identical, and the 250-case differential suite gave identical results for every case; on `housing_scale`, SVR training fell from 1.37–1.59 to 1.13–1.14 times the C instruction count (callgrind, without LTO); on one machine (Ryzen 9 9900X), the CLI `train_probability` median Rust/C time ratio went from 1.007 to 0.979, and the worst case from 1.29 to 1.11
- Changed `[profile.release]` in the workspace `Cargo.toml` to set `lto = "fat"` and `codegen-units = 1`; it applies to the CLI binaries and benchmarks built from this repository, crates that depend on `libsvm-rs` keep their own profile, and on top of the solver change it removed 1.4–2.2 % more SVR training instructions on `housing_scale`
- Changed the library and the three CLI crates to declare `#![forbid(unsafe_code)]`; the code had no `unsafe` before, and the compiler now rejects any
- Changed implementation internals from the README to `docs/ARCHITECTURE.md`

## 0.9.0

- Added `SvmParameterBuilder`, which provides idiomatic construction-time validation for parameters, using the same checks as `svm_check_parameter`
- Added optional `serde` support for `SvmModel` and `SvmParameter`, with LIBSVM's integer enum codes preserved and the text model format remaining canonical
- Added optional `rayon` support for parallel cross-validation folds and parallel probability-estimation fold training
- Added a CI check that the core library builds for `wasm32-unknown-unknown`
- Added a migration guide for moving C LIBSVM and `libsvm-sys2` workflows to `libsvm-rs`
- Added `VISION.md` and refreshed the README, reference, and performance notes for the 0.9.0 release line
- Fixed the WebAssembly core-library CI job, which now installs the `wasm32-unknown-unknown` target for the pinned Rust toolchain before building
- Fixed Benchmark CI to use static, least-privilege permissions, and fixed the Criterion benchmark harness to use `std::hint::black_box` with current Criterion releases
- Fixed negative `gamma` for polynomial/RBF/sigmoid kernels at model load (text and serde paths), and refreshed the security audit covering the serde, rayon, builder, and PRNG surfaces (`SECURITY_AUDIT.md`)
- Changed the MSRV from 1.75 to 1.80, required by rayon-core 1.13; previously the 1.75 claim was unsatisfiable with the `rayon` feature
- Changed Linux probability estimation and probability cross-validation to replicate glibc `rand()` for the stratified shuffle, which restores C LIBSVM parity; Linux users of probability estimation or cross-validation should expect outputs to differ from 0.8.1 by design
- Changed the default repository branch to `main`; downstream links, badges, clone commands, and automation that referenced `master` should be updated
- Changed the differential reference artifacts to a new baseline on macOS, and refreshed the benchmark and integration demo artifacts
- Changed the development tooling and CI pins, including the Node 24 GitHub Actions runtime and current benchmark/dependency updates

## 0.8.1

- Fixed the model loader, which now rejects malformed classification models that omit the `nr_sv`/`label` lines; such files previously loaded with empty vectors and then panicked (index out of bounds) during prediction; `validate_model_header` now requires `label.len() == nr_class` and `n_sv.len() == nr_class` for `c_svc`/`nu_svc` and returns a `ModelFormatError` instead
- Fixed the command-line tools against a bare `-` argument, which previously panicked (`svm-train-rs`, `svm-predict-rs`, `svm-scale-rs`); they now print usage and exit cleanly
- Fixed model load to reject non-finite (`NaN`/`Inf`) values in model `gamma`, `coef0`, `rho`, support-vector coefficients, and feature values, and to reject a negative `degree`
- Fixed the `cargo-deny` advisory policy, which now fails CI on yanked (`yanked = "deny"`) and unmaintained (`unmaintained = "all"`) crates
- Changed the licence files to retain the upstream LIBSVM copyright (Chih-Chung Chang and Chih-Jen Lin) alongside the Rust port's, to restore the upstream BSD-3-Clause `COPYRIGHT` file for the vendored source, and to add a project `NOTICE` that documents provenance

## 0.8.0

- Added `LoadOptions` and explicit `load_*_from_reader_with_options` entrypoints for bounded problem/model loading
- Added fuzz corpus seeds and property tests for parser and model serialization stability
- Added supply-chain policy checks with `cargo-deny` and a pinned release reproduction guide
- Fixed model parsing against header-driven allocation and inconsistent model metadata before support-vector storage is allocated
- Fixed model files to validate `rho`, `label`, `nr_sv`, probability metadata, precomputed-kernel rows, and support-vector feature ordering
- Fixed the problem and model loaders to reject over-limit input, oversized lines, embedded NUL bytes, malformed `index:value` tokens, non-ascending feature indices, and over-limit feature indices
- Fixed production library code to deny `unwrap`, `expect`, `panic!`, and `unreachable!` outside tests
- Changed the default problem/model loaders to treat input as untrusted and to apply byte, line-length, support-vector, class-count, and feature-index caps
- Changed the root Rust toolchain pin to `1.93.1`; the MSRV remains `1.75.0`
- Changed the public API to keep no breaking change: `LoadOptions` is additive and the existing loader entrypoints delegate to `LoadOptions::default()`

## 0.7.0

- Added the `metrics` module: `accuracy_percentage()`, `regression_metrics()` (public API)
- Added the `util` module: `parse_feature_index()`, `MAX_FEATURE_INDEX` (public API)
- Added CLI integration tests for flag permutation and edge-case coverage
- Added a shared `cli_flag_helpers.rs` for property-based CLI testing
- Fixed the `.gitignore` to add `.tmp/`
- Changed `group_classes` to one copy in the util module, deduplicated from train.rs and cross_validation.rs
- Changed `parse_multiple_f64`/`parse_multiple_i32` into the generic `parse_multiple<T>` in io.rs
- Changed CLI arg parsing to use the `parse_flag_arg()` helper in all 3 binaries
- Changed `svm-predict` to collect predictions into a `Vec` before it computes the metrics, for a clearer flow

## 0.6.0

- Added the differential verification suite against upstream LIBSVM (250 test configurations)
- Added the upstream lock file and CI validation (`reference/libsvm_upstream_lock.json`)
- Added deterministic synthetic dataset generation (6 families: binary, multiclass, one-class, regression, sparse, extreme scale)
- Added the reference build pipeline with provenance tracking (`scripts/setup_reference_libsvm.sh`)
- Added coverage threshold checking with CI enforcement (93.19% line coverage, 92.86% function coverage)
- Added the benchmark comparison framework (`scripts/benchmark_compare.py`)
- Added tolerance policy documentation (`reference/tolerance_policy.md`)
- Added full training and prediction support for precomputed kernels (kernel_type=4)
- Added validation and reference data for heart_scale, iris.scale, housing_scale for precomputed kernels
- Added CLI integration tests for `svm-train-rs`: model file output, cross-validation, quiet mode
- Added CLI integration tests for `svm-predict-rs`: prediction output, probability mode rejection for non-prob models, quiet mode
- Added CLI integration tests for `svm-scale-rs`: scaling output, save/restore parameters, negative index hardening, inconsistent bounds checking
- Added the precomputed kernel evaluation path in `Kernel`
- Added extended probability module guards against `NaN` and `Inf`
- Added parameter validation for precomputed kernels
- Added helper functions for querying model properties by SVM type
- Added `SECURITY_AUDIT.md` with RustSec audit results (zero findings)
- Fixed model I/O with robust header parsing and oversized count guards (continued from v0.5.1)
- Fixed kernel evaluation: correct precomputed kernel access and bounds checking
- Fixed probability estimation to handle edge cases with insufficient or degenerate samples
- Fixed the scale CLI to prevent a panic on negative feature indices
- Improved parsing hardening against malicious inputs (oversized headers, negative indices)
- Improved probability estimation numerical stability for one-class and SVR
- Changed the README to a comprehensive Phase 6 status update with verification metrics
- Changed the CI workflow to add upstream lock validation and coverage gates
- Changed solver output to add stability checks for edge cases

## 0.5.1

- Fixed model loading to harden against oversized header counts that could cause memory allocation failures
- Fixed cross-validation probability prediction output and the zero-fold edge case (now clamps to leave-one-out)
- Fixed 43 clippy warnings (collapsible_else_if, needless_range_loop, excessive_precision, field_reassign_with_default, manual_memcpy, etc.)

## 0.5.0

- Added the CLI tools `svm-train-rs`, `svm-predict-rs`, `svm-scale-rs`, which match the C LIBSVM interface
- Added quiet mode: `set_quiet(true)` suppresses all solver output, and `-q` is a flag in all CLIs
- Added the reference comparison pipeline: scripts to generate and compare outputs against C LIBSVM
- Added Criterion benchmarks for training and prediction
- Added property tests for determinism and label-range validation
- Added fuzz targets for problem and model file parsing
- Added 4 examples: basic_train, predict_from_model, cross_validation, probability
- Added CI: build matrix (3 OS × 2 toolchains), MSRV check, Miri, security audit, coverage, benchmarks
- Added a release workflow with prebuilt binaries for Linux, macOS (x86+arm), Windows
- Changed solver output formatting: `obj`, `rho`, `mae` now use `{:.6}`, which matches C's `%f`
- Changed all internal `eprintln!` calls to `info()`, which respects quiet mode

## 0.4.0

- Added probability estimates: sigmoid probability model training and prediction
- Added cross-validation: k-fold cross-validation with stratified splits
- Added the `probability` module: `SigmoidTrainer`, `sigmoid_predict`, multiclass calibration
- Added the `cross_validation` module: `StratifiedKFold` for proper class distribution
- Added 20 new unit tests covering probability and CV workflows
- Fixed multiclass probability predictions, which now sum correctly to 1.0
- Changed `SvmModel::predict_probability_multiclass()` to use trained sigmoid probabilities
- Changed the solver to return `alpha_sum` for probability fitting (one-vs-rest framework)

## 0.3.0

- Added the full SMO solver for all 5 SVM types: C-SVC, ν-SVC, one-class, ε-SVR, ν-SVR
- Added WSS3 working-set selection (second-order heuristic, Fan et al. JMLR 2005)
- Added a shrinking heuristic with gradient reconstruction
- Added the `QMatrix` trait with `SvcQ`, `OneClassQ`, `SvrQ` implementations
- Added `svm_train`, which produces `SvmModel` compatible with C LIBSVM
- Added multiclass support via one-vs-one with class grouping and sv_coef assembly
- Added 50 tests (12 new), verified against C LIBSVM reference outputs
- Fixed `Cache::swap_index` with the added column swap loop (critical for shrinking correctness)
- Changed `Kernel` to `Vec<&[SvmNode]>` for swappable data point references

## 0.2.0

- Added core types: `SvmNode`, `SvmProblem`, `SvmParameter`, `SvmModel`
- Added all 5 kernel functions (linear, polynomial, RBF, sigmoid, precomputed)
- Added the LRU kernel cache
- Added model and problem I/O (LIBSVM text format, byte-exact roundtrip)
- Added prediction (zero mismatches against C `svm-predict` on heart_scale)
- Added parameter validation with the ν-SVC feasibility check
- Added 38 tests
