// SPDX-License-Identifier: BSD-3-Clause
//! # libsvm-rs
//!
//! `libsvm-rs` is a pure Rust reimplementation of
//! [LIBSVM](https://github.com/cjlin1/libsvm) for training, prediction,
//! cross-validation, and LIBSVM text model/problem I/O without an FFI boundary.
//! The public API mirrors the original LIBSVM concepts while using owned Rust
//! data and `Result`-based error handling; see the
//! [migration guide](https://github.com/machine-made/libsvm-rs/blob/main/docs/MIGRATION.md)
//! for a C-to-Rust mapping.
//!
//! ## LIBSVM parity
//!
//! The committed comparison with LIBSVM reports zero ULP distance for the
//! compared values, at the printed precisions described in the contract below.
//! See [the parity report](https://github.com/machine-made/libsvm-rs/blob/main/parity/parity_ulp.json).
//! Core counterparts include
//! [`train::svm_train`] for `svm_train`,
//! [`cross_validation::svm_cross_validation`] for `svm_cross_validation`,
//! [`predict::predict_values`] / [`predict::predict`] /
//! [`predict::predict_probability`] for the prediction APIs, and
//! [`io::save_model`] / [`io::load_model`] for LIBSVM model persistence.
//!
//! # Contract
//!
//! Class: production kernel
//!
//! ## Purpose
//!
//! Train and use LIBSVM models through owned Rust data, without an FFI boundary.
//! The crate also provides cross-validation, probability estimates, and LIBSVM text I/O.
//! See the [migration guide](https://github.com/machine-made/libsvm-rs/blob/main/docs/MIGRATION.md) for the C API mapping.
//!
//! ## Invariants
//!
//! Supply one label per instance, with sparse feature indices in ascending order.
//! Classification labels are integers; class grouping converts them to `i32`, as LIBSVM does.
//! Call [`check_parameter`] before training to check parameters, problem lengths, and class feasibility.
//! This check does not validate every sparse feature row; the text loaders check their format,
//! and [`train::try_svm_train`] checks each row before it trains.
//! Training and prediction require consistent model arrays and buffers, as their panic sections describe.
//! Precomputed kernels require the sample serial and row layout described by [`check_parameter`] and [`io::load_model`].
//! Public structs and enums stay exhaustive; adding a public field or enum variant requires a major-version change.
//!
//! ## Error model
//!
//! Loaders, model writers, the parameter builder, and parameter validation return `Result` with [`SvmError`].
//! Training returns [`SvmModel`]; prediction returns values, with `Option` for probability metadata that may be absent.
//! These entry points do not convert every invalid caller value into `Err`.
//! Each of them has a counterpart that returns an error where it would panic, with the same results in every bit:
//! [`train::try_svm_train`], [`cross_validation::try_svm_cross_validation`], [`predict::try_predict`],
//! [`predict::try_predict_values`], [`predict::try_predict_probability`] and the three batch calls
//! such as [`predict::try_predict_batch`].
//! The training calls also check every row. The prediction calls check the model and the buffer, not the features of a row.
//! Unequal label and instance lengths panic during training, with a message.
//! One-class training ignores the labels and accepts any number of them.
//! Prediction panics if a hand-built model has inconsistent arrays, including support-vector counts that disagree with its vectors.
//! Other caller requirements and panic conditions appear on each entry point.
//!
//! ## Determinism class
//!
//! With fixed inputs and the same random stream state, results are bit-identical across runs and thread counts on one CPU type.
//! Cross-validation and probability calibration consume a shared random stream; successive calls need not repeat their results.
//! Compare fresh processes with the same call order when checking randomised paths.
//! The default build runs serially.
//! With `rayon`, fold assignment stays serial and each ordinary cross-validation fold trains on an independent worker.
//! Probability-enabled outer folds stay serial to preserve random draw order; binary calibration folds can run in parallel.
//! Tied classification votes choose the first label in the model's class order.
//! Shuffling a class with one member still draws one random number, as LIBSVM does.
//!
//! ## Unsafe leaves
//!
//! There are no unsafe leaves in this crate; unsafe code is forbidden here and denied by the workspace.
//!
//! ## Features
//!
//! `rayon` enables parallel kernel columns in training, parallel cross-validation and parallel binary probability calibration folds.
//! `serde` enables model and parameter serialization; model deserialization checks structure.
//! Both features are off by default.
//! See the feature flags below for memory use and interchange details.
//!
//! ## Not proven
//!
//! The committed [parity report](https://github.com/machine-made/libsvm-rs/blob/main/parity/parity_ulp.json) measures Linux x86-64 against C LIBSVM 3.37.
//! Its summary records 4766 fields, 1017174 values, `max_ulp` 0, and failures 0.
//! Probabilities are compared at `%g`; support-vector rows are compared at `%.8g`.
//! Other compared floating values use `%.17g`.
//! Zero ULP distance applies to the compared printed values, including those rounded by these formats.
//! This report does not establish bit identity on macOS, Windows, other CPUs, or inputs outside that comparison.
//! The thread test checks fixed problems and thread counts; it does not prove every input or scheduling pattern.
//!
//! ## Quick example
//!
//! ```
//! use libsvm_rs::predict::predict;
//! use libsvm_rs::train::svm_train;
//! use libsvm_rs::{KernelType, SvmNode, SvmParameterBuilder, SvmProblem, SvmType};
//!
//! let problem = SvmProblem {
//!     labels: vec![-1.0, -1.0, 1.0, 1.0],
//!     instances: vec![
//!         vec![SvmNode { index: 1, value: -2.0 }],
//!         vec![SvmNode { index: 1, value: -1.0 }],
//!         vec![SvmNode { index: 1, value: 1.0 }],
//!         vec![SvmNode { index: 1, value: 2.0 }],
//!     ],
//! };
//! let param = SvmParameterBuilder::new()
//!     .svm_type(SvmType::CSvc)
//!     .kernel_type(KernelType::Linear)
//!     .build()?;
//!
//! let model = svm_train(&problem, &param);
//! let label = predict(&model, &[SvmNode { index: 1, value: 1.5 }]);
//! assert_eq!(label, 1.0);
//! # Ok::<(), libsvm_rs::SvmError>(())
//! ```
//!
//! ## Status
//!
//! Training works for all 5 SVM types (C-SVC, ν-SVC, one-class, ε-SVR,
//! ν-SVR). See [`train::svm_train`] for training, [`predict::predict`]
//! for inference, and [`predict::predict_probability`] for probabilistic
//! outputs. The project repository is
//! <https://github.com/machine-made/libsvm-rs>.
//!
//! ## Trust Boundary
//!
//! Problem and model files are treated as untrusted text input by default.
//! The [`io`] loaders apply [`LoadOptions`] caps, reject malformed sparse
//! feature rows, and validate model-header consistency before allocating
//! support-vector storage. These checks bound parsing work and memory use; they
//! do not authenticate a model or prove that it is appropriate for a particular
//! deployment.
//!
//! ## Feature Flags
//!
//! - `rayon` — Compute large kernel columns on several threads during training,
//!   and enable parallel cross-validation (off by default), including
//!   probability-calibration CV folds for binary SVC models. Fold assignment
//!   remains serial and deterministic, then each fold trains on an
//!   independent worker. Per-fold training diagnostics are suppressed while the
//!   parallel workers run so output cannot interleave; use the default serial
//!   path if you need fold-internal progress text. With `k` parallel folds, peak
//!   memory can include up to `min(k, rayon_threads)` simultaneous kernel caches
//!   of `SvmParameter::cache_size` each; the cache size is never divided
//!   implicitly.
//! - `serde` — Enable `Serialize`/`Deserialize` for model and parameter
//!   types. `SvmType` and `KernelType` serialize as pinned LIBSVM integer
//!   codes (`0..4`). Deserializing `SvmModel` runs the same structural
//!   validation as the text model loader; LIBSVM text model files remain the
//!   C-compatible interchange format.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unreachable
    )
)]

use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// A message from training, probability estimation or cross-validation.
///
/// The text is the text of C LIBSVM and has its own line ends, so a handler prints it as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Message<'a> {
    /// Solver progress and results, which C LIBSVM writes to standard output.
    Progress(&'a str),
    /// A warning, which C LIBSVM writes to standard error.
    Warning(&'a str),
}

static MESSAGE_HANDLER: RwLock<Option<fn(Message<'_>)>> = RwLock::new(None);
static QUIET_MODE: AtomicBool = AtomicBool::new(false);
static SUPPRESS_INFO_DEPTH: AtomicUsize = AtomicUsize::new(0);

/// Set the function that receives the messages of this process, or remove it with `None`.
///
/// The library itself prints nothing. This function corresponds to
/// `svm_set_print_string_function` of C LIBSVM.
///
/// # Example
///
/// ```
/// use libsvm_rs::{Message, set_message_handler};
///
/// set_message_handler(Some(|message| match message {
///     Message::Progress(text) => print!("{text}"),
///     Message::Warning(text) => eprint!("{text}"),
/// }));
/// // Training now reports its progress.
/// set_message_handler(None);
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn set_message_handler(handler: Option<fn(Message<'_>)>) {
    *MESSAGE_HANDLER
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = handler;
}

/// Enable or disable quiet mode. In quiet mode, the handler of
/// [`set_message_handler`] receives no messages.
///
/// # Example
///
/// ```
/// libsvm_rs::set_quiet(true);
/// // The message handler now receives nothing.
/// libsvm_rs::set_quiet(false);
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn set_quiet(quiet: bool) {
    QUIET_MODE.store(quiet, Ordering::Relaxed);
}

/// Send solver progress to the message handler.
pub(crate) fn info(text: &str) {
    send(Message::Progress(text));
}

/// Send a warning to the message handler.
pub(crate) fn warn(text: &str) {
    send(Message::Warning(text));
}

fn send(message: Message<'_>) {
    if QUIET_MODE.load(Ordering::Relaxed) || SUPPRESS_INFO_DEPTH.load(Ordering::Relaxed) != 0 {
        return;
    }
    // Copy the handler out, so that it can call `set_message_handler` itself.
    let handler = *MESSAGE_HANDLER
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(handler) = handler {
        handler(message);
    }
}

#[cfg(feature = "rayon")]
thread_local! {
    static INSIDE_PARALLEL_FOLD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tell whether this thread trains one fold of several that run at the same time.
///
/// Such a training stays on its thread. If it split its own work, a waiting thread could start
/// another fold, and more kernel caches than threads would exist at once.
#[cfg(feature = "rayon")]
pub(crate) fn inside_parallel_fold() -> bool {
    INSIDE_PARALLEL_FOLD.get()
}

/// Train one fold of a parallel cross-validation, without messages.
#[cfg(feature = "rayon")]
pub(crate) fn in_parallel_fold<T>(f: impl FnOnce() -> T) -> T {
    struct Guard {
        outer: bool,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            INSIDE_PARALLEL_FOLD.set(self.outer);
            SUPPRESS_INFO_DEPTH.fetch_sub(1, Ordering::Relaxed);
        }
    }

    SUPPRESS_INFO_DEPTH.fetch_add(1, Ordering::Relaxed);
    let _guard = Guard {
        outer: INSIDE_PARALLEL_FOLD.replace(true),
    };
    f()
}

/// Fluent builder for [`SvmParameter`] values.
pub mod builder;
/// Kernel-row cache used by the SMO solver.
pub mod cache;
/// Error types returned by fallible parsing, validation, and I/O APIs.
pub mod error;
/// LIBSVM problem/model text-format loading and saving.
pub mod io;
/// Kernel functions equivalent to LIBSVM's linear, polynomial, RBF, sigmoid, and precomputed kernels.
pub mod kernel;
/// Helpers for classification accuracy and regression error summaries.
pub mod metrics;
/// Q-matrix implementations consumed by the SMO solver.
pub mod qmatrix;
/// Sequential Minimal Optimization solver internals corresponding to LIBSVM's `Solver` and `Solver_NU`.
pub mod solver;
/// Training entry points corresponding to LIBSVM's `svm_train`.
pub mod train;
/// LIBSVM-compatible public data structures and C-style helper functions.
pub mod types;
/// Utility routines shared by training, parsing, and parity-oriented algorithms.
pub mod util;

mod batch;
/// Cross-validation entry point corresponding to LIBSVM's `svm_cross_validation`.
pub mod cross_validation;
/// Prediction entry points corresponding to LIBSVM's `svm_predict*` APIs.
pub mod predict;
/// Probability-estimation routines corresponding to LIBSVM's Platt-scaling and related helpers.
pub mod probability;

/// Fluent parameter builder with LIBSVM-compatible defaults.
pub use builder::SvmParameterBuilder;
/// Structured errors returned instead of LIBSVM integer/null failure codes.
pub use error::SvmError;
/// Resource caps for untrusted LIBSVM text input.
pub use io::LoadOptions;
/// Accuracy and regression metric helpers.
pub use metrics::{accuracy_percentage, regression_metrics};
/// Public LIBSVM-compatible types and helper functions.
pub use types::*;

#[cfg(all(test, feature = "rayon"))]
mod tests {
    use super::{in_parallel_fold, inside_parallel_fold};

    #[test]
    fn a_fold_is_marked_until_it_ends() {
        assert!(!inside_parallel_fold());
        in_parallel_fold(|| {
            assert!(inside_parallel_fold());
            in_parallel_fold(|| assert!(inside_parallel_fold()));
            assert!(inside_parallel_fold());
        });
        assert!(!inside_parallel_fold());

        let panicked = std::panic::catch_unwind(|| in_parallel_fold(|| assert!(false_value())));
        assert!(panicked.is_err());
        assert!(!inside_parallel_fold());
    }

    fn false_value() -> bool {
        std::hint::black_box(false)
    }
}
