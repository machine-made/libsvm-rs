// SPDX-License-Identifier: BSD-3-Clause
//! With the `rayon` feature, a small training without probabilities leaves the global
//! thread pool to the application. The folds of a cross-validation and of the
//! probabilities start it, but a cross-validation with probabilities runs its folds in turn: see
//! `thread_pool_probability_folds.rs`.
//!
//! This file has one test, because the pool belongs to the whole process.

#![cfg(feature = "rayon")]

use libsvm_rs::train::svm_train;
use libsvm_rs::{SvmNode, SvmParameter, SvmProblem};

#[test]
fn small_training_without_probabilities_does_not_start_the_global_pool() {
    let problem = SvmProblem {
        labels: vec![-1.0, 1.0],
        instances: vec![
            vec![SvmNode {
                index: 1,
                value: -1.0,
            }],
            vec![SvmNode {
                index: 1,
                value: 1.0,
            }],
        ],
    };
    let param = SvmParameter {
        gamma: 1.0,
        ..Default::default()
    };
    assert_eq!(svm_train(&problem, &param).sv.len(), 2);

    // This call fails when something has started the pool before.
    let started = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global();
    assert!(started.is_ok(), "{started:?}");
}
